"""MPI regression with deterministic partitions, including a rank without physical faces."""
from pathlib import Path
from types import SimpleNamespace
import os
import shutil
import subprocess
import sys

import meshio
import numpy as np
import pytest
from mpi4py import MPI

from manapy.backends import get_backend
from manapy.comms.NeighborCommunication import NeighborCommunication
from manapy.core import Variable
from manapy.domain import Domain, LocalDomain, Partitioning
from manapy.domain.LocalDomainInterface import LocalDomainInterface
from manapy.domain.MeshClass import Mesh
from manapy.solvers.diffusion.system import DiffusionSolver


ROOT = Path(__file__).resolve().parents[2]
MESHES = {"interior": ROOT / "tests/data/meshes/rectangles.msh",
          "corner": ROOT / "tests/data/meshes/smallTriangles.msh"}
SIDES = ("in", "out", "upper", "bottom")


def make_partitions(case, size):
    # Only the ownership labels are prescribed. Use the real partition tables,
    # halo graph and HDF5 reload path for all the numerical work.
    p = Partitioning(Mesh(str(MESHES[case]), 2), backend=get_backend("python"))
    if case == "corner" and size == 4:
        # Triangle 1 only touches the boundary at vertices. Triangles 2 and 3
        # own different walls that meet at (0, 5).
        labels = [1, 0, 2, 3, 3, 3, 3, 3]
    elif case == "interior" and size in (4, 9):
        centers = p.nodes[p.cells[:, :4], :2].mean(axis=1)
        box = (centers - p.nodes[:, :2].min(axis=0)) / np.ptp(p.nodes[:, :2], axis=0)
        col, row = (3 * box).astype(int).T
        if size == 9:
            labels = 3 * row + col  # four diagonal neighbours touch only at a vertex
        else:
            labels = np.array([[1, 3, 2], [1, 0, 2], [1, 2, 2]])[row, col]
    else:
        raise ValueError(f"Unsupported {case} partition on {size} ranks")
    p._remap_part_vert(labels, size)
    LocalDomainInterface.save_local_domains(p.create_sub_domains(), size)


def check_exchange(d, case):
    host = d.backend.to_host
    comm = MPI.COMM_WORLD
    info = (d.nbghost, d.halos.sizehaloghost, len(d.halofaces), d.nbhalos,
            sum(bool(len(getattr(d, side + "faces"))) for side in SIDES))
    all_info = comm.allgather(info)
    middle = 0 if comm.size == 4 else 4
    ghosts, ext_ghosts, interfaces, halos, _ = all_info[middle]
    assert ghosts == 0 and interfaces > 0 and halos > 0, all_info
    if case == "interior":
        assert ext_ghosts == 0, all_info
    else:
        assert ext_ghosts > 0, all_info
        ends = host(d.faces.nodeid)[host(d.boundaryfaces), :2]
        has_corner = np.isclose(host(d.nodes.vertex)[ends, :2], [0., 5.]).all(axis=2).any()
        assert comm.allreduce(int(has_corner)) == 2
    assert any(patches == 1 for *_, patches in all_info), all_info
    assert any(ext > 0 and patches >= 2 for _, ext, _, _, patches in all_info), all_info
    if comm.rank == 0:
        print(f"{case} rank {middle}: {ghosts} physical ghosts, {ext_ghosts} halo ghosts, "
              f"{interfaces} interface faces, {halos} halo cells", flush=True)
    local = host(d.cells.loctoglob)
    expected = host(d.halos.halosext)[:, 0]
    cells = meshio.read(MESHES[case]).cells_dict["quad" if case == "interior" else "triangle"]
    # Determine the neighbour set independently from the original mesh. An
    # exchange can be internally consistent even when its halo table lost a cell.
    touches_local = np.isin(cells, np.unique(cells[local])).any(axis=1)
    touches_local[local] = False
    np.testing.assert_array_equal(np.sort(expected), np.flatnonzero(touches_local))
    field = Variable(domain=d)
    for offset in (0., 1000.):
        d.backend.copy(field.cell, np.asarray(local + offset, dtype=np.float64))
        d.backend.assign(field.halo, np.nan)
        field.update_halo_value()
        np.testing.assert_array_equal(host(field.halo), expected + offset)
    if comm.size == 9 and comm.rank == middle:
        assert set(d.halo_comm.neighbors) == set(range(comm.size)) - {middle}
        halo_ids_at_faces = set(host(d.faces.halofid)[host(d.halofaces)].tolist())
        assert len(halo_ids_at_faces) < d.nbhalos  # also received node-only neighbours
    # Geometry uses the host communicator even for a GPU solver.
    exchange = getattr(d.halo_comm, "base", d.halo_comm)
    for width in (1, 2):
        data = np.column_stack([local + 1000*j for j in range(width)])
        target = np.column_stack([expected + 1000*j for j in range(width)])
        np.testing.assert_array_equal(exchange.exchange(data), target)
        received = np.full_like(target, -1)
        exchange.immediate_exchange(data, received).Wait()
        np.testing.assert_array_equal(received, target)


def check_one_way_exchange(comm):
    # Rank 0 only sends, rank 1 only receives; the other ranks have degree zero.
    neighbours = [1 - comm.rank] if comm.rank < 2 else []
    counts = [int(comm.rank == 0)] if neighbours else []
    indices = [0] if comm.rank == 0 else []
    exchange = NeighborCommunication(*(np.array(a, dtype=np.int32) for a in (neighbours, counts, indices)))
    data = np.array([[123, 456]], dtype=np.int64)
    target = data if comm.rank == 1 else data[:0]
    np.testing.assert_array_equal(exchange.exchange(data), target)
    received = np.full((1, 2), -1, dtype=data.dtype)
    exchange.immediate_exchange(data, received).Wait()
    np.testing.assert_array_equal(received, data if comm.rank == 1 else [[-1, -1]])
    exchange.graph_comm.Free()


def check_wall_ghosts(d):
    host = d.backend.to_host
    # Distinct, spatially varying data on all four walls exposes a swapped patch,
    # node or owner even when two walls meet the same subdomain.
    def wall_value(side):
        def value(x, y, z):
            return side + .15 * x + .25 * y
        return value

    values = {side: wall_value(i + 1) for i, side in enumerate(SIDES)}
    ext = host(d.ghost.ext_info_int)
    geometry = host(d.ghost.ext_info_flt)
    np.testing.assert_array_equal(host(d.halos.halosext)[ext[:, 0], 0], ext[:, 2])
    for kind in ("dirichlet", "neumannNH", "nonslip"):
        field = Variable(domain=d, BC=dict.fromkeys(SIDES, kind), values_dict=values)
        d.backend.copy(field.cell, np.asarray(host(d.cells.loctoglob) + 100., dtype=np.float64))
        field.update_halo_value()
        d.backend.assign(field.haloghost, np.nan)
        field.update_ghost_value()
        for side, patch in field.BCs.items():
            selection = ext[:, 1] == patch.BCtypeindex
            faces = geometry[selection, 4:7]
            prescribed = values[side](*faces.T)
            owner = ext[selection, 2] + 100.  # independent global cell ID in the message
            if kind == "dirichlet":
                expected = prescribed
            elif kind == "nonslip":
                expected = -owner
            else:
                centres = host(d.halos.centvol)[ext[selection, 0], :3]
                distance = np.linalg.norm(geometry[selection, :3] - centres, axis=1)
                expected = owner + distance * prescribed
            np.testing.assert_allclose(host(field.haloghost)[selection], expected, rtol=0, atol=1e-12)


def check_local_ghost_tables(d):
    """The single-process partition diagnostic must reproduce real MPI messages."""
    host = d.backend.to_host
    comm = MPI.COMM_WORLD
    wall = d.phy_faces_comm
    local = SimpleNamespace(ghost_info_int=host(d.ghost.info_int), ghost_info_flt=host(d.ghost.info_flt),
                            phyid_neighbor=np.column_stack((wall.neighbors, wall.send_counts)),
                            phyid_send=wall.send_indices)
    records = comm.gather((local, host(d.ghost.ext_info_int), host(d.ghost.ext_info_flt)), root=0)
    if comm.rank == 0:
        LocalDomain._local_share_ghost_info([part for part, _, _ in records])
        for part, integers, geometry in records:
            assert part.ext_ghost_info_int.shape == integers.shape == (len(geometry), 3)
            assert part.ext_ghost_info_flt.shape == geometry.shape == (len(geometry), 10)
            # MPI replaces the sender's private cell index with the receiver's halo index.
            np.testing.assert_array_equal(part.ext_ghost_info_int[:, 1:], integers[:, 1:])
            np.testing.assert_array_equal(part.ext_ghost_info_flt, geometry)


def verify(backend, reference, case):
    comm = MPI.COMM_WORLD
    if comm.size > 1:
        if comm.rank == 0:
            make_partitions(case, comm.size)
        comm.Barrier()
    d = Domain.create_domain(str(MESHES[case]), 2, recreate=(comm.size == 1), backend=backend)
    check_local_ghost_tables(d)
    if comm.size > 1:
        check_exchange(d, case)
        check_one_way_exchange(comm)
        check_wall_ghosts(d)
    host = d.backend.to_host
    x, y = host(d.cells.center)[:, :2].T
    velocity = tuple(Variable(domain=d) for _ in range(2))

    def affine(x, y, z):
        return 2. + x + .5*y

    for kind in ("dirichlet", "mixed"):
        bc = dict.fromkeys(SIDES, "dirichlet")
        values = dict.fromkeys(SIDES, affine)
        if kind == "mixed":
            bc["out"], values["out"] = "neumannNH", 1.
        u = Variable(domain=d, BC=bc, values_dict=values)
        solver = DiffusionSolver(u, velocity, Dxx=1., Dyy=1., cfl=.2)
        d.backend.copy(u.cell, affine(x, y, 0))
        solver.compute_fluxes()
        np.testing.assert_allclose(host(u.gradfacex), 1., rtol=0, atol=1e-10)
        np.testing.assert_allclose(host(u.gradfacey), .5, rtol=0, atol=1e-10)
        np.testing.assert_allclose(host(u.dissipative) / host(d.cells.volume), 0., rtol=0, atol=1e-9)
        u.compute_cell_gradient()
        for owned, halo, exact in ((u.gradcellx, u.gradhalocellx, 1.), (u.gradcelly, u.gradhalocelly, .5)):
            np.testing.assert_allclose(host(owned), exact, rtol=0, atol=1e-10)
            np.testing.assert_allclose(host(halo), exact, rtol=0, atol=1e-10)

    # Only the face owners receive the new trace. The same global cell must
    # see the same diffusion operator when the partition moves a wall face.
    u = Variable(d, dict.fromkeys(SIDES, "dirichlet"), dict.fromkeys(SIDES, 0.))
    solver = DiffusionSolver(u, velocity, Dxx=1., Dyy=1.)
    def profile(x, y):
        return np.sin(.63*x) + .7*np.cos(1.4*y) + .06*x*y
    d.backend.copy(u.cell, profile(x, y))
    trace = profile(*host(d.faces.center)[:, :2].T)
    for bc in u.BCs.values():
        d.backend.copy(bc.BCvalueface, trace)
    solver.compute_fluxes()
    laplacian = host(u.dissipative) / host(d.cells.volume)

    # A non-affine field exercises actual time evolution across interfaces.
    u = Variable(domain=d)
    solver = DiffusionSolver(u, velocity, Dxx=1., Dyy=1., cfl=.2)
    initial = 1 + .15*np.cos(.7*x) + .12*np.sin(.4*y)
    d.backend.copy(u.cell, initial)
    mass = comm.allreduce(float(host(d.cells.volume) @ initial))
    time = 0.
    for _ in range(5):
        time += solver.stepper()
        solver.compute_fluxes()
        solver.compute_new_val()
    field = host(u.cell)
    assert np.isfinite(field).all()
    change = comm.allreduce(float(np.max(abs(field - initial))), op=MPI.MAX)
    assert change > 1e-6, f"Diffusion did not evolve the initial field ({change=})"
    final_mass = comm.allreduce(float(host(d.cells.volume) @ field))
    np.testing.assert_allclose(final_mass, mass, rtol=1e-12)
    parts = comm.gather((host(d.cells.loctoglob), field, laplacian), root=0)
    if comm.rank == 0:
        ids, field, laplacian = (np.concatenate(rows) for rows in zip(*parts))
        order = np.argsort(ids)
        np.testing.assert_array_equal(ids[order], np.arange(100 if case == "interior" else 8))
        if comm.size == 1:
            np.savez(reference, field=field[order], time=time, laplacian=laplacian[order])
        else:
            with np.load(reference, allow_pickle=False) as serial:
                np.testing.assert_allclose(laplacian[order], serial["laplacian"], rtol=0, atol=1e-12)
                np.testing.assert_allclose(time, serial["time"], rtol=1e-13, atol=0)
                np.testing.assert_allclose(field[order], serial["field"], rtol=0, atol=1e-12, equal_nan=False)
                print(f"{comm.size} ranks, max serial field error {max(abs(field[order]-serial['field'])):.3e}")


@pytest.mark.mpi
@pytest.mark.parametrize("case,sizes", [("interior", (1, 4, 9)), ("corner", (1, 4))])
def test_interior_partition(tmp_path, case, sizes):
    if shutil.which("mpirun") is None:
        pytest.skip("mpirun unavailable")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    mpi_options = ["--oversubscribe"] if MPI.get_vendor()[0] == "Open MPI" else []
    driver = [sys.executable, str(Path(__file__).resolve()), "python", str(tmp_path / "serial.npz"), case]
    for size in sizes:
        launcher = ["mpirun", *mpi_options, "-n", str(size)] if size > 1 else []
        subprocess.run(launcher + driver, cwd=tmp_path, env=env, check=True, timeout=90)


if __name__ == "__main__":
    try:
        verify(sys.argv[1], Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "interior")
    except Exception:
        import traceback
        traceback.print_exc()
        if MPI.COMM_WORLD.size > 1:
            MPI.COMM_WORLD.Abort(1)
        raise
