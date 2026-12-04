"""MPI mesh with one enclosed partition and a tapered hexahedral interface."""
from collections import defaultdict
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys

import meshio
import numpy as np
import pytest
from mpi4py import MPI

from manapy.backends import get_backend, types
from manapy.core import Variable
from manapy.domain import Domain, Mesh, Partitioning
from manapy.domain.LocalDomainInterface import LocalDomainInterface
from manapy.solvers.diffusion.system import DiffusionSolver
from operator_checks_3d import check_affine_operators


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tests/data/meshes/cuboid.msh"


def write_partitions(path):
    mesh = meshio.read(SOURCE)
    unit = (mesh.points - mesh.points.min(axis=0)) / np.ptp(mesh.points, axis=0)
    centers = unit[mesh.cells_dict["hexahedron"]].mean(axis=1)
    middle = ((centers > .3) & (centers < .7)).all(axis=1)
    labels = np.where(middle, 0, np.where(centers[:, 1] < .5, 1, 2))
    x = mesh.points[:, 0]
    x[:] = x.min() + (x - x.min()) * (1 - .4 * unit[:, 2])
    meshio.write(path, mesh, file_format="gmsh22")
    parts = Partitioning(Mesh(str(path), 3), backend=get_backend("python"))
    parts._remap_part_vert(labels, 3)
    LocalDomainInterface.save_local_domains(parts.create_sub_domains(), 3)


def evolve_diffusion(domain):
    comm = MPI.COMM_WORLD
    x, y, z = domain.cells.center.T
    initial = 1. + .15*np.cos(.7*x) + .12*np.sin(.4*y) + .08*np.cos(.5*z)
    field = Variable(domain=domain)
    field.cell[:] = initial
    velocity = tuple(Variable(domain=domain) for _ in range(3))
    solver = DiffusionSolver(field, velocity, Dxx=1., Dyy=1., Dzz=1., cfl=.2)
    mass = comm.allreduce(float(domain.cells.volume @ initial))
    steps = []
    for _ in range(5):
        steps.append(solver.stepper())
        solver.compute_fluxes()
        solver.compute_new_val()
    assert np.isfinite(steps).all() and np.min(steps) > 0
    assert np.isfinite(field.cell).all()
    assert comm.allreduce(float(np.max(abs(field.cell - initial))), op=MPI.MAX) > 1e-6
    final_mass = comm.allreduce(float(domain.cells.volume @ field.cell))
    np.testing.assert_allclose(final_mass, mass, rtol=1e-12)
    return steps, field.cell


def check_physical_boundary(domain):
    def exact(x, y, z):
        return x + 2. * y + 3. * z

    # The y-max wall stays normal to y under the x taper.
    conditions = dict.fromkeys(domain.BCs, "dirichlet")
    conditions["upper"] = "neumannNH"
    data = dict.fromkeys(domain.BCs, exact)
    data["upper"] = 2.
    u = Variable(domain=domain, BC=conditions, values_dict=data)
    host = domain.backend.to_host
    domain.backend.copy(u.cell, np.ascontiguousarray(exact(*host(domain.cells.center).T)))
    u.update_halo_value()
    u.update_ghost_value()
    u.compute_face_gradient(interpolate=True)
    u.compute_cell_gradient()
    for component, face, cell in zip((1., 2., 3.), (u.gradfacex, u.gradfacey, u.gradfacez),
                                    (u.gradcellx, u.gradcelly, u.gradcellz)):
        np.testing.assert_allclose(host(face), component, atol=1e-10, rtol=0)
        np.testing.assert_allclose(host(cell), component, atol=1e-10, rtol=0)
    ids = host(u.dirichletfaces)
    np.testing.assert_allclose(host(u.ghost)[ids], exact(*host(domain.faces.center)[ids].T), atol=1e-12, rtol=0)


def verify(path, backend, reference):
    comm = MPI.COMM_WORLD
    dom = Domain.create_domain(str(path), 3, recreate=False, backend=backend)
    owned = dom.cells.loctoglob
    cells = meshio.read(path).cells_dict["hexahedron"]
    np.testing.assert_array_equal(np.sort(np.concatenate(comm.allgather(owned))), np.arange(len(cells)))
    touches_owned = np.isin(cells, np.unique(cells[owned])).any(axis=1)
    touches_owned[owned] = False
    halo_ids = dom.halos.halosext[:, 0]
    np.testing.assert_array_equal(np.sort(halo_ids), np.flatnonzero(touches_owned))
    for offset in (0, 1000):
        np.testing.assert_array_equal(dom.halo_comm.exchange((owned + offset)[:, None]),
                                      (halo_ids + offset)[:, None])
    centvol = np.column_stack((dom.cells.center, dom.cells.volume))
    np.testing.assert_allclose(dom.halo_comm.exchange(centvol), dom.halos.centvol, rtol=1e-12)

    if comm.rank == 0:
        assert (dom.nbcells, dom.nbghost, dom.halos.sizehaloghost) == (64, 0, 0)
        assert len(dom.boundaryfaces) == 0
        # The surrounding one-cell layer has 6*4^2 face, 12*4 edge and 8 corner neighbours.
        assert len(dom.halofaces) == len(np.unique(dom.faces.halofid[dom.halofaces])) == 96
        shared_counts = np.isin(cells[halo_ids], np.unique(cells[owned])).sum(axis=1)
        np.testing.assert_array_equal(np.bincount(shared_counts, minlength=5), [0, 8, 48, 0, 96])
    else:
        assert dom.nbghost > 0 and dom.halos.sizehaloghost > 0

    check_affine_operators(dom)
    steps, field = evolve_diffusion(dom)
    with np.load(reference, allow_pickle=False) as serial:
        np.testing.assert_allclose(steps, serial["steps"], rtol=1e-13, atol=0)
        np.testing.assert_allclose(field, serial["field"][owned], rtol=0, atol=1e-12)

    for cid, row in enumerate(dom.cells.faceid):
        fids = row[:row[-1]]
        signs = np.where(dom.faces.cellid[fids, 0] == cid, 1, -1)
        np.testing.assert_allclose(signs @ dom.faces.normal[fids], 0., atol=1e-12)
    check_physical_boundary(dom)
    interfaces = []
    for fid in dom.halofaces:
        face = dom.faces.nodeid[fid]
        key = tuple(sorted(dom.nodes.loctoglob[face[:face[-1]]]))
        left = owned[dom.faces.cellid[fid, 0]]
        right = halo_ids[dom.faces.halofid[fid]]
        interfaces.append((key, left, right, dom.faces.normal[fid], dom.faces.mesure[fid]))
    parts = comm.gather(interfaces, root=0)
    if comm.rank == 0:
        pairs = defaultdict(list)
        for part in parts:
            for key, left, right, normal, area in part:
                pairs[key].append((left, right, normal, area))
        for first, second in pairs.values():
            assert first[:2] == second[1::-1]
            np.testing.assert_allclose(first[2], -second[2], atol=1e-12)
            np.testing.assert_allclose(first[3], second[3], rtol=1e-12)


@pytest.mark.mpi
@pytest.mark.parametrize("backend", ["python", "numba", "cpp"])
def test_enclosed_partition(tmp_path, monkeypatch, backend):
    if shutil.which("mpirun") is None:
        pytest.skip("mpirun unavailable")
    if backend == "cpp" and find_spec(f"manapy_compute_{types.FLOAT_TYPE[5:]}_{types.INT_TYPE[3:]}") is None:
        pytest.skip("native backend unavailable")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "tapered.msh"
    write_partitions(path)
    serial = Domain.create_domain(str(path), 3, backend=backend)
    steps, field = evolve_diffusion(serial)
    order = np.argsort(serial.cells.loctoglob)
    np.testing.assert_array_equal(serial.cells.loctoglob[order], np.arange(serial.nbcells))
    reference = tmp_path / "serial.npz"
    np.savez(reference, steps=steps, field=field[order])
    options = ["--oversubscribe"] if MPI.get_vendor()[0] == "Open MPI" else []
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    subprocess.run(["mpirun", *options, "-n", "3", sys.executable, str(Path(__file__).resolve()),
                    str(path), backend, str(reference)], env=env, check=True, timeout=180)


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
    except Exception:
        import traceback
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
