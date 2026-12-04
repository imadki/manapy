"""Run identical finite-volume problems with Python and each other compute backend."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import meshio
import numpy as np
import pytest
from mpi4py import MPI

from manapy.backends import types
from manapy.core import Variable
from manapy.domain import Domain
from manapy.helpers import get_test_mesh
from manapy.solvers.advec.system import AdvectionSolver
from manapy.solvers.advecdiff.system import AdvectionDiffusionSolver
from manapy.solvers.diffusion.system import DiffusionSolver
from manapy.solvers.ls.ScipySolver import ScipySolver


pytestmark = [pytest.mark.usefixtures("shared_workdir"),
              pytest.mark.parametrize("backend", ["numba", "cpp", "numba-cuda", "cpp-cuda"],
                                      indirect=True)]
TRANSPORT_MESHES = ("smallHybrid2D.msh", "smallCuboid.msh")


def make_domains(mesh, backend, dim=None):
    dim, path, _ = get_test_mesh(mesh, dim)
    reference = Domain.create_domain(path, dim, backend="python")
    # Under MPI both runs must own exactly the same cells on each rank.
    candidate = Domain.create_domain(path, dim, backend=backend, recreate=MPI.COMM_WORLD.size == 1)
    assert candidate.backend.name == backend
    return reference, candidate


def assert_fields(reference, actual):
    assert actual.keys() == reference.keys()
    # Floating reductions can accumulate in a different order on a GPU.
    tol = 1e-12 if types.FLOAT_TYPE == "float64" else 2e-5
    for name, expected in reference.items():
        result = actual[name]
        assert np.all(np.isfinite(expected)) and np.all(np.isfinite(result)), name
        if np.issubdtype(np.asarray(expected).dtype, np.integer):
            np.testing.assert_array_equal(result, expected, strict=True, err_msg=name)
        else:
            np.testing.assert_allclose(result, expected, rtol=tol, atol=tol, equal_nan=False,
                                       strict=True, err_msg=name)


@pytest.mark.parametrize("mesh", ["smallTriangles.msh", "rectangles.msh", "smallHybrid2D.msh",
                                  "smallTetrahedrons.msh", "smallCuboid.msh", "smallHybrid3d.msh",
                                  pytest.param("pyramids3d.msh", marks=pytest.mark.skipif(
                                      MPI.COMM_WORLD.size > 3, reason="The pyramid mesh has three cells"))])
def test_mesh_geometry(backend, mesh):
    def geometry(d):
        host = d.backend.to_host
        return {"cell_ids": host(d.cells.loctoglob), "face_cells": host(d.faces.cellid),
                "face_nodes": host(d.faces.nodeid), "boundary_tags": host(d.faces.name),
                "centers": host(d.cells.center), "volumes": host(d.cells.volume),
                "face_centers": host(d.faces.center), "normals": host(d.faces.normal),
                "areas": host(d.faces.mesure), "normal_distances": host(d.faces.dist_ortho)}

    reference, candidate = make_domains(mesh, backend)
    assert_fields(geometry(reference), geometry(candidate))


def profile(x, y, z):
    return 1. + .3 * np.sin(.6*x + .2*z) + .15 * np.cos(.4*y - .3*z) + .01*x*y


def scalar_field(d, limiter="barth"):
    bc = dict.fromkeys(d.BCs, "dirichlet")
    bc.update(out="neumannNH", upper="neumann")
    for side, (kind, _) in d.BCs.items():
        if kind == "periodic":
            bc[side] = kind
    values = dict.fromkeys(d.BCs, profile)
    values["out"] = .07
    field = Variable(domain=d, BC=bc, values_dict=values, limiter=limiter)
    initial = profile(*d.backend.to_host(d.cells.center).T)
    d.backend.copy(field.cell, np.ascontiguousarray(initial, dtype=types.np_float_type))
    return field


@pytest.mark.parametrize("mesh", TRANSPORT_MESHES)
@pytest.mark.parametrize("limiter", ["barth", "vanalbada"])
def test_reconstruction(backend, mesh, limiter):
    def reconstruct(d):
        u = scalar_field(d, limiter)
        u.update_halo_value()
        u.update_ghost_value()
        u.interpolate_celltoface()
        u.compute_cell_gradient()
        u.compute_face_gradient(interpolate=True)
        u.interpolate_facetocell()
        names = ["cell", "face", "node", "ghost", "psi", "gradcellx", "gradcelly",
                 "gradfacex", "gradfacey"]
        if d.dim == 3:
            names.extend(["gradcellz", "gradfacez"])
        return {name: d.backend.to_host(getattr(u, name)) for name in names}

    reference, candidate = make_domains(mesh, backend)
    assert_fields(reconstruct(reference), reconstruct(candidate))


def evolve(d, solver_type, *, order=2, scheme="upwind"):
    u = scalar_field(d)
    host = d.backend.to_host
    velocity = tuple(Variable(domain=d) for _ in range(d.dim))
    for v, speed in zip(velocity, (.7, -.4, .3)):
        d.backend.assign(v.face, speed)
        v.interpolate_facetocell()

    options = {}
    if solver_type != DiffusionSolver:
        options.update(order=order, scheme=scheme)
    if solver_type != AdvectionSolver:
        options.update(Dxx=.12, Dyy=.08, Dzz=.05 if d.dim == 3 else 0.)
    solver = solver_type(u, velocity, cfl=.2, **options)

    initial = host(u.cell).copy()
    snapshots = {"cell_ids": host(d.cells.loctoglob)}
    for step in range(3):
        dt = solver.stepper()
        assert np.isfinite(dt) and dt > 0
        solver.compute_fluxes()
        snapshots[f"dt_{step}"] = dt
        if solver_type != DiffusionSolver:
            snapshots[f"convective_{step}"] = host(u.convective).copy()
        if solver_type != AdvectionSolver:
            snapshots[f"dissipative_{step}"] = host(u.dissipative).copy()
        if d.comm.size > 1:
            assert d.nbhalos > 0
            snapshots[f"halo_{step}"] = host(u.halo).copy()
            snapshots[f"haloghost_{step}"] = host(u.haloghost).copy()
        solver.compute_new_val()
        snapshots[f"cell_{step}"] = host(u.cell).copy()
    assert d.comm.allreduce(np.max(np.abs(host(u.cell) - initial)), op=MPI.MAX) > 1e-6
    return snapshots


@pytest.mark.parametrize("mesh", TRANSPORT_MESHES)
@pytest.mark.parametrize("scheme", AdvectionSolver.SCHEMES)
@pytest.mark.parametrize("order", [1, 2])
def test_advection(backend, mesh, scheme, order):
    reference, candidate = make_domains(mesh, backend)
    assert_fields(evolve(reference, AdvectionSolver, scheme=scheme, order=order),
                  evolve(candidate, AdvectionSolver, scheme=scheme, order=order))


@pytest.mark.parametrize("mesh", TRANSPORT_MESHES)
def test_diffusion(backend, mesh):
    reference, candidate = make_domains(mesh, backend)
    assert_fields(evolve(reference, DiffusionSolver), evolve(candidate, DiffusionSolver))


@pytest.mark.parametrize("scheme", AdvectionDiffusionSolver.SCHEMES)
def test_advection_diffusion_2d(backend, scheme):
    reference, candidate = make_domains("smallHybrid2D.msh", backend)
    assert_fields(evolve(reference, AdvectionDiffusionSolver, scheme=scheme),
                  evolve(candidate, AdvectionDiffusionSolver, scheme=scheme))


@pytest.mark.parametrize("mesh", ["rectangles.msh", "smallCuboid.msh"])
def test_periodic_advection(backend, mesh, shared_workdir):
    dim, source, _ = get_test_mesh(mesh)
    path = shared_workdir / "periodic.msh"
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        grid = meshio.read(source)
        # Opposite x faces have matching vertices on both structured meshes.
        for block, tags in zip(grid.cells, grid.cell_data["gmsh:physical"]):
            for axis, (low, high) in enumerate(((11, 22), (4, 3), (5, 6))[:dim]):
                coords = grid.points[:, axis]
                vertices = coords[block.data]
                tags[(vertices == coords.min()).all(axis=1)] = low
                tags[(vertices == coords.max()).all(axis=1)] = high
        meshio.write(path, grid, file_format="gmsh22")
    comm.Barrier()
    reference, candidate = make_domains(str(path), backend, dim)
    assert reference.BCs["in"][0] == candidate.BCs["in"][0] == "periodic"
    np.testing.assert_array_equal(reference.periodicboundaryfaces, candidate.periodicboundaryfaces)
    for domain in (reference, candidate):
        walls = np.flatnonzero(np.isin(domain.faces.oldname, (3, 4, 5, 6)))
        np.testing.assert_array_equal(np.sort(domain.boundaryfaces), walls)
    assert_fields(evolve(reference, AdvectionSolver, scheme="centered"),
                  evolve(candidate, AdvectionSolver, scheme="centered"))


@pytest.mark.parametrize("scheme", ["fv", "diamond"])
@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="ScipySolver requires a single rank")
def test_poisson(backend, scheme):
    def solve(d):
        field = scalar_field(d)
        solver = ScipySolver(d, field, scheme=scheme)
        solver()
        return {"matrix": solver.mat.toarray(), "rhs": solver.rhs0, "solution": solver.sol}

    reference, candidate = make_domains("smallHybrid2D.msh", backend)
    assert_fields(solve(reference), solve(candidate))


def compare_distributed_transport(backend):
    reference, candidate = make_domains("rectangles.msh", backend)
    assert_fields(evolve(reference, AdvectionDiffusionSolver, scheme="centered"),
                  evolve(candidate, AdvectionDiffusionSolver, scheme="centered"))


@pytest.mark.mpi
def test_distributed_transport(backend, pytestconfig):
    if MPI.COMM_WORLD.size > 1:
        compare_distributed_transport(backend)
        return
    if shutil.which("mpirun") is None:
        if pytestconfig.getoption("--require-all-backends"):
            pytest.fail("mpirun is required for the distributed comparison")
        pytest.skip("mpirun unavailable")
    script = Path(__file__).resolve()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(script.parents[1]), os.getenv("PYTHONPATH", "")]),
               OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1")
    options = ["--oversubscribe"] if MPI.get_vendor()[0] == "Open MPI" else []
    subprocess.run(["mpirun", *options, "-n", "2", sys.executable, "-m", "mpi4py", str(script), backend],
                   check=True, env=env, timeout=180)


if __name__ == "__main__":
    assert MPI.COMM_WORLD.size == 2
    compare_distributed_transport(sys.argv[1])
