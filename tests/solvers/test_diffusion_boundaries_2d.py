from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np
import pytest

from manapy.backends import types
from manapy.core import Variable
from manapy.domain import Domain
from manapy.solvers.diffusion.system import DiffusionSolver


SIDES = ("in", "out", "bottom", "upper")
RECTANGLES = Path(__file__).resolve().parents[1] / "data/meshes/rectangles.msh"


@pytest.fixture(params=["python", "numba", "cpp", "numba-cuda", "cpp-cuda"])
def backend(request):
    name = request.param
    if name.endswith("cuda"):
        from numba import cuda
        if not cuda.is_available():
            pytest.skip("CUDA device unavailable")
    if name.startswith("cpp"):
        module = f"manapy_compute_{types.FLOAT_TYPE[5:]}_{types.INT_TYPE[3:]}"
        if find_spec(module) is None:
            pytest.skip(f"{module} unavailable")
    return name


def fluxes(domain, kind, data, initial):
    field = Variable(domain=domain, BC=dict.fromkeys(SIDES, kind), values_dict=data)
    velocity = tuple(Variable(domain=domain) for _ in range(2))
    solver = DiffusionSolver(field, velocity, Dxx=1., Dyy=1.)
    domain.backend.copy(field.cell, np.ascontiguousarray(initial))
    solver.compute_fluxes()
    host = domain.backend.to_host
    gradient = np.column_stack((host(field.gradfacex), host(field.gradfacey)))
    return field, gradient


@pytest.mark.parametrize("deformed", [False, True], ids=["rectangle", "trapezoid"])
def test_affine_dirichlet_flux_on_each_face(tmp_path, monkeypatch, backend, deformed):
    monkeypatch.chdir(tmp_path)
    path = RECTANGLES
    if deformed:
        mesh = meshio.read(path)
        x, y = mesh.points[:, :2].T
        height = (y - y.min()) / np.ptp(y)
        x[:] = x.min() + (x - x.min()) * (1 - .4 * height) + .15 * np.ptp(x) * height
        path = tmp_path / "trapezoid.msh"
        meshio.write(path, mesh, file_format="gmsh22")
    d = Domain.create_domain(str(path), 2, backend=backend)
    host = d.backend.to_host

    def exact(x, y, z):
        return 2. + .8 * x + .5 * y

    u, grad = fluxes(d, "dirichlet", dict.fromkeys(SIDES, exact), exact(*host(d.cells.center).T))
    faces = host(d.boundaryfaces)
    np.testing.assert_array_equal(np.sort(host(u.dirichletfaces)), np.sort(faces))
    assert len(faces) > 0
    normal = host(d.faces.normal)[faces, :2] / host(d.faces.mesure)[faces, None]
    np.testing.assert_allclose(np.sum(grad[faces] * normal, axis=1), normal @ [.8, .5], atol=1e-10, rtol=0)
    # The publicly exposed face trace is also used by the advective solver.
    np.testing.assert_allclose(host(u.ghost)[faces], exact(*host(d.faces.center)[faces].T), atol=1e-12, rtol=0)
    np.testing.assert_allclose(host(u.dissipative) / host(d.cells.volume), 0, atol=1e-10, rtol=0)


def test_prescribed_neumann_derivative_on_each_face(tmp_path, monkeypatch, backend):
    monkeypatch.chdir(tmp_path)
    d = Domain.create_domain(str(RECTANGLES), 2, backend=backend)
    host = d.backend.to_host
    values = {"in": -1., "out": 1., "bottom": 0., "upper": 0.}
    centers = host(d.cells.center)
    u, grad = fluxes(d, "neumannNH", values, centers[:, 0])
    for side, prescribed in values.items():
        faces = host(u.BCs[side].BCfaces)
        assert len(faces) > 0
        normal = host(d.faces.normal)[faces, :2] / host(d.faces.mesure)[faces, None]
        np.testing.assert_allclose(np.sum(grad[faces] * normal, axis=1), prescribed, atol=1e-10, rtol=0)
    face_ids = host(d.ghost.faceid)
    owner = host(d.faces.cellid)[face_ids, 0]
    mirror = host(d.ghost.info_flt)[:, :2]
    np.testing.assert_allclose(host(d.faces.dist_ortho)[face_ids], np.linalg.norm(mirror - centers[owner, :2], axis=1))
    np.testing.assert_allclose(host(u.dissipative) / host(d.cells.volume), 0, atol=1e-10, rtol=0)


@pytest.mark.parametrize("scheme", ["fv", "diamond"])
def test_affine_dirichlet_poisson_rhs_reaches_scipy(tmp_path, monkeypatch, backend, scheme):
    from manapy.solvers.ls.ScipySolver import ScipySolver

    monkeypatch.chdir(tmp_path)
    domain = Domain.create_domain(str(RECTANGLES), 2, backend=backend)

    def exact(x, y, z):
        return 2. + .8 * x + .5 * y

    field = Variable(domain=domain, BC=dict.fromkeys(SIDES, "dirichlet"),
                     values_dict=dict.fromkeys(SIDES, exact))
    solver = ScipySolver(domain, field, scheme=scheme, reuse_mtx=False)
    ids = domain.backend.to_host(domain.cells.loctoglob)
    reference = np.empty(domain.nbcells)
    reference[ids] = exact(*domain.backend.to_host(domain.cells.center).T)
    for _ in range(2):
        solver()
        np.testing.assert_allclose(solver.rhs0, solver.mat @ reference, rtol=0, atol=1e-10)
        np.testing.assert_allclose(solver.sol, reference, rtol=0, atol=1e-10)
