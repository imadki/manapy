from pathlib import Path

import numpy as np
import pytest

from manapy.core import Variable
from manapy.domain import Domain
from manapy.solvers.diffusion.system import DiffusionSolver


SIDES = ("in", "out", "bottom", "upper")
RECTANGLES = Path(__file__).resolve().parents[1] / "data/meshes/rectangles.msh"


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
def test_affine_dirichlet_flux_on_each_face(tmp_path, monkeypatch, backend, deformed, trapezoid_mesh):
    monkeypatch.chdir(tmp_path)
    path = trapezoid_mesh if deformed else RECTANGLES
    d = Domain.create_domain(str(path), 2, backend=backend)
    host = d.backend.to_host

    def exact(x, y, z):
        return 2. + .8 * x + .5 * y

    values = dict.fromkeys(SIDES, exact)
    values["in"] = lambda x, y, z: exact(x, y, z).tolist()
    u, grad = fluxes(d, "dirichlet", values, exact(*host(d.cells.center).T))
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


def test_dirichlet_reconstruction_uses_updated_data(shared_workdir, trapezoid_mesh, backend):
    d = Domain.create_domain(str(trapezoid_mesh), 2, backend=backend)
    host = d.backend.to_host
    field = Variable(d, dict.fromkeys(SIDES, "dirichlet"),
                     dict.fromkeys(SIDES, lambda x, y, z: x + 2*y))
    vertices = host(d.nodes.vertex)[:, :2]
    centers = host(d.cells.center)[:, :2]
    face_centers = host(d.faces.center)[:, :2]
    halo_centers = host(d.ghost.ext_info_flt)[:, 4:6]
    tolerance = 100 * np.finfo(field.cell.dtype).eps
    for gradient in ([0., 0.], [-.4, .7]):
        def values(points):
            return np.ascontiguousarray(points @ gradient, dtype=field.cell.dtype)

        d.backend.copy(field.cell, values(centers))
        for bc in field.BCs.values():
            d.backend.copy(bc.BCvalueface, values(face_centers))
            d.backend.copy(bc.BCvaluenode, values(vertices))
            d.backend.copy(bc.BCvaluehalo, values(halo_centers))
        field.update_halo_value()
        field.update_ghost_value()
        field.compute_face_gradient(interpolate=True)
        field.compute_cell_gradient()
        np.testing.assert_allclose(host(field.node), values(vertices), atol=tolerance)
        for component, face, cell in zip(gradient, (field.gradfacex, field.gradfacey),
                                         (field.gradcellx, field.gradcelly)):
            np.testing.assert_allclose(host(face), component, atol=tolerance)
            np.testing.assert_allclose(host(cell), component, atol=tolerance)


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
