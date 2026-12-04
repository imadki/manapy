import shutil
from pathlib import Path

import numpy as np
import pytest

from manapy.api import meshgen
from manapy.core import Variable
from manapy.domain import Domain
from manapy.helpers import get_test_mesh
from manapy.solvers.diffusion.system import DiffusionSolver
from manapy.solvers.ls.ScipySolver import ScipySolver


@pytest.fixture(scope="module", params=[
    "smallTriangles.msh", "triangles.msh", "carre.msh", "rectangles.msh",
    "smallHybrid2D.msh", "hybrid2d.msh", "trapezoid.msh",
    "hybrid2d.geo", "quad_rectangle.geo", "quad_square.geo",
    "struct_rectangle.geo", "struct_square.geo", "uns_square.geo",
])
def operator_mesh(request, tmp_path_factory, trapezoid_mesh):
    name = request.param
    if name == "trapezoid.msh":
        return trapezoid_mesh
    if name.endswith(".msh"):
        return get_test_mesh(name)[1]
    if shutil.which("gmsh") is None:
        pytest.skip("gmsh is required to generate this mesh")
    geometry = Path(__file__).resolve().parents[2] / "meshes" / "geo" / name
    path = tmp_path_factory.mktemp("affine-mesh") / geometry.with_suffix(".msh").name
    return meshgen._run_gmsh(geometry.read_text(), 2, str(path))


def test_affine_interpolation_gradients_and_laplacian(tmp_path, monkeypatch, backend, operator_mesh):
    monkeypatch.chdir(tmp_path)
    domain = Domain.create_domain(str(operator_mesh), 2, backend=backend)
    host = domain.backend.to_host
    centers = host(domain.cells.center)
    vertices = host(domain.nodes.vertex)
    ghost_centers = host(domain.ghost.info_flt)
    ghost_faces = host(domain.ghost.faceid)
    inner = host(domain.innerfaces)
    volumes = host(domain.cells.volume)
    assert len(inner) > 0 and len(domain.periodicboundaryfaces) == 0

    field = Variable(domain=domain)
    velocity = (Variable(domain=domain), Variable(domain=domain))
    diffusion = DiffusionSolver(field, velocity, Dxx=1., Dyy=1.)
    for axis, coordinate in enumerate(("x", "y")):
        # Sample the coordinate at the mirrored ghost centers to isolate reconstruction.
        ghosts = np.zeros(domain.nbfaces, dtype=centers.dtype)
        ghosts[ghost_faces] = ghost_centers[:, axis]
        domain.backend.copy(field.ghost, ghosts)
        domain.backend.copy(field.cell, np.ascontiguousarray(centers[:, axis]))

        # Differentiation amplifies field roundoff by the inverse cell length.
        value_tol = 16 * np.finfo(field.cell.dtype).eps * max(1., np.max(abs(centers[:, axis])))
        inverse_length = np.max(np.linalg.norm(host(domain.cells.nf), axis=2).sum(axis=1) / volumes)
        gradient_tol = max(1e-10, value_tol * inverse_length)
        laplacian_tol = max(1e-9, gradient_tol * inverse_length)
        # An unwritten entry must fail even where the exact value is zero.
        domain.backend.assign(field.node, np.nan)
        domain.backend.assign(field.dissipative, np.nan)
        field.interpolate_celltonode()
        np.testing.assert_allclose(host(field.node), vertices[:, axis], rtol=0, atol=max(1e-10, value_tol),
                                   err_msg=f"nodal interpolation of {coordinate}")
        field.compute_cell_gradient()
        diffusion.explicit_dissipative()
        for component, (cell, face) in enumerate(((field.gradcellx, field.gradfacex),
                                                  (field.gradcelly, field.gradfacey))):
            derivative = float(axis == component)
            np.testing.assert_allclose(host(cell), derivative, rtol=0, atol=gradient_tol,
                                       err_msg=f"cell gradient of {coordinate}")
            np.testing.assert_allclose(host(face)[inner], derivative, rtol=0, atol=gradient_tol,
                                       err_msg=f"interior face gradient of {coordinate}")
        np.testing.assert_allclose(host(field.dissipative) / volumes, 0., rtol=0, atol=laplacian_tol,
                                   err_msg=f"cell Laplacian of {coordinate}")


@pytest.mark.skipif(shutil.which("gmsh") is None, reason="gmsh is required for mesh refinement")
@pytest.mark.parametrize("cell_type", ["quad", "triangle"])
@pytest.mark.parametrize("scheme", ["fv", "diamond"])
def test_poisson_sine_on_refined_meshes(tmp_path, monkeypatch, cell_type, scheme):
    monkeypatch.chdir(tmp_path)
    sides = ("in", "out", "bottom", "upper")
    previous_error = None
    for n in (8, 16, 32):
        path = meshgen.rectangle(n=n, cell_type=cell_type, filename=str(tmp_path / f"square-{n}.msh"))
        domain = Domain.create_domain(path, 2, backend="numba")
        field = Variable(domain=domain, BC=dict.fromkeys(sides, "dirichlet"),
                         values_dict=dict.fromkeys(sides, 0.))
        solver = ScipySolver(domain, field, scheme=scheme, reuse_mtx=False)
        x, y = domain.cells.center[:, :2].T
        exact = np.sin(np.pi * x) * np.sin(np.pi * y)
        ids = domain.cells.loctoglob
        rhs = np.empty_like(exact)
        rhs[ids] = -2 * np.pi**2 * exact
        solver(rhs)
        volumes = domain.cells.volume
        error = np.sqrt((volumes @ (solver.sol[ids] - exact)**2) / (volumes @ exact**2))

        # Two-point FV on these non-orthogonal triangles has a bounded error.
        if cell_type == "triangle" and scheme == "fv":
            assert error <= .12, (n, error)
        else:
            assert error <= .02 * (8 / n)**2, (n, error)
            if previous_error is not None:
                assert error <= previous_error / 2**1.8, (n, previous_error, error)
        previous_error = error
