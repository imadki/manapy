"""Analytical tests for 3D finite-volume reconstruction and diffusion."""
import shutil

import numpy as np
import pytest

from manapy.api import meshgen
from manapy.core import Variable
from manapy.domain import Domain
from manapy.helpers import get_test_mesh
from manapy.solvers.diffusion.system import DiffusionSolver
from manapy.solvers.ls.ScipySolver import ScipySolver
from operator_checks_3d import check_affine_operators, sample_field


@pytest.mark.parametrize("mesh", [
    "smallTetrahedrons.msh", "tetrahedrons.msh", "smallCuboid.msh", "cuboid.msh",
    "smallHybrid3d.msh", "hybrid3d.msh", "pyramids3d.msh",
])
def test_affine_interpolation_gradients_and_laplacian(tmp_path, monkeypatch, backend, mesh):
    monkeypatch.chdir(tmp_path)
    domain = Domain.create_domain(get_test_mesh(mesh)[1], 3, backend=backend)
    assert len(domain.innerfaces) > 0 and domain.nbghost > 0
    check_affine_operators(domain)


def test_nonzero_quadratic_laplacian(tmp_path, monkeypatch, backend):
    monkeypatch.chdir(tmp_path)
    domain = Domain.create_domain(get_test_mesh("cuboid.msh")[1], 3, backend=backend)
    field = Variable(domain=domain)
    velocity = tuple(Variable(domain=domain) for _ in range(3))
    diffusion = DiffusionSolver(field, velocity, Dxx=1., Dyy=1., Dzz=1.)
    # On this Cartesian grid the difference of center values gives the exact
    # normal derivative of a quadratic at every face, including boundary faces.
    sample_field(field, lambda p: p[:, 0]**2 + 2*p[:, 1]**2 + 4*p[:, 2]**2)
    domain.backend.assign(field.dissipative, np.nan)
    diffusion.explicit_dissipative(interpolate=True)
    host = domain.backend.to_host
    np.testing.assert_allclose(host(field.dissipative) / host(domain.cells.volume),
                               14., rtol=0, atol=1e-9)


@pytest.mark.skipif(shutil.which("gmsh") is None, reason="gmsh is required for mesh refinement")
@pytest.mark.parametrize(("cell_type", "scheme"), [
    ("hex", "fv"), ("hex", "diamond"), ("tetra", "diamond"),
])
def test_poisson_sine_under_refinement(tmp_path, monkeypatch, cell_type, scheme):
    monkeypatch.chdir(tmp_path)
    sides = ("in", "out", "bottom", "upper", "front", "back")
    errors = []
    for n in (3, 6, 12):
        path = meshgen.box(n=n, cell_type=cell_type, filename=str(tmp_path / f"cube-{n}.msh"))
        domain = Domain.create_domain(path, 3, backend="numba")
        field = Variable(domain=domain, BC=dict.fromkeys(sides, "dirichlet"),
                         values_dict=dict.fromkeys(sides, 0.))
        solver = ScipySolver(domain, field, scheme=scheme, reuse_mtx=False)
        exact = np.prod(np.sin(np.pi * domain.cells.center[:, :3]), axis=1)
        ids = domain.cells.loctoglob
        rhs = np.empty_like(exact)
        rhs[ids] = -3 * np.pi**2 * exact
        solver(rhs)
        solution = solver.sol[ids]
        volumes = domain.cells.volume
        errors.append(np.sqrt((volumes @ (solution - exact)**2) / (volumes @ exact**2)))

        if cell_type == "hex":
            # The sampled sine is an eigenvector of the Cartesian Laplacian.
            # In each direction its eigenvalue is -4*n**2*sin(pi/(2*n))**2.
            amplitude = (np.pi / (2*n*np.sin(np.pi / (2*n))))**2
            np.testing.assert_allclose(solution, amplitude * exact, rtol=1e-9, atol=1e-10)

    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    minimum_order = 1.8 if cell_type == "hex" else 1.4
    assert np.all(orders > minimum_order), (errors, orders)
    assert errors[-1] < .01, errors
