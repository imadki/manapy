"""Analytical fields shared by serial and MPI reconstruction tests."""
import numpy as np

from manapy.core import Variable
from manapy.solvers.diffusion.system import DiffusionSolver


def sample_field(field, function):
    """Use analytical values at owned and mirrored centers, and exchange real halos."""
    domain = field.domain
    backend = domain.backend
    host = backend.to_host
    centers = host(domain.cells.center)[:, :3]
    backend.copy(field.cell, np.ascontiguousarray(function(centers)))
    ghosts = np.full(domain.nbfaces, np.nan, dtype=centers.dtype)
    if domain.nbghost:
        ghosts[host(domain.ghost.faceid)] = function(host(domain.ghost.info_flt)[:, :3])
    backend.copy(field.ghost, ghosts)
    if domain.halos.sizehaloghost:
        backend.copy(field.haloghost, np.ascontiguousarray(function(host(domain.ghost.ext_info_flt)[:, :3])))
    field.update_halo_value()
    if domain.nbhalos:
        np.testing.assert_allclose(host(field.halo), function(host(domain.halos.centvol)[:, :3]),
                                   rtol=0, atol=1e-12)


def check_affine_operators(domain):
    """Reproduce a basis of affine fields at every node, cell and face on this rank."""
    backend = domain.backend
    host = backend.to_host
    vertices = host(domain.nodes.vertex)[:, :3]
    volumes = host(domain.cells.volume)
    assert len(domain.periodicboundaryfaces) == 0
    field = Variable(domain=domain)
    velocity = tuple(Variable(domain=domain) for _ in range(3))
    diffusion = DiffusionSolver(field, velocity, Dxx=1., Dyy=1., Dzz=1.)
    cell_grad = (field.gradcellx, field.gradcelly, field.gradcellz)
    face_grad = (field.gradfacex, field.gradfacey, field.gradfacez)
    halo_grad = (field.gradhalocellx, field.gradhalocelly, field.gradhalocellz)
    for name, grad in zip(("1", "1+x", "1+y", "1+z"), np.vstack((np.zeros(3), np.eye(3)))):
        def affine(points):
            return 1. + points @ grad

        sample_field(field, affine)
        for output in (field.node, field.dissipative, *cell_grad, *face_grad):
            backend.assign(output, np.nan)
        field.interpolate_celltonode()
        np.testing.assert_allclose(host(field.node), affine(vertices), rtol=0, atol=1e-10,
                                   err_msg=f"nodal interpolation of {name}")
        field.compute_cell_gradient()
        diffusion.explicit_dissipative()
        for axis in range(3):
            np.testing.assert_allclose(host(cell_grad[axis]), grad[axis], rtol=0, atol=1e-10,
                                       err_msg=f"cell gradient of {name}, axis {axis}")
            np.testing.assert_allclose(host(face_grad[axis]), grad[axis], rtol=0, atol=1e-10,
                                       err_msg=f"face gradient of {name}, axis {axis}")
            if domain.nbhalos:
                np.testing.assert_allclose(host(halo_grad[axis]), grad[axis], rtol=0, atol=1e-10,
                                           err_msg=f"halo gradient of {name}, axis {axis}")
        np.testing.assert_allclose(host(field.dissipative) / volumes, 0., rtol=0, atol=1e-9,
                                   err_msg=f"cell Laplacian of {name}")
