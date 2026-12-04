from pathlib import Path
import shutil

import meshio
import numpy as np
import pytest
from mpi4py import MPI

from manapy.core import Variable
from manapy.domain import Domain
from manapy.solvers.diffusion.system import DiffusionSolver


@pytest.mark.parametrize(("kind", "shear"), [
    ("dirichlet", 0.), ("neumannNH", 0.), ("dirichlet", .3),
])
def test_affine_physical_boundary_3d(tmp_path, monkeypatch, backend, kind, shear):
    monkeypatch.chdir(tmp_path)
    mesh = meshio.read(Path(__file__).resolve().parents[1] / "data/meshes/smallCuboid.msh")
    mesh.points /= np.ptp(mesh.points, axis=0)
    mesh.points[:, 0] += shear * mesh.points[:, 2]
    path = tmp_path / "cube.msh"
    meshio.write(path, mesh, file_format="gmsh22")
    d = Domain.create_domain(str(path), 3, backend=backend)
    host = d.backend.to_host
    # In smallCuboid.msh the x-max and x-min faces have tags 2 and 4.
    data = dict.fromkeys(d.BCs, 0.)
    if kind == "neumannNH":
        data.update(out=1., bottom=-1.)
    else:
        data = dict.fromkeys(d.BCs, lambda x, y, z: x)
    u = Variable(domain=d, BC=dict.fromkeys(d.BCs, kind), values_dict=data)
    velocity = tuple(Variable(domain=d) for _ in range(3))
    diffusion = DiffusionSolver(u, velocity, Dxx=1., Dyy=1., Dzz=1.)
    d.backend.copy(u.cell, np.ascontiguousarray(host(d.cells.center)[:, 0]))
    diffusion.compute_fluxes()

    tol = max(1e-10, 100 * np.finfo(u.cell.dtype).eps)
    faces = host(d.ghost.faceid)
    np.testing.assert_array_equal(np.sort(faces), np.sort(host(d.boundaryfaces)))
    assert len(faces) == 24
    if kind == "dirichlet":
        expected = host(d.faces.center)[faces, 0]
    else:
        expected = host(d.ghost.info_flt)[:, 0]
        owners = host(d.faces.cellid)[faces, 0]
        separation = host(d.ghost.info_flt)[:, :3] - host(d.cells.center)[owners, :3]
        np.testing.assert_allclose(host(d.faces.dist_ortho)[faces], np.linalg.norm(separation, axis=1),
                                   atol=tol, rtol=0)
    np.testing.assert_allclose(host(u.ghost)[faces], expected, atol=tol, rtol=0)

    grad = np.column_stack([host(u.gradfacex), host(u.gradfacey), host(u.gradfacez)])
    normal = host(d.faces.normal)[faces] / host(d.faces.mesure)[faces, None]
    np.testing.assert_allclose(np.sum(grad[faces] * normal, axis=1), normal[:, 0], atol=tol, rtol=0)
    np.testing.assert_allclose(grad, np.broadcast_to([1., 0., 0.], grad.shape), atol=tol, rtol=0)
    np.testing.assert_allclose(host(u.node), host(d.nodes.vertex)[:, 0], atol=tol, rtol=0)
    u.compute_cell_gradient()
    for actual, derivative in zip((u.gradcellx, u.gradcelly, u.gradcellz), (1., 0., 0.)):
        np.testing.assert_allclose(host(actual), derivative, atol=tol, rtol=0)
    np.testing.assert_allclose(host(u.dissipative) / host(d.cells.volume), 0., atol=10 * tol, rtol=0)


@pytest.mark.parametrize("uneven", [False, pytest.param(True, marks=pytest.mark.skipif(
    shutil.which("gmsh") is None, reason="gmsh required to generate anisotropic mesh"))])
def test_updated_dirichlet_on_stretched_faces(shared_workdir, backend, uneven):
    path = shared_workdir / "stretched.msh"
    if MPI.COMM_WORLD.rank == 0:
        if uneven:
            from manapy.api import meshgen
            mesh = meshio.read(meshgen.box(n=(24, 2, 2), cell_type="hex", filename=str(path)))
            mesh.points[:, 1] += .4 * mesh.points[:, 2]
        else:
            mesh = meshio.read(Path(__file__).resolve().parents[1] / "data/meshes/cuboid.msh")
            mesh.points /= np.ptp(mesh.points, axis=0)
            mesh.points[:, 1] *= .01
            mesh.points[:, 0] += .4 * mesh.points[:, 2]
        meshio.write(path, mesh, file_format="gmsh22")
    MPI.COMM_WORLD.Barrier()
    d = Domain.create_domain(str(path), 3, backend=backend)
    host = d.backend.to_host
    u = Variable(d, dict.fromkeys(d.BCs, "dirichlet"), dict.fromkeys(d.BCs, 0.))
    slope = [0., 1., 0.] if uneven else [.7, .3, -.5]

    def impose(target, points):
        d.backend.copy(target, np.ascontiguousarray(host(points) @ slope, dtype=target.dtype))

    impose(u.cell, d.cells.center)
    for bc in u.BCs.values():
        impose(bc.BCvalueface, d.faces.center)
        impose(bc.BCvaluenode, d.nodes.vertex[:, :3])
        impose(bc.BCvaluehalo, d.ghost.ext_info_flt[:, 4:7])
    u.update_halo_value()
    u.update_ghost_value()
    u.compute_face_gradient(interpolate=True)
    for actual, derivative in zip((u.gradfacex, u.gradfacey, u.gradfacez), slope):
        np.testing.assert_allclose(host(actual), derivative, rtol=0, atol=20000 * np.finfo(u.cell.dtype).eps)
