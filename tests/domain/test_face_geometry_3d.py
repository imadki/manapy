"""Exact geometry of a trapezoidal frustum sharing a face with a pyramid."""
from importlib.util import find_spec

import meshio
import numpy as np
import pytest

from manapy.backends import types
from manapy.domain import Domain, Mesh


# Vertices run around each face. The vectors point out of the frustum or,
# for the four triangles, out of the pyramid. The common face has two owners.
FACE_VECTORS = {
    (0, 1, 2, 3): (0, 0, -6),
    (0, 1, 5, 4): (0, -6, 0),
    (1, 2, 6, 5): (3, 3, 3),
    (2, 3, 7, 6): (0, 3, 1.5),
    (3, 0, 4, 7): (-3, 0, 0),
    (4, 5, 6, 7): (0, 0, 1.5),
    (4, 5, 8): (0, -2, .5),
    (5, 6, 8): (1, 1, .5),
    (6, 7, 8): (0, 1, .25),
    (7, 4, 8): (-1, 0, .25),
}


@pytest.fixture
def frustum(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    points = np.array([[0, 0, 0], [4, 0, 0], [2, 2, 0], [0, 2, 0],
                       [0, 0, 2], [2, 0, 2], [1, 1, 2], [0, 1, 2], [.5, .5, 4]])
    boundary = [face for face in FACE_VECTORS if face != (4, 5, 6, 7)]
    cells = {
        "quad": [face for face in boundary if len(face) == 4],
        "triangle": [face for face in boundary if len(face) == 3],
        "hexahedron": [[0, 1, 2, 3, 4, 5, 6, 7]],
        "pyramid": [[4, 5, 6, 7, 8]],
    }
    tags = [np.ones(len(block), dtype=int) for block in cells.values()]
    path = tmp_path / "frustum.msh"
    meshio.write_points_cells(path, points, cells, file_format="gmsh22",
                              cell_data={"gmsh:physical": tags, "gmsh:geometrical": tags})
    return path


def test_mixed_mesh_face_count(frustum):
    assert Mesh(str(frustum), 3).nb_faces == len(FACE_VECTORS)


@pytest.fixture(params=["python", "numba", "cpp"])
def backend(request):
    if request.param == "cpp" and find_spec(f"manapy_compute_{types.FLOAT_TYPE[5:]}_{types.INT_TYPE[3:]}") is None:
        pytest.skip("native backend unavailable")
    return request.param


@pytest.fixture
def domain(frustum, backend):
    return Domain.create_domain(str(frustum), 3, backend=backend)


def test_face_geometry(domain):
    dom = domain
    assert dom.nbfaces == 10 and dom.nbghost == 9 and len(dom.innerfaces) == 1
    expected = {frozenset(face): (face, np.array(vector)) for face, vector in FACE_VECTORS.items()}
    for fid, row in enumerate(dom.faces.nodeid):
        vertices = tuple(row[:row[-1]])
        cycle, normal = expected.pop(frozenset(vertices))
        # Opposite vertices stay opposite even if the owner starts at another corner.
        if len(cycle) == 4:
            assert vertices[2] == cycle[(cycle.index(vertices[0]) + 2) % 4]
        owner = dom.faces.cellid[fid, 0]
        if normal @ (dom.faces.center[fid] - dom.cells.center[owner]) < 0:
            normal = -normal
        np.testing.assert_allclose(dom.faces.normal[fid], normal, atol=1e-12)
        np.testing.assert_allclose(dom.faces.mesure[fid], np.linalg.norm(normal), atol=1e-12)
        np.testing.assert_allclose(dom.faces.binormal[fid], np.cross(dom.faces.tangent[fid], normal), atol=1e-12)
    assert not expected
    for cid, row in enumerate(dom.cells.faceid):
        fids = row[:row[-1]]
        signs = np.where(dom.faces.cellid[fids, 0] == cid, 1, -1)
        np.testing.assert_allclose(signs @ dom.faces.normal[fids], 0., atol=1e-12)
    # Frustum h/3 * (A + sqrt(A*a) + a) and pyramid a*h/3.
    np.testing.assert_allclose(dom.cells.volume, np.where(dom.cells.type == 4, 7., 1.), atol=1e-12)


def test_warped_quad_area_vector(frustum, backend):
    mesh = meshio.read(frustum)
    mesh.points[2, 2] = 1.
    meshio.write(frustum, mesh, file_format="gmsh22")
    dom = Domain.create_domain(str(frustum), 3, backend=backend)
    fid, = [i for i, row in enumerate(dom.faces.nodeid) if set(row[:row[-1]]) == {0, 1, 2, 3}]
    # The two outward triangle vectors are (0,2,-4) and (1,0,-2).
    np.testing.assert_allclose(dom.faces.normal[fid], [1., 2., -6.], atol=1e-12)
    np.testing.assert_allclose(dom.faces.mesure[fid], np.sqrt(41.), atol=1e-12)


def test_diamond_geometry(domain):
    # Applying the geometric coefficients to x, y and z must give the identity.
    for fid, row in enumerate(domain.faces.nodeid):
        vertices = domain.nodes.vertex[row[:row[-1]]]
        left, right = domain.faces.cellid[fid]
        if right >= 0:
            opposite = domain.cells.center[right]
        else:
            opposite = domain.ghost.info_flt[domain.faces.ghost_id[fid], :3]
        differences = np.stack([vertices[0] - vertices[2], vertices[1] - vertices[-1],
                                opposite - domain.cells.center[left]])
        vectors = np.column_stack([domain.faces.f_1[fid], domain.faces.f_2[fid], domain.faces.normal[fid]])
        assert domain.faces.airDiamond[fid] > 0
        np.testing.assert_allclose(vectors @ differences / domain.faces.airDiamond[fid], np.eye(3), atol=1e-12)
