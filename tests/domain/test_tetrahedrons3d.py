from collections import Counter
from itertools import combinations
import shutil

import meshio
import numpy as np
import pytest
from manapy.api import meshgen
from manapy.testing.TestTables import *
from manapy.testing.test_domain_helper import duplicate_config
from manapy.helpers import get_test_mesh
from base_test_domain import BaseTestDomain

@pytest.mark.parametrize(
  "config",
  duplicate_config(
    [
      {
        "nb_parts": [1, 4], # There are just 6 cells
        "dim": get_test_mesh('smallTetrahedrons.msh')[0],
        "mesh_path": get_test_mesh('smallTetrahedrons.msh')[1],
        "reference_domain_path": SmallTetrahedronTables(),
        "partitioning_type": "Partitioning.Par_Nodal",
      },
      {
        "nb_parts": [1, 4, 16, 30, 100],
        "dim": get_test_mesh('tetrahedrons.msh')[0],
        "mesh_path": get_test_mesh('tetrahedrons.msh')[1],
        "reference_domain_path": "tetrahedrons.hd5",
        "partitioning_type": "Partitioning.Par_Nodal",
      },
    ]
  ),
  indirect=True
)
class TestTetrahedrons3D(BaseTestDomain):
  pass


@pytest.mark.skipif(shutil.which("gmsh") is None, reason="gmsh is required to generate a box")
def test_structured_box_boundary_matches_tetrahedra(tmp_path):
    nx, ny, nz = 2, 3, 4
    path = meshgen.box(n=(nx, ny, nz), cell_type="tetra", filename=str(tmp_path / "box.msh"))
    mesh = meshio.read(path)
    tets = mesh.cells_dict["tetra"]
    assert len(tets) == 6 * nx * ny * nz
    incidence = Counter(tuple(sorted(face)) for tet in tets for face in combinations(tet, 3))
    assert set(incidence.values()) == {1, 2}
    boundary = mesh.cells_dict["triangle"]
    tagged = Counter(tuple(sorted(face)) for face in boundary)
    assert tagged == Counter(face for face, count in incidence.items() if count == 1)

    tags = mesh.cell_data_dict["gmsh:physical"]["triangle"]
    counts = [2*ny*nz, 2*ny*nz, 2*nx*nz, 2*nx*nz, 2*nx*ny, 2*nx*ny]
    for tag, expected_count in enumerate(counts, start=1):
        faces = boundary[tags == tag]
        assert len(faces) == expected_count
        axis, side = divmod(tag - 1, 2)
        np.testing.assert_allclose(mesh.points[faces, axis], side, rtol=0, atol=1e-12)
