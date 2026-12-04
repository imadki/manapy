from importlib.util import find_spec

import meshio
import numpy as np
import pytest

from manapy.backends import types
from manapy.domain import Domain
from manapy.helpers import get_test_mesh
from manapy.testing.test_domain_helper import get_local_domains, get_reference_domain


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


@pytest.fixture(scope="session")
def trapezoid_mesh(tmp_path_factory):
  _, rectangle, _ = get_test_mesh("rectangles.msh")
  mesh = meshio.read(rectangle)
  x, y = mesh.points[:, :2].T
  height = (y - y.min()) / np.ptp(y)
  x[:] = x.min() + (x - x.min()) * (1 - .4 * height) + .15 * np.ptp(x) * height
  path = tmp_path_factory.mktemp("trapezoid") / "trapezoid.msh"
  meshio.write(path, mesh, file_format="gmsh22")
  return path


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
  for item in items:
    callspec = getattr(item, "callspec", None)
    config = callspec.params.get("config") if callspec else None
    if isinstance(config, dict) and config.get("nb_parts", 1) > 1:
      item.add_marker(pytest.mark.mpi)

@pytest.fixture(scope="class")
def config(request):
    return request.param

@pytest.fixture(scope="class")
def local_domains(config):
  nb_parts = config["nb_parts"]
  mesh_path = config["mesh_path"]
  dim = config["dim"]
  partitioning_type = config["partitioning_type"]

  return get_local_domains(nb_parts, mesh_path, dim, partitioning_type)

@pytest.fixture(scope="class")
def domain(config):
  mesh_path = config["mesh_path"]
  dim = config["dim"]
  partitioning_type = config["partitioning_type"]

  return Domain.create_domain(mesh_path, dim, partitioning_type)

@pytest.fixture(scope="class")
def reference_domain(config, local_domains):
  reference_domain_path = config["reference_domain_path"]
  dim = config["dim"]
  return get_reference_domain(reference_domain_path, dim)
