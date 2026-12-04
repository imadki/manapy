from importlib import import_module
from operator import attrgetter

from manapy.backends import types
from manapy.backends.cpu import CPUBackend


class IncompatibleNativeKernels(ImportError):
  """The installed kernels use different mesh geometry conventions."""


def native_module(float_precision, int_precision):
  package = f"manapy_compute_{float_precision.removeprefix('float')}_{int_precision.removeprefix('int')}"
  try:
    native = import_module(package)
  except ModuleNotFoundError as exc:
    if exc.name != package:
      raise
    raise ImportError(
      f"The C++ backends require {package}. Install manapy[cpp] or build the native kernels with CMake."
    ) from exc
  geometry = import_module(f"{package}.domain._core")
  if getattr(geometry, "geometry_api_version", None) != 1:
    raise IncompatibleNativeKernels(
      f"Incompatible geometry kernels in {geometry.__file__}. Rebuild the native kernels "
      "from this Manapy checkout and add the build directory to PYTHONPATH, or use backend='numba'."
    )
  return native


_GRIDSTRIDE_MODULES = {
  "manapy.core.variable_compute_2d": "core",
  "manapy.core.variable_compute_3d": "core",
  "manapy.boundary.bc_compute": "boundary",
}


class NativeKernels:
  uses_native_kernels = True

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    if (self.float_precision, self.int_precision) != (types.FLOAT_TYPE, types.INT_TYPE):
      raise ValueError("The native backend must use the precision of the Manapy mesh and fields.")
    self.native = native_module(self.float_precision, self.int_precision)

  def _native_function(self, module, name):
    suffix = "_cuda" if self.is_gpu and module != "domain" else ""
    return getattr(attrgetter(module)(self.native), name + suffix, None)

  def native_kernel(self, module, name):
    kernel = self._native_function(module, name)
    if kernel is None:
      raise AttributeError(f"The native module {module!r} has no {name!r} kernel for {self.name}.")
    return self._wrap_native_kernel(kernel)

  def make_gridstride_kernel(self, body, size_arg=None, **kwargs):
    module = _GRIDSTRIDE_MODULES.get(body.__module__)
    if module is not None:
      name = body.__name__.replace("centertovertex_", "center_to_vertex_")
      kernel = self._native_function(module, name)
      if kernel is not None:
        return self._wrap_native_kernel(kernel)
    return super().make_gridstride_kernel(body, size_arg=size_arg, **kwargs)

  def _wrap_native_kernel(self, kernel):
    return kernel


class CppBackend(NativeKernels, CPUBackend):
  name = "cpp"
