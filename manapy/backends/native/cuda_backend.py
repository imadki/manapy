from numba import cuda

from manapy.backends.gpu import GPUArray, GPUBackend
from manapy.backends.native.cpp_backend import NativeKernels


class CppCudaBackend(NativeKernels, GPUBackend):
  name = "cpp-cuda"

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    try:
      import cupy
    except ImportError as exc:
      raise ImportError("The cpp-cuda backend requires CuPy. Install manapy[cpp-cuda].") from exc
    self._cupy = cupy

  def _wrap_native_kernel(self, kernel):
    # Reuse the device arrays owned by Manapy/MPI. The CuPy views expose those
    # same allocations to nanobind through DLPack.
    device_cache = {}
    cupy = self._cupy

    def launch(*args):
      arrays = GPUArray.to_device_list(device_cache, args)
      with cupy.cuda.Stream.null:
        return kernel(*(cupy.asarray(arg) if cuda.is_cuda_array(arg) else arg for arg in arrays))

    return launch

  def assign(self, arr_out, value):
    with self._cupy.cuda.Stream.null:
      self._cupy.asarray(self.to_device(arr_out)).fill(value)
