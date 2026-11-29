# -*- coding: utf-8 -*-
from manapy.backends.compile_fun import compile
from manapy.backends.types import FLOAT_TYPE, INT_TYPE, np_int_type, np_float_type


def get_backend(name="numba", **kwargs):
  """Select Python, a Numba JIT backend, or a precompiled C++ backend."""
  key = str(name).lower()
  if key == "python":
    from manapy.backends.cpu.cpu_backend import PythonBackend
    return PythonBackend(**kwargs)
  if key == "numba":
    from manapy.backends.cpu import CPUBackend
    return CPUBackend(**kwargs)
  if key == "numba-cuda":
    from manapy.backends.gpu import GPUBackend
    return GPUBackend(**kwargs)
  if key == "cpp":
    from manapy.backends.native.cpp_backend import CppBackend
    return CppBackend(**kwargs)
  if key == "cpp-cuda":
    from manapy.backends.native.cuda_backend import CppCudaBackend
    return CppCudaBackend(**kwargs)
  raise ValueError(f"Unknown backend {name!r}. Choose python, numba, numba-cuda, cpp, or cpp-cuda.")
