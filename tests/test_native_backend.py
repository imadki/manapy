import sys
from types import ModuleType

import pytest

from manapy.backends.native.cpp_backend import IncompatibleNativeKernels, native_module


def test_unversioned_geometry_is_rejected(monkeypatch):
    package = ModuleType("manapy_compute_64_32")
    geometry = ModuleType(f"{package.__name__}.domain._core")
    geometry.__file__ = "/old-wheel/domain/_core.so"
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, geometry.__name__, geometry)

    with pytest.raises(IncompatibleNativeKernels, match="Rebuild the native kernels"):
        native_module("float64", "int32")
