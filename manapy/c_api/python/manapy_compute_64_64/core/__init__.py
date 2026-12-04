"""2D/3D compute kernels compiled for float64 data and int64 indices."""

from ._core import (
    barthlimiter_2d,
    barthlimiter_2d_cuda,
    barthlimiter_3d,
    barthlimiter_3d_cuda,
    cell_gradient_2d,
    cell_gradient_2d_cuda,
    cell_gradient_3d,
    cell_gradient_3d_cuda,
    celltoface,
    celltoface_cuda,
    center_to_vertex_2d,
    center_to_vertex_2d_cuda,
    center_to_vertex_3d,
    center_to_vertex_3d_cuda,
    face_gradient_2d,
    face_gradient_2d_cuda,
    face_gradient_3d,
    face_gradient_3d_cuda,
    facetocell,
    facetocell_cuda,
    vanalbadalimiter_2d,
    vanalbadalimiter_2d_cuda,
    vanalbadalimiter_3d,
    vanalbadalimiter_3d_cuda,
)

__all__ = [
    "barthlimiter_2d",
    "barthlimiter_2d_cuda",
    "barthlimiter_3d",
    "barthlimiter_3d_cuda",
    "cell_gradient_2d",
    "cell_gradient_2d_cuda",
    "cell_gradient_3d",
    "cell_gradient_3d_cuda",
    "celltoface",
    "celltoface_cuda",
    "center_to_vertex_2d",
    "center_to_vertex_2d_cuda",
    "center_to_vertex_3d",
    "center_to_vertex_3d_cuda",
    "reflect_dirichlet_2d",
    "reflect_dirichlet_2d_cuda",
    "face_gradient_2d",
    "face_gradient_2d_cuda",
    "face_gradient_3d",
    "face_gradient_3d_cuda",
    "facetocell",
    "facetocell_cuda",
    "vanalbadalimiter_2d",
    "vanalbadalimiter_2d_cuda",
    "vanalbadalimiter_3d",
    "vanalbadalimiter_3d_cuda",
]


# These two former core exports now belong to the boundary extension.
def __getattr__(name):
    if name in ("reflect_dirichlet_2d", "reflect_dirichlet_2d_cuda"):
        from .. import boundary
        return getattr(boundary, name.replace("_2d", ""))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__))
