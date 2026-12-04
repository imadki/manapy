#include "domain_compute.hpp"

#include <cmath>

void dist_ortho_function_2d(ArrayView<const index_t, 1> d_innerfaces,
                             ArrayView<const index_t, 1> d_boundaryfaces,
                             ArrayView<const index_t, 2> face_cellid,
                             ArrayView<const real_t, 2> cell_center,
                             ArrayView<const real_t, 2> face_center,
                             ArrayView<const real_t, 2> face_normal,
                             ArrayView<real_t, 1> face_dist_ortho) {
  // Face normals have length equal to the edge length.
  for (index_t i = 0; i < static_cast<index_t>(d_boundaryfaces.size(0)); ++i) {
    const index_t face = d_boundaryfaces(i);
    const index_t cell = face_cellid(face, 0);
    const real_t nx = face_normal(face, 0), ny = face_normal(face, 1);
    const real_t dx = cell_center(cell, 0) - face_center(face, 0);
    const real_t dy = cell_center(cell, 1) - face_center(face, 1);
    face_dist_ortho(face) = real_t(2) * std::abs(dx * nx + dy * ny) / std::hypot(nx, ny);
  }
  for (index_t i = 0; i < static_cast<index_t>(d_innerfaces.size(0)); ++i) {
    const index_t face = d_innerfaces(i);
    const index_t left = face_cellid(face, 0), right = face_cellid(face, 1);
    const real_t nx = face_normal(face, 0), ny = face_normal(face, 1);
    const real_t dx = cell_center(right, 0) - cell_center(left, 0);
    const real_t dy = cell_center(right, 1) - cell_center(left, 1);
    face_dist_ortho(face) = std::abs(dx * nx + dy * ny) / std::hypot(nx, ny);
  }
}
