#include "domain_compute.hpp"

#include <cmath>

void compute_face_info_3d(ArrayView<const index_t, 2> faces,
                           ArrayView<const real_t, 2> nodes,
                           ArrayView<const index_t, 2> face_cellid,
                           ArrayView<const real_t, 2> cell_center,
                           ArrayView<real_t, 1> face_measure,
                           ArrayView<real_t, 2> face_center,
                           ArrayView<real_t, 2> face_normal,
                           ArrayView<real_t, 2> face_tangent,
                           ArrayView<real_t, 2> face_binormal) {
  const index_t nb_faces = static_cast<index_t>(faces.size(0));
  const index_t faces_last = faces.size(1) - 1;

  for (index_t i = 0; i < nb_faces; ++i) {
    const index_t nb_vertex = faces(i, faces_last);

    const index_t i0 = faces(i, 0);
    const index_t i1 = faces(i, 1);
    const index_t i2 = faces(i, 2);

    // Half the cross product of the two diagonals. For a triangle D = C.
    const index_t i3 = faces(i, nb_vertex - 1);
    const real_t acx = nodes(i2, 0) - nodes(i0, 0);
    const real_t acy = nodes(i2, 1) - nodes(i0, 1);
    const real_t acz = nodes(i2, 2) - nodes(i0, 2);
    const real_t bdx = nodes(i3, 0) - nodes(i1, 0);
    const real_t bdy = nodes(i3, 1) - nodes(i1, 1);
    const real_t bdz = nodes(i3, 2) - nodes(i1, 2);
    real_t nx = real_t(0.5) * (acy * bdz - acz * bdy);
    real_t ny = real_t(0.5) * (acz * bdx - acx * bdz);
    real_t nz = real_t(0.5) * (acx * bdy - acy * bdx);
    face_measure(i) = std::sqrt(nx * nx + ny * ny + nz * nz);

    // Center: average of the nb_vertex points
    real_t center0 = real_t(0), center1 = real_t(0), center2 = real_t(0);
    for (index_t v = 0; v < nb_vertex; ++v) {
      const index_t nid = faces(i, v);
      center0 += nodes(nid, 0);
      center1 += nodes(nid, 1);
      center2 += nodes(nid, 2);
    }
    center0 /= real_t(nb_vertex);
    center1 /= real_t(nb_vertex);
    center2 /= real_t(nb_vertex);

    face_center(i, 0) = center0;
    face_center(i, 1) = center1;
    face_center(i, 2) = center2;

    // Face normal: orient away from the owning cell (face_cellid(i, 0)).
    const index_t cell = face_cellid(i, 0);
    const real_t snorm0 = cell_center(cell, 0) - center0;
    const real_t snorm1 = cell_center(cell, 1) - center1;
    const real_t snorm2 = cell_center(cell, 2) - center2;
    const real_t dot = nx * snorm0 + ny * snorm1 + nz * snorm2;
    if (dot > real_t(0)) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }

    face_normal(i, 0) = nx;
    face_normal(i, 1) = ny;
    face_normal(i, 2) = nz;

    const real_t ux = nodes(i1, 0) - nodes(i0, 0);
    const real_t uy = nodes(i1, 1) - nodes(i0, 1);
    const real_t uz = nodes(i1, 2) - nodes(i0, 2);
    face_tangent(i, 0) = ux;
    face_tangent(i, 1) = uy;
    face_tangent(i, 2) = uz;

    face_binormal(i, 0) = uy * nz - uz * ny;
    face_binormal(i, 1) = uz * nx - ux * nz;
    face_binormal(i, 2) = ux * ny - uy * nx;
  }
}
