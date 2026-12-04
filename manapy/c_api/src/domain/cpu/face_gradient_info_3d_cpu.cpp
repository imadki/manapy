#include "domain_compute.hpp"

#include <stdexcept>

void face_gradient_info_3d(ArrayView<const index_t, 2> face_cellid,
                            ArrayView<const index_t, 2> faces,
                            ArrayView<const index_t, 1> face_to_phyid,
                            ArrayView<const real_t, 2> ghost_info_flt,
                            ArrayView<const index_t, 1> face_name,
                            ArrayView<const real_t, 2> face_normal,
                            ArrayView<const real_t, 2> cell_center,
                            ArrayView<const real_t, 2> halo_centvol,
                            ArrayView<const index_t, 1> face_haloid,
                            ArrayView<const real_t, 2> nodes,
                            ArrayView<real_t, 1> face_air_diamond,
                            ArrayView<real_t, 1> face_param1,
                            ArrayView<real_t, 1> face_param2,
                            ArrayView<real_t, 1> face_param3,
                            ArrayView<real_t, 2> face_f1,
                            ArrayView<real_t, 2> face_f2,
                            ArrayView<const real_t, 2> cell_shift) {
  const index_t nb_faces = static_cast<index_t>(face_cellid.size(0));
  const index_t faces_last = faces.size(1) - 1;

  for (index_t i = 0; i < nb_faces; ++i) {
    const index_t c_left = face_cellid(i, 0);
    const index_t c_right = face_cellid(i, 1);

    const index_t i_1 = faces(i, 0);
    const index_t i_2 = faces(i, 1);
    const index_t i_3 = faces(i, 2);
    index_t i_4 = i_3;
    if (faces(i, faces_last) == 4)
      i_4 = faces(i, 3);

    const real_t v1x = cell_center(c_left, 0);
    const real_t v1y = cell_center(c_left, 1);
    const real_t v1z = cell_center(c_left, 2);

    real_t v2x, v2y, v2z;
    const index_t name = face_name(i);
    if (name == 0) {
      v2x = cell_center(c_right, 0);
      v2y = cell_center(c_right, 1);
      v2z = cell_center(c_right, 2);
    } else if (name == 11 || name == 22) {
      v2x = cell_center(c_right, 0) + cell_shift(c_right, 0);
      v2y = cell_center(c_right, 1);
      v2z = cell_center(c_right, 2);
    } else if (name == 33 || name == 44) {
      v2x = cell_center(c_right, 0);
      v2y = cell_center(c_right, 1) + cell_shift(c_right, 1);
      v2z = cell_center(c_right, 2);
    } else if (name == 55 || name == 66) {
      v2x = cell_center(c_right, 0);
      v2y = cell_center(c_right, 1);
      v2z = cell_center(c_right, 2) + cell_shift(c_right, 2);
    } else if (name == 10) {
      const index_t h = face_haloid(i);
      v2x = halo_centvol(h, 0);
      v2y = halo_centvol(h, 1);
      v2z = halo_centvol(h, 2);
    } else if (face_to_phyid(i) != -1) {
      const index_t ghost_id = face_to_phyid(i);
      v2x = ghost_info_flt(ghost_id, 0);
      v2y = ghost_info_flt(ghost_id, 1);
      v2z = ghost_info_flt(ghost_id, 2);
    } else {
      throw std::runtime_error("face_gradient_info_3d: face_to_phyid[i]");
    }

    const real_t acx = nodes(i_3, 0) - nodes(i_1, 0);
    const real_t acy = nodes(i_3, 1) - nodes(i_1, 1);
    const real_t acz = nodes(i_3, 2) - nodes(i_1, 2);
    const real_t bdx = nodes(i_4, 0) - nodes(i_2, 0);
    const real_t bdy = nodes(i_4, 1) - nodes(i_2, 1);
    const real_t bdz = nodes(i_4, 2) - nodes(i_2, 2);
    const real_t lrx = v2x - v1x, lry = v2y - v1y, lrz = v2z - v1z;
    const real_t n0 = face_normal(i, 0), n1c = face_normal(i, 1), n2c = face_normal(i, 2);
    const real_t winding = (acy * bdz - acz * bdy) * n0 +
                           (acz * bdx - acx * bdz) * n1c +
                           (acx * bdy - acy * bdx) * n2c;
    const real_t scale = winding >= 0 ? real_t(0.5) : real_t(-0.5);
    const real_t f1x = scale * (lry * bdz - lrz * bdy);
    const real_t f1y = scale * (lrz * bdx - lrx * bdz);
    const real_t f1z = scale * (lrx * bdy - lry * bdx);

    face_f1(i, 0) = f1x;
    face_f1(i, 1) = f1y;
    face_f1(i, 2) = f1z;

    const real_t f2x = scale * (acy * lrz - acz * lry);
    const real_t f2y = scale * (acz * lrx - acx * lrz);
    const real_t f2z = scale * (acx * lry - acy * lrx);

    face_f2(i, 0) = f2x;
    face_f2(i, 1) = f2y;
    face_f2(i, 2) = f2z;

    const real_t diamond = n0 * lrx + n1c * lry + n2c * lrz;
    face_air_diamond(i) = diamond;

    if (diamond == real_t(0))
      throw std::runtime_error("face_gradient_info_3d: div 0");

    face_param1(i) = (f1x * n0 + f1y * n1c + f1z * n2c) / diamond;
    face_param2(i) = (f2x * n0 + f2y * n1c + f2z * n2c) / diamond;
    face_param3(i) = (n0 * n0 + n1c * n1c + n2c * n2c) / diamond;
  }
}
