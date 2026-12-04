# -*- coding: utf-8 -*-
import math
import numpy as np


def _rhs_value_dirichlet_node(Pbordnode: 'float[:]', nodes: 'int[:]', value: 'float[:]'):
  for i in nodes:
    Pbordnode[i] = value[i]


def _rhs_value_dirichlet_face(Pbordface: 'float[:]', faces: 'int[:]', value: 'float[:]'):
  for i in faces:
    Pbordface[i] = value[i]


def _rhs_value_neumannNH_face(w_c: 'float[:]', Pbordface: 'float[:]', cellid: 'int[:,:]', faces: 'int[:]',
                             cst: 'float[:]', dist: 'float[:]'):
  for i in faces:
    val = w_c[cellid[i][0]] + cst[i] * dist[i]
    Pbordface[i] = (val + w_c[cellid[i][0]]) / 2.


# Corps grid-stride: meme source pour CPU et GPU quand le kernel s'y prete.
def ghost_value_dirichlet(start: 'int', stride: 'int', value: 'float[:]', w_ghost: 'float[:]',
                          face_cellid: 'int[:,:]', bc_faces: 'int[:]', cst: 'float[:]',
                          face_dist_ortho: 'float[:]'):
  for idx in range(start, bc_faces.shape[0], stride):
    i = bc_faces[idx]
    w_ghost[i] = value[i]


def reflect_dirichlet(start: 'int', stride: 'int', cell: 'float[:]', trace: 'float[:]',
                      ghost: 'float[:]', ids: 'int[:]', owners: 'int[:]', correction: 'float[:]'):
  """Reflect across the wall using the boundary value at the foot of the normal."""
  for j in range(start, ids.shape[0], stride):
    i = ids[j]
    ghost[i] = 2. * (trace[i] + correction[j]) - cell[owners[j]]


reflect_dirichlet_2d = reflect_dirichlet


def update_dirichlet_correction(start: 'int', stride: 'int', faces: 'float[:]', halos: 'float[:]',
                                nodes: 'float[:]', rows: 'int[:]', samples: 'int[:,:]',
                                weights: 'float[:,:]', initial: 'float[:,:]', exact: 'float[:]',
                                correction: 'float[:]'):
  for j in range(start, len(rows), stride):
    anchor = faces[samples[j, 0]] - initial[j, 0]
    trace = faces[samples[j, 0]]
    flat_faces = flat_nodes = True
    initial_varies = False
    face_change = 0.
    node_change = 0.
    nodes_updated = False
    for k in range(1, samples.shape[1]):
      i = samples[j, k]
      weight = weights[j, k - 1]
      if i < len(faces):
        value = faces[i]
      elif i < len(faces) + len(halos):
        value = halos[i - len(faces)]
      else:
        value = nodes[i - len(faces) - len(halos)]
        delta = value - initial[j, k]
        flat_nodes = flat_nodes and value == trace
        initial_varies = initial_varies or initial[j, k] != initial[j, 0]
        nodes_updated = nodes_updated or delta != 0.
        node_change += weight * (delta - anchor)
        continue
      flat_faces = flat_faces and value == trace
      initial_varies = initial_varies or initial[j, k] != initial[j, 0]
      face_change += weight * (value - initial[j, k] - anchor)
    if initial_varies and flat_faces and (flat_nodes or not nodes_updated):
      correction[rows[j]] = 0.
    else:
      correction[rows[j]] = exact[j] + face_change + (node_change if nodes_updated else 0.)


def transfer_wall_trace(start: 'int', stride: 'int', compact: 'float[:]', field: 'float[:]',
                        indices: 'int[:]', gather: 'int'):
  for j in range(start, len(indices), stride):
    if gather:
      compact[j] = field[indices[j]]
    else:
      field[indices[j]] = compact[j]


def ghost_value_neumann(start: 'int', stride: 'int', w_c: 'float[:]', w_ghost: 'float[:]',
                        face_cellid: 'int[:,:]', bc_faces: 'int[:]', cst: 'float[:]',
                        face_dist_ortho: 'float[:]'):
  for idx in range(start, bc_faces.shape[0], stride):
    i = bc_faces[idx]
    w_ghost[i] = w_c[face_cellid[i][0]]


def ghost_value_neumannNH(start: 'int', stride: 'int', w_c: 'float[:]', w_ghost: 'float[:]',
                          face_cellid: 'int[:,:]', bc_faces: 'int[:]', cst: 'float[:]',
                          face_dist_ortho: 'float[:]'):
  for idx in range(start, bc_faces.shape[0], stride):
    i = bc_faces[idx]
    w_ghost[i] = w_c[face_cellid[i][0]] + cst[i] * face_dist_ortho[i]


def ghost_value_nonslip(start: 'int', stride: 'int', w_c: 'float[:]', w_ghost: 'float[:]',
                        face_cellid: 'int[:,:]', bc_faces: 'int[:]', cst: 'float[:]',
                        face_dist_ortho: 'float[:]'):
  for idx in range(start, bc_faces.shape[0], stride):
    i = bc_faces[idx]
    w_ghost[i] = -1.0 * w_c[face_cellid[i][0]]


def haloghost_value_neumann(start: 'int', stride: 'int', w_halo: 'float[:]', w_haloghost: 'float[:]',
                            node_haloghostid: 'int[:, :]', ghost_ext_info_int: 'int[:,:]',
                            ghost_ext_info_flt: 'float[:, :]', BCindex: 'int', d_halonodes: 'int[:]',
                            cst: 'float[:]'):
  for idx in range(start, d_halonodes.shape[0], stride):
    i = d_halonodes[idx]
    for j in range(node_haloghostid[i, -1]):
      ghost_id = node_haloghostid[i, j]
      if ghost_ext_info_int[ghost_id, 1] == BCindex:
        w_haloghost[ghost_id] = w_halo[ghost_ext_info_int[ghost_id, 0]]


def haloghost_value_dirichlet(start: 'int', stride: 'int', w_halo: 'float[:]', w_haloghost: 'float[:]',
                              node_haloghostid: 'int[:, :]', ghost_ext_info_int: 'int[:,:]',
                              ghost_ext_info_flt: 'float[:, :]', BCindex: 'int', d_halonodes: 'int[:]',
                              cst: 'float[:]'):
  for idx in range(start, d_halonodes.shape[0], stride):
    i = d_halonodes[idx]
    for j in range(node_haloghostid[i, -1]):
      ghost_id = node_haloghostid[i, j]
      if ghost_ext_info_int[ghost_id, 1] == BCindex:
        w_haloghost[ghost_id] = w_halo[ghost_id]


def haloghost_value_neumannNH(start: 'int', stride: 'int', w_halo: 'float[:]', w_haloghost: 'float[:]',
                              node_haloghostid: 'int[:, :]', ghost_ext_info_int: 'int[:,:]',
                              ghost_ext_info_flt: 'float[:, :]', BCindex: 'int', d_halonodes: 'int[:]',
                              cst: 'float[:]'):
  for idx in range(start, d_halonodes.shape[0], stride):
    i = d_halonodes[idx]
    for j in range(node_haloghostid[i, -1]):
      ghost_id = node_haloghostid[i, j]
      if ghost_ext_info_int[ghost_id, 1] == BCindex:
        # Columns 0:3, 4:7 and 7:10 store mirror, face centre and area normal.
        dot = 0.
        norm_sq = 0.
        for axis in range(3):
          normal = ghost_ext_info_flt[ghost_id, 7 + axis]
          dot += (ghost_ext_info_flt[ghost_id, axis] - ghost_ext_info_flt[ghost_id, 4 + axis]) * normal
          norm_sq += normal * normal
        dist = 2. * abs(dot) / math.sqrt(norm_sq)
        w_haloghost[ghost_id] = w_halo[ghost_ext_info_int[ghost_id, 0]] + cst[ghost_id] * dist


def haloghost_value_nonslip(start: 'int', stride: 'int', w_halo: 'float[:]', w_haloghost: 'float[:]',
                            node_haloghostid: 'int[:, :]', ghost_ext_info_int: 'int[:,:]',
                            ghost_ext_info_flt: 'float[:, :]', BCindex: 'int', d_halonodes: 'int[:]',
                            cst: 'float[:]'):
  for idx in range(start, d_halonodes.shape[0], stride):
    i = d_halonodes[idx]
    for j in range(node_haloghostid[i, -1]):
      ghost_id = node_haloghostid[i, j]
      if ghost_ext_info_int[ghost_id, 1] == BCindex:
        cell = ghost_ext_info_int[ghost_id, 0]
        w_haloghost[ghost_id] = -1.0 * w_halo[cell]


# ---------------------------------------------------------------------------
# Free-slip (slip wall): vector boundary condition.
#
# The velocity vector is reflected across the boundary face so that the normal
# component vanishes at the face while the tangential component is preserved:
#       U_ghost = U_c - 2 (U_c . n) n
# This couples the velocity components, so (unlike the scalar BCs above) the
# kernels take all components together plus the face normal. The normal is
# normalised internally, so it works whether it is unit or area-scaled.
# ---------------------------------------------------------------------------
def ghost_value_slip_2d(start: 'int', stride: 'int', u_c: 'float[:]', v_c: 'float[:]',
                        u_ghost: 'float[:]', v_ghost: 'float[:]', face_cellid: 'int[:,:]',
                        bc_faces: 'int[:]', normal: 'float[:,:]'):
  for idx in range(start, bc_faces.shape[0], stride):
    i = bc_faces[idx]
    c = face_cellid[i][0]
    nx = normal[i][0]
    ny = normal[i][1]
    nrm = (nx * nx + ny * ny) ** 0.5
    nx = nx / nrm
    ny = ny / nrm
    udotn = u_c[c] * nx + v_c[c] * ny
    u_ghost[i] = u_c[c] - 2.0 * udotn * nx
    v_ghost[i] = v_c[c] - 2.0 * udotn * ny


def ghost_value_slip_3d(start: 'int', stride: 'int', u_c: 'float[:]', v_c: 'float[:]',
                        w_c: 'float[:]', u_ghost: 'float[:]', v_ghost: 'float[:]',
                        w_ghost: 'float[:]', face_cellid: 'int[:,:]', bc_faces: 'int[:]',
                        normal: 'float[:,:]'):
  for idx in range(start, bc_faces.shape[0], stride):
    i = bc_faces[idx]
    c = face_cellid[i][0]
    nx = normal[i][0]
    ny = normal[i][1]
    nz = normal[i][2]
    nrm = (nx * nx + ny * ny + nz * nz) ** 0.5
    nx = nx / nrm
    ny = ny / nrm
    nz = nz / nrm
    udotn = u_c[c] * nx + v_c[c] * ny + w_c[c] * nz
    u_ghost[i] = u_c[c] - 2.0 * udotn * nx
    v_ghost[i] = v_c[c] - 2.0 * udotn * ny
    w_ghost[i] = w_c[c] - 2.0 * udotn * nz


def haloghost_value_slip_2d(start: 'int', stride: 'int', u_halo: 'float[:]', v_halo: 'float[:]',
                            u_haloghost: 'float[:]', v_haloghost: 'float[:]',
                            node_haloghostid: 'int[:, :]', ghost_ext_info_int: 'int[:,:]',
                            ghost_ext_info_flt: 'float[:, :]', BCindex: 'int', d_halonodes: 'int[:]'):
  for idx in range(start, d_halonodes.shape[0], stride):
    i = d_halonodes[idx]
    for j in range(node_haloghostid[i, -1]):
      ghost_id = node_haloghostid[i, j]
      if ghost_ext_info_int[ghost_id, 1] == BCindex:
        c = ghost_ext_info_int[ghost_id, 0]
        nx = ghost_ext_info_flt[ghost_id, 7]
        ny = ghost_ext_info_flt[ghost_id, 8]
        nrm = (nx * nx + ny * ny) ** 0.5
        nx = nx / nrm
        ny = ny / nrm
        udotn = u_halo[c] * nx + v_halo[c] * ny
        u_haloghost[ghost_id] = u_halo[c] - 2.0 * udotn * nx
        v_haloghost[ghost_id] = v_halo[c] - 2.0 * udotn * ny


def haloghost_value_slip_3d(start: 'int', stride: 'int', u_halo: 'float[:]', v_halo: 'float[:]',
                            w_halo: 'float[:]', u_haloghost: 'float[:]', v_haloghost: 'float[:]',
                            w_haloghost: 'float[:]', node_haloghostid: 'int[:, :]',
                            ghost_ext_info_int: 'int[:,:]', ghost_ext_info_flt: 'float[:, :]',
                            BCindex: 'int', d_halonodes: 'int[:]'):
  for idx in range(start, d_halonodes.shape[0], stride):
    i = d_halonodes[idx]
    for j in range(node_haloghostid[i, -1]):
      ghost_id = node_haloghostid[i, j]
      if ghost_ext_info_int[ghost_id, 1] == BCindex:
        c = ghost_ext_info_int[ghost_id, 0]
        nx = ghost_ext_info_flt[ghost_id, 7]
        ny = ghost_ext_info_flt[ghost_id, 8]
        nz = ghost_ext_info_flt[ghost_id, 9]
        nrm = (nx * nx + ny * ny + nz * nz) ** 0.5
        nx = nx / nrm
        ny = ny / nrm
        nz = nz / nrm
        udotn = u_halo[c] * nx + v_halo[c] * ny + w_halo[c] * nz
        u_haloghost[ghost_id] = u_halo[c] - 2.0 * udotn * nx
        v_haloghost[ghost_id] = v_halo[c] - 2.0 * udotn * ny
        w_haloghost[ghost_id] = w_halo[c] - 2.0 * udotn * nz


GHOST_BODIES = {
  'dirichlet': ghost_value_dirichlet,
  'neumann':   ghost_value_neumann,
  'periodic':  ghost_value_neumann,
  'neumannNH': ghost_value_neumannNH,
  'nonslip':   ghost_value_nonslip,
}

HALOGHOST_BODIES = {
  'dirichlet': haloghost_value_dirichlet,
  'neumann':   haloghost_value_neumann,
  'periodic':  haloghost_value_neumann,
  'neumannNH': haloghost_value_neumannNH,
  'nonslip':   haloghost_value_nonslip,
}
