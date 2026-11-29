import numpy as np
import math
import numba
from numba.typed import Dict
from manapy.backends.compile_fun import compile
import manapy.c_api.manapy_c_api as manapy_c_api
import manapy.backends.types as types

# #########################################################
# #########################################################
# #########################################################
# #########################################################
# #########################################################

def _is_in_array(array: 'int[:]', item: 'int') -> 'int':
  """
    Check if an item is in the array
    Return the index of item inside the array if found otherwise -1

    Note:
      The number of item in the array must be array[-1]
  """
  for i in range(array[-1]):
    if item == array[i]:
      return i
  return -1


def _binary_search(array: 'int[:]', item: 'int') -> 'int':
  """
    Check if an item is in the array
    Return index >= 0 if the item is in the array otherwise -1

    Note:
      The number of item in the array must be array[-1]
  """
  size = array[-1]
  left = 0
  right = size - 1

  while left <= right:
    mid = (left + right) // 2
    mid_val = array[mid]

    if mid_val == item:
      return mid
    elif mid_val < item:
      left = mid + 1
    else:
      right = mid - 1

  return -1


def _count_max_node_cellid(cells: 'int[:, :]', res: 'int[:]'):
  """
    Determine the max neighboring cells of a node across all cells
  """

  for cell in cells:
    for i in range(cell[-1]):
      node = cell[i]
      res[node] += 1


def _create_node_cellid(cells: 'int[:, :]', node_cellid: 'int[:, :]'):
  """
    Create neighboring cells for each node
  """
  for i in range(cells.shape[0]):
    for j in range(cells[i, -1]):
      node = node_cellid[cells[i, j]]
      size = node[-1]
      node[-1] += 1
      node[size] = i

  for i in range(node_cellid.shape[0]):
    node = node_cellid[i]
    node[0:node[-1]].sort()

def _get_cell_nb_phyid(phy_faces: 'int[:, :]', node_cellid: 'int[:, :]', i_visited: 'int[:]', cell_nb_phyid: 'int[:]'):
  # Any cell that has a node that has at least a neighbor phyid
  for i in range(phy_faces.shape[0]):
    for j in range(phy_faces[i, -1]):
      nid = phy_faces[i, j]
      for k in range(node_cellid[nid, -1]):
        cell_id = node_cellid[nid, k]
        if i_visited[cell_id] != i:
          i_visited[cell_id] = i
          cell_nb_phyid[cell_id] += 1

def _count_max_cell_cellnid(cells: 'int[:, :]', node_cellid: 'int[:, :]', i_visited: 'int[:]'):
  """
    Get the maximum number of neighboring cells per cell's nodes across the mesh

    Details:
    For each cell in the mesh, we need to examine its nodes and count the cells that neighbor those nodes.
    to get all neighboring cells of the cell
    Then, determine the highest number of neighboring cells

    Args:
      cells: (cell_id => nodes of the cell)
      node_cellid: (node_id => neighboring cells of the node)

    Return:
      Maximum number of neighboring cells per cell's nodes across the mesh

    Implementation details:
      to ensure that a neighboring cell is visited only once, we set `visited[neighbor_cell] = cell_id`
      thus for the same neighboring cell `visited[neighbor_cell]` is already set by `cell_id`
      for the next cell `visited` will automatically reset because next_cell_id != all_old_cell_id
  """

  max_counter = 0
  for i in range(cells.shape[0]):
    counter = 0
    for j in range(cells[i][-1]):
      node_n = node_cellid[cells[i][j]]
      for k in range(node_n[-1]):
        if node_n[k] != i and i_visited[node_n[k]] != i:
          i_visited[node_n[k]] = i
          counter += 1
    max_counter = max(max_counter, counter)
  return max_counter


def _create_cell_cellnid(
        cells: 'int[:, :]',
        node_cellid: 'int[:, :]',
        cell_cellnid: 'int[:, :]'
):
  """
    Get all neighboring cells by collecting adjacent cells from each node of the cell.
  """

  for i in range(cells.shape[0]):
    for j in range(cells[i, -1]):
      node_n = node_cellid[cells[i][j]]
      for k in range(node_n[-1]):
        nc = node_n[k]
        size = cell_cellnid[nc, -1]
        if nc != i and (size == 0 or cell_cellnid[nc, size - 1] != i):
          cell_cellnid[nc, size] = i
          cell_cellnid[nc, -1] += 1


# #################
# Create Info
# #################

def _intersect_nodes(face_nodes: 'int[:]', nb_nodes: 'int', node_cellid: 'int[:, :]',
                     intersect_cell: 'int[:]'):
  """
    Get the common cells of neighboring cells of the face's nodes.

    Details:
    Identify the neighboring cells associated with each of the nodes that belong to a specific face.
    After identifying the neighboring cells for each of these nodes, we are interested in finding the common cells that are shared among all these neighboring cells.

    Args:
      face_nodes: nodes of the face
      nb_nodes : number of nodes of the face
      node_cellid: for each node get the neighbor cells

    Return:
      intersect_cell: array(2) common cells between all neighbors of each node (two at most)
  """
  index = 0

  intersect_cell[0] = -1
  intersect_cell[1] = -1

  cells = node_cellid[face_nodes[0]]
  for i in range(cells[-1]):
    intersect_cell[index] = cells[i]
    for j in range(1, nb_nodes):
      if _binary_search(node_cellid[face_nodes[j]], cells[i]) == -1:
        intersect_cell[index] = -1
        break
    if intersect_cell[index] != -1:
      index = index + 1
    if index >= 2:
      return


def _create_cell_faces(nodes: 'int[:]', out_faces: 'int[:, :]', size_info: 'int[:]', cell_type: 'int'):
  """
    Create cell faces

    Args:
      nodes : nodes of the cell
      cell_type :
        1 => triangle
        2 => rectangle
        3 => tetrahedron
        4 => hexahedron
        5 => pyramid

    Return:
      out_faces: faces of the cell
      size_info:
        size_info[:-1] contains number of nodes of each face
        size_info[-1] total number of faces of the cell

    Notes:
    'triangle': {'line': [[0, 1], [1, 2], [2, 0]]},
    'rectangle': {'line': [[0, 1], [1, 2], [2, 3], [3, 0]},
    'tet': {'tri': [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]},
    'hex': {'quad': [[0, 1, 2, 3], [0, 1, 4, 5], [1, 2, 5, 6],
                     [2, 3, 6, 7], [0, 3, 4, 7], [4, 5, 6, 7]]},
    'pyr': {'quad': [[0, 1, 2, 3]],
            'tri': [[0, 1, 4], [1, 2, 4], [2, 3, 4], [0, 3, 4]]}

  """
  triangle = 1
  rectangle = 2
  tetrahedron = 3
  hexahedron = 4
  pyramid = 5

  if cell_type == triangle:
    out_faces[0][0] = nodes[0]
    out_faces[0][1] = nodes[1]
    size_info[0] = 2  # number of nodes

    out_faces[1][0] = nodes[1]
    out_faces[1][1] = nodes[2]
    size_info[1] = 2

    out_faces[2][0] = nodes[2]
    out_faces[2][1] = nodes[0]
    size_info[2] = 2

    size_info[-1] = 3  # number of faces
  elif cell_type == rectangle:
    out_faces[0][0] = nodes[0]
    out_faces[0][1] = nodes[1]
    size_info[0] = 2  # number of nodes

    out_faces[1][0] = nodes[1]
    out_faces[1][1] = nodes[2]
    size_info[1] = 2

    out_faces[2][0] = nodes[2]
    out_faces[2][1] = nodes[3]
    size_info[2] = 2

    out_faces[3][0] = nodes[3]
    out_faces[3][1] = nodes[0]
    size_info[3] = 2

    size_info[-1] = 4  # number of faces
  elif cell_type == tetrahedron:
    out_faces[0][0] = nodes[0]
    out_faces[0][1] = nodes[1]
    out_faces[0][2] = nodes[2]
    size_info[0] = 3  # number of nodes

    out_faces[1][0] = nodes[0]
    out_faces[1][1] = nodes[1]
    out_faces[1][2] = nodes[3]
    size_info[1] = 3

    out_faces[2][0] = nodes[0]
    out_faces[2][1] = nodes[2]
    out_faces[2][2] = nodes[3]
    size_info[2] = 3

    out_faces[3][0] = nodes[1]
    out_faces[3][1] = nodes[2]
    out_faces[3][2] = nodes[3]
    size_info[3] = 3

    size_info[-1] = 4  # number of faces
  elif cell_type == hexahedron:
    out_faces[0][0] = nodes[0]
    out_faces[0][1] = nodes[1]
    out_faces[0][2] = nodes[2]
    out_faces[0][3] = nodes[3]
    size_info[0] = 4

    out_faces[1][0] = nodes[0]
    out_faces[1][1] = nodes[1]
    out_faces[1][2] = nodes[4]
    out_faces[1][3] = nodes[5]
    size_info[1] = 4

    out_faces[2][0] = nodes[1]
    out_faces[2][1] = nodes[2]
    out_faces[2][2] = nodes[5]
    out_faces[2][3] = nodes[6]
    size_info[2] = 4

    out_faces[3][0] = nodes[2]
    out_faces[3][1] = nodes[3]
    out_faces[3][2] = nodes[6]
    out_faces[3][3] = nodes[7]
    size_info[3] = 4

    out_faces[4][0] = nodes[0]
    out_faces[4][1] = nodes[3]
    out_faces[4][2] = nodes[4]
    out_faces[4][3] = nodes[7]
    size_info[4] = 4

    out_faces[5][0] = nodes[4]
    out_faces[5][1] = nodes[5]
    out_faces[5][2] = nodes[6]
    out_faces[5][3] = nodes[7]
    size_info[5] = 4

    size_info[-1] = 6
  elif cell_type == pyramid:
    out_faces[0][0] = nodes[0]
    out_faces[0][1] = nodes[1]
    out_faces[0][2] = nodes[2]
    out_faces[0][3] = nodes[3]
    size_info[0] = 4

    out_faces[1][0] = nodes[0]
    out_faces[1][1] = nodes[1]
    out_faces[1][2] = nodes[4]
    size_info[1] = 3

    out_faces[2][0] = nodes[1]
    out_faces[2][1] = nodes[2]
    out_faces[2][2] = nodes[4]
    size_info[2] = 3

    out_faces[3][0] = nodes[2]
    out_faces[3][1] = nodes[3]
    out_faces[3][2] = nodes[4]
    size_info[3] = 3

    out_faces[4][0] = nodes[0]
    out_faces[4][1] = nodes[3]
    out_faces[4][2] = nodes[4]
    size_info[4] = 3

    size_info[-1] = 5



def _create_info(
        cells: 'int[:, :]',
        node_cellid: 'int[:, :]',
        cell_type: 'int8[:]',
        tmp_cell_faces: 'int[:, :]',
        tmp_size_info: 'int[:]',
        tmp_cell_faces_map: 'int[:, :]',
        faces: 'int[:, :]',
        cell_faceid: 'int[:, :]',
        face_cellid: 'int[:, :]',
        cell_cellfid: 'int[:, :]',
        faces_counter: 'int[:]'
):
  """
    - Create faces
    - Create cells with their corresponding faces (cells.cellfid).
    - Create neighboring cells for each face (faces.cellid).
    - Create neighboring cells of a cell by face (cells.cellid).


      cells: cells with their nodes (cell => cell nodes)
      node_cellid: neighbor cells of each node (node => neighbor cells)
      max_nb_nodes : maximum number of nodes on faces
      max_nb_faces : maximum number of faces on cells

    Return:
      faces : (face => face nodes)
      cell_faces : (cell => cell faces)
      face_cellid : (face => neighboring cells of the face)
      faces_counter : array(1) face counter
      cell_cellfid : (cell => neighboring cells of a cell by face)

  """
  intersect_cells = np.zeros(2, dtype=types.np_int_type)

  nb_faces = (tmp_cell_faces_map.shape[1] - 1) // 2

  for i in range(cells.shape[0]):
    _create_cell_faces(cells[i], tmp_cell_faces, tmp_size_info, cell_type[i])
    # For every face of the cell[i]
    # Get the intersection of the neighboring cells of this face's nodes (N*n*n)
    # The result should be two cells `intersect_cells`
    for j in range(tmp_size_info[-1]):
      _intersect_nodes(tmp_cell_faces[j], tmp_size_info[j], node_cellid, intersect_cells)
      # The face has at most two neighbors
      # swap to make intersect_cells[0] = cell_i id
      if intersect_cells[1] == i:
        intersect_cells[1] = intersect_cells[0]
        intersect_cells[0] = i

      face_id = -1
      # Check if the face already exist
      if intersect_cells[1] != -1:
        for k in range(tmp_cell_faces_map[i, -1]):
          if tmp_cell_faces_map[i, k] == intersect_cells[1]:
            face_id = tmp_cell_faces_map[i, nb_faces + k]

      if face_id == -1:
        face_id = faces_counter[0]
        faces_counter[0] += 1
        # copy nodes from tmp_cell_faces
        for k in range(tmp_size_info[j]):
          faces[face_id, k] = tmp_cell_faces[j, k]
        faces[face_id, -1] = tmp_size_info[j]

        # Store the face in tmp_cell_faces_map for later existence verification.
        if intersect_cells[1] != -1:
          a = tmp_cell_faces_map[intersect_cells[1]]
          size = a[-1]
          a[size] = i
          a[nb_faces + size] = face_id
          a[-1] += 1

      # (cell_faces) Create cell faces
      cell_faceid[i, j] = face_id
      cell_faceid[i, -1] += 1

      # (face_cellid) Create neighboring cells of each face
      face_cellid[face_id, 0] = intersect_cells[0]
      face_cellid[face_id, 1] = intersect_cells[1]

      # (cell_cellfid) Create neighboring cells of the cell by face
      if intersect_cells[1] != -1:
        size = cell_cellfid[i, -1]
        # cell_cellfid[i, j] = intersect_cells[1]
        cell_cellfid[i, size] = intersect_cells[1]
        cell_cellfid[i, -1] += 1

# #########################################################
# #########################################################
# #########################################################

def _triangle_area_3d(a: 'float[:]', b: 'float[:]', c: 'float[:]'):
  u = b - a
  v = c - a

  # cross
  cross_x = u[1] * v[2] - u[2] * v[1]
  cross_y = u[2] * v[0] - u[0] * v[2]
  cross_z = u[0] * v[1] - u[1] * v[0]
  area = np.sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z)
  return area * 0.5


def _triangle_normal_3d(a: 'float[:]', b: 'float[:]', c: 'float[:]'):
  u = b - a
  v = c - a

  # cross
  cross = np.zeros(shape=3, dtype=a.dtype)
  cross[0] = u[1] * v[2] - u[2] * v[1]
  cross[1] = u[2] * v[0] - u[0] * v[2]
  cross[2] = u[0] * v[1] - u[1] * v[0]
  return cross


def _compute_face_info_2d(faces: 'int[:, :]', nodes: 'float[:, :]', face_cellid: 'int[:, :]',
                          cell_center: 'float[:, :]', face_measure: 'float[:]', face_center: 'float[:, :]',
                          face_normal: 'float[:, :]'):
  for i in range(faces.shape[0]):
    n0 = faces[i, 0]
    n1 = faces[i, 1]

    ux = nodes[n0, 0] - nodes[n1, 0]
    uy = nodes[n0, 1] - nodes[n1, 1]
    measure = math.sqrt(ux * ux + uy * uy)
    face_measure[i] = measure

    cx = 0.5 * (nodes[n0, 0] + nodes[n1, 0])
    cy = 0.5 * (nodes[n0, 1] + nodes[n1, 1])
    face_center[i, 0] = cx
    face_center[i, 1] = cy
    face_center[i, 2] = 0.0

    nx = -uy
    ny = ux
    left = face_cellid[i, 0]
    sx = cell_center[left, 0] - cx
    sy = cell_center[left, 1] - cy
    if nx * sx + ny * sy > 0.0:
      nx = -nx
      ny = -ny

    face_normal[i, 0] = nx
    face_normal[i, 1] = ny
    face_normal[i, 2] = 0.0


def _compute_face_info_3d(faces: 'int[:, :]', nodes: 'float[:, :]', face_cellid: 'int[:, :]',
                          cell_center: 'float[:, :]', face_measure: 'float[:]', face_center: 'float[:, :]',
                          face_normal: 'float[:, :]', face_tangent: 'float[:, :]', face_binormal: 'float[:, :]'):
  for i in range(len(faces)):
    nb_vertex = faces[i, -1]
    points = nodes[faces[i, 0:nb_vertex]]

    measure = 0
    normal = np.zeros(shape=3, dtype=points.dtype)
    if nb_vertex == 3:  # Triangle
      measure = _triangle_area_3d(points[0], points[1], points[2])
      normal[:] = _triangle_normal_3d(points[0], points[1], points[2])
    elif nb_vertex == 4:  # Rectangle
      measure = _triangle_area_3d(points[0], points[1], points[2]) + _triangle_area_3d(points[0], points[3], points[2])
      normal[:] = _triangle_normal_3d(points[0], points[1], points[2]) * 2

    # Face Measure
    face_measure[i] = measure

    # Center
    center = np.sum(points, axis=0) / nb_vertex
    face_center[i] = center[0:3]

    # Face Normal
    snorm = cell_center[face_cellid[i, 0]] - center
    if (np.dot(normal, snorm)) > 0:
      normal *= -1
    face_normal[i] = normal * 0.5  # 0.5 applicable to tetra and hexa

    # Calcul du binormal
    u = nodes[faces[i][1]] - nodes[faces[i][0]]
    face_tangent[i] = u
    face_binormal[i] = 0.5 * np.cross(u, normal)



def _get_bf_recv_part_info(phyid_recv_part_size: 'int[:]', rank: 'int', part_info: 'int[:]'):
  start = 0
  size = -1
  for i in range(0, len(phyid_recv_part_size), 2):
    if phyid_recv_part_size[i] == rank:
      size = phyid_recv_part_size[i + 1]
      break
    start += phyid_recv_part_size[i + 1]
  if size == -1:
    raise RuntimeError(f"Partition {rank} not found in {phyid_recv_part_size}")

  part_info[0] = start
  part_info[1] = size


# #########################################################
# #########################################################
# #########################################################
# #########################################################
# #########################################################

def _create_bf_cellid(phy_faces: 'int[:, :]', node_cellid: 'int[:, :]',
                      phyid_to_faceid: 'int[:]', cell_faceid: 'int[:, :]', intersect: 'int[:]', bf_cellid: 'int[:, :]'):
  #! Here a boundary cell is a cell that is connected to a physical face.
  #! It is different from a boundary cell that has a node of at least one neighbor physical face.

  for i in range(phy_faces.shape[0]):
    phy_face = phy_faces[i]
    size = phy_face[-1]
    _intersect_nodes(phy_face, size, node_cellid, intersect)
    cellid = intersect[0]
    faceid = phyid_to_faceid[i]
    if cellid == -1:
      raise RuntimeError("cellid must exist for a physical face")
    if faceid == -1:
      raise RuntimeError("faceid must exist for a physical face (High probability that the physical faces on the mesh are not well placed.)")
    face_index = -1
    for j in range(cell_faceid[cellid, -1]):
      if cell_faceid[cellid, j] == faceid:
        face_index = j
        break
    if face_index == -1:
      raise RuntimeError("faceid must exist in cell_faceid")
    bf_cellid[i, 0] = cellid
    bf_cellid[i, 1] = face_index



def _create_ghost_info(bf_cellid: 'int[:, :]', cell_center: 'float[:, :]', cell_faceid: 'int[:, :]',
                          cell_loctoglob: 'int[:]', faces: 'int[:, :]', nodes: 'float[:, :]', face_oldname: 'int[:]', face_normal: 'float[:, :]',
                          face_center: 'float[:, :]', face_measure: 'float[:]', ghost_info_int: 'int[:, :]', ghost_info_flt: 'float[:, :]', dim: 'int'):
  # Return ghost_info_flt # (0=ghostcenter_x&y&z, 3=gamma, 4=face_center_x&y&z, 7=face_normal_x&y&z)
  # Return ghost_info_int # (0=cell_id, 1=face index inside the cell, 2=face_oldname, 3=cell global id)

  for i in range(bf_cellid.shape[0]):
    cid = bf_cellid[i, 0]
    if cid == -1:
      ghost_info_int[i, 0] = -1  # periodic face: mark invalid so ghost tables skip it
      continue
    bf = bf_cellid[i, 1]  # index of the face in the cell
    fid = cell_faceid[cid, bf]

    f_center = face_center[fid]
    c_center = cell_center[cid]
    f_normal = face_normal[fid]
    n_hat = f_normal / np.linalg.norm(f_normal)
    ghostcenter = c_center - 2 * np.dot(c_center - f_center, n_hat) * n_hat

    if dim == 2:
      face_nodes = nodes[faces[fid, 0:2]]
      u = cell_center[cid] - face_nodes[1]
      v = face_nodes[0] - face_nodes[1]
      gamma = np.dot(u, v) / face_measure[fid] ** 2
    else:
      c_center = cell_center[cid]
      u = face_center[fid] - c_center
      n = face_normal[fid] / face_measure[fid]
      gamma = np.dot(u, n)

    ghost_info_flt[i, 0] = ghostcenter[0]
    ghost_info_flt[i, 1] = ghostcenter[1]
    ghost_info_flt[i, 2] = ghostcenter[2]
    ghost_info_flt[i, 3] = gamma
    ghost_info_flt[i, 4] = face_center[fid, 0]  # fc_x
    ghost_info_flt[i, 5] = face_center[fid, 1]  # fc_y
    ghost_info_flt[i, 6] = face_center[fid, 2]  # fc_z
    ghost_info_flt[i, 7] = face_normal[fid, 0]  # fn_x
    ghost_info_flt[i, 8] = face_normal[fid, 1]  # fn_y
    ghost_info_flt[i, 9] = face_normal[fid, 2]  # fn_z
    ghost_info_int[i, 0] = cid
    ghost_info_int[i, 1] = bf
    ghost_info_int[i, 2] = face_oldname[fid]
    if cell_loctoglob.shape[0] != 0:
      ghost_info_int[i, 3] = cell_loctoglob[cid]  # global_id of local cell
    ghost_info_int[i, 4] = fid
    i += 1


# #########################################################
# #########################################################
# #########################################################
# #########################################################
# #########################################################

def _create_ghost_tables(ghost_info_int: 'int[:, :]', faces: 'int[:, :]', cell_faceid: 'int[:, :]', node_cellid: 'int[:, :]', ghost_i_visited: 'int[:]', node_ghostid: 'int[:, :]', cell_ghostid: 'int[:, :]'):
  """
  * node_ghostid # [indices point to ghost_info_int for node neighboring ghost cells]
  * cell_ghostid # [indices point to ghost_info_int for cell neighboring ghost cells]
  """

  for i in range(ghost_info_int.shape[0]):
    bc = ghost_info_int[i, 0]
    if bc == -1:
      continue  # periodic face marked invalid in _create_ghost_info: no ghost table entry
    bf = ghost_info_int[i, 1]
    # face_id
    fid = cell_faceid[bc, bf]
    for j in range(faces[fid, -1]):
      nid = faces[fid, j]
      size = node_ghostid[nid, -1]
      node_ghostid[nid, -1] += 1
      node_ghostid[nid, size] = i

      # cell_ghostid
      for k in range(node_cellid[nid, -1]):
        cell_id = node_cellid[nid, k]
        if ghost_i_visited[cell_id] != i:
          ghost_i_visited[cell_id] = i
          size = cell_ghostid[cell_id, -1]
          cell_ghostid[cell_id, -1] += 1
          cell_ghostid[cell_id, size] = i

def _count_max_bcell_halophyid(cells: 'int[:, :]', b_ncellid: 'int[:]', node_halophyid: 'int[:, :]',
                              i_visited: 'int[:]'):
  max_counter = 0
  for i in range(b_ncellid.shape[0]):
    bc = b_ncellid[i]
    cell = cells[bc]
    counter = 0
    for j in range(cell[-1]):
      node_nbf = node_halophyid[cell[j]]
      for k in range(node_nbf[-1]):
        if i_visited[node_nbf[k]] != i:
          i_visited[node_nbf[k]] = i
          counter += 1
    max_counter = max(max_counter, counter)
  return max_counter


def _create_bcell_halophyid(cells: 'int[:, :]', b_ncellid: 'int[:]', node_halophyid: 'int[:, :]',
                           i_visited: 'int[:]', bcell_halophyid: 'int[:, :]'):
  # bcell_halophyid = [[cellglobal_id, physical_face_id, ..., nb_physical_face] ...]
  for i in range(b_ncellid.shape[0]):
    bc = b_ncellid[i]
    cell = cells[bc]

    bcell_halophyid[i, 0] = bc
    counter = 1
    for j in range(cell[-1]):
      node_nbf = node_halophyid[cell[j]]
      for k in range(node_nbf[-1]):
        if i_visited[node_nbf[k]] != i:
          i_visited[node_nbf[k]] = i
          bcell_halophyid[i, counter] = node_nbf[k]
          counter += 1
    bcell_halophyid[i, -1] = counter


def _get_max_b_ncellid(b_nodeid: 'int[:]', node_cellid: 'int[:, :]', b_visited: 'int8[:]'):
  cmp = 0
  for i in range(b_nodeid.shape[0]):
    nodeid = b_nodeid[i]
    for j in range(node_cellid[nodeid, -1]):
      cell = node_cellid[nodeid, j]
      if b_visited[cell] == 0:
        b_visited[cell] = 1
        cmp += 1
  return cmp


def _create_b_ncellid(b_nodeid: 'int[:]', node_cellid: 'int[:, :]', b_visited: 'int8[:]', b_ncellid: 'int[:]'):
  cmp = 0
  for i in range(b_nodeid.shape[0]):
    nodeid = b_nodeid[i]
    for j in range(node_cellid[nodeid, -1]):
      cell = node_cellid[nodeid, j]
      if b_visited[cell] == 0:
        b_visited[cell] = 1
        b_ncellid[cmp] = cell
        cmp += 1


def _create_ghost_new_index(ghost_part_size: 'int[:]', ghost_new_index: 'int[:]'):
  # all ghost_new_index[:] = -1
  # [0, 1, 2, ... start-1, -1, -1, -1, ... start, ...]
  start = ghost_part_size[0]
  end = start + ghost_part_size[1]
  cmp = 0
  for i in range(len(ghost_new_index)):
    if i < start or i >= end:
      ghost_new_index[i] = cmp
      cmp += 1
  return cmp


def _search_halo_cell(node_halo_cells: 'int[:]', halo_haloext: 'int[:, :]', item: 'int') -> int:
  # return an index point to halo_haloext of the cell global id referred by item
  # item is the global index of a neighbor cell
  for i in range(node_halo_cells[-1]):
    # for every neighbor halo cell
    n_halo_cell = node_halo_cells[i]
    g_index = halo_haloext[n_halo_cell, 0]  # get global id of the halocell
    if g_index == item:
      return n_halo_cell
  raise RuntimeError(f"{item} must be in halo_haloext of node_halo_cells {halo_haloext[node_halo_cells[0:node_halo_cells[-1]]][:, 0]}")


def _create_halo_ghost_tables(ext_ghost_info_int: 'int[:, :]',
                                 node_halophyid: 'int[:]', cell_halophyid: 'int[:]', node_haloid: 'int[:, :]',
                                 halo_halosext: 'int[:, :]',
                                 cell_haloghostid: 'int[:, :]',
                                 node_haloghostid: 'int[:, :]'):
  """
  * cell_haloghostnid [[indices point to ext_ghost_info_int]]
  * node_haloghostid [[indices point to ext_ghost_info_int]]
  """

  # cell_halophyid = [local_cell_id1, size, halophyid1, ..., local_cell_id2, ...]
  # node_halophyid = [local_node_id1, size, halophyid1, ..., local_node_id2, ...]

  i = 0
  while i + 1 < cell_halophyid.shape[0]:
    cell_id = cell_halophyid[i]
    size = cell_halophyid[i + 1]
    j = i + 2
    n = j + size
    while j < n:
      k = j - i - 2 # 0 1 2 ... size-1
      phy_id = cell_halophyid[j]
      cell_haloghostid[cell_id, k] = phy_id
      j += 1
    cell_haloghostid[cell_id, -1] = size
    i = n

  i = 0
  while i + 1 < node_halophyid.shape[0]:
    node_id = node_halophyid[i]
    size = node_halophyid[i + 1]
    j = i + 2
    n = j + size
    while j < n:
      k = j - i - 2 # 0 1 2 ... size-1
      phy_id = node_halophyid[j]
      node_haloghostid[node_id, k] = phy_id

      # get haloext of the cell
      cell_global_id = ext_ghost_info_int[phy_id, 2]
      ext_ghost_info_int[phy_id, 0] = _search_halo_cell(node_haloid[node_id], halo_halosext, cell_global_id)
      j += 1
    node_haloghostid[node_id, -1] = size
    i = n


def _create_cellfid(
        cells: 'int[:, :]',
        node_cellid: 'int[:, :]',
        cell_type: 'int8[:]',
        max_cell_faceid: 'int',
        max_face_nodeid: 'int',
        cell_cellfid: 'int[:, :]'
):
  for i in numba.prange(cells.shape[0]):
    # this function is parallelized
    intersect_cells = np.zeros(2, dtype=types.np_int_type)
    tmp_cell_faces = np.zeros(shape=(max_cell_faceid, max_face_nodeid), dtype=types.np_int_type)
    tmp_size_info = np.zeros(shape=(max_cell_faceid + 1), dtype=types.np_int_type)

    _create_cell_faces(cells[i], tmp_cell_faces, tmp_size_info, cell_type[i])
    for j in range(tmp_size_info[-1]):
      _intersect_nodes(tmp_cell_faces[j], tmp_size_info[j], node_cellid, intersect_cells)
      # The face has at most two neighbors
      # swap to make intersect_cells[0] = cell_i id
      if intersect_cells[1] == i:
        intersect_cells[1] = intersect_cells[0]
        intersect_cells[0] = i

      if intersect_cells[1] != -1:
        size = cell_cellfid[i, -1]
        cell_cellfid[i, size] = intersect_cells[1]
        cell_cellfid[i, -1] += 1


# #############################################
# Face Name
# #############################################

def _get_phyid(
        phy_faces: 'int[:, :]',
        face_nodes: 'int[:]',
        node_phyid: 'int[:, :]',
):
  sorted_face_node = np.sort(face_nodes[0:face_nodes[-1]])
  n = face_nodes[0]  # select any node, choosing node 0
  for k in range(node_phyid[n, -1]):
    phyid = node_phyid[n, k]
    if phy_faces[phyid, -1] != face_nodes[-1]:
      continue
    phyid_nodes = phy_faces[phyid][0:face_nodes[-1]]
    phyid_nodes.sort()
    if np.all(phyid_nodes == sorted_face_node):
      return phyid
  return -1


def _define_node_oldname(phy_faces: 'int[:, :]', phy_faces_name: 'int[:]', node_oldname: 'int[:]'):
  for i in range(phy_faces.shape[0]):
    name = phy_faces_name[i]
    for j in range(phy_faces[i, -1]):
      nodeid = phy_faces[i, j]
      # Select the smallest name if it exists
      if node_oldname[nodeid] == 0 or node_oldname[nodeid] > name:
        node_oldname[nodeid] = name


def _define_face_name(
        phy_faces: 'int[:, :]',
        phy_faces_name: 'int[:]',
        faces: 'int[:, :]',
        node_phyfaceid: 'int[:, :]',
        face_haloid: 'int[:]',
        face_oldname: 'int[:]',
        face_name: 'int[:]',
        phyid_to_faceid: 'int[:]',
        face_to_phyid: 'int[:]'
):
  for i in range(faces.shape[0]):
    phyid = _get_phyid(phy_faces, faces[i], node_phyfaceid)
    name = 0
    if phyid != -1:
      phyid_to_faceid[phyid] = i
      name = phy_faces_name[phyid]

    face_to_phyid[i] = phyid
    face_oldname[i] = name
    face_name[i] = name
    if face_haloid.shape[0] != 0 and face_haloid[i] != -1:
      face_name[i] = 10


# #############################################
# Halos
# #############################################

def _intersect(indices: 'int[:]', size: 'int8', array: 'int[:, :]', b_visited: 'int8[:]', intersect: 'int[:]'):
  """
  size must not exceed 127
  """
  counter = 0
  limit = intersect.shape[0]
  for i in range(limit):
    intersect[i] = -1

  for i in range(size):
    a = array[indices[i]]
    for j in range(a[-1]):
      b_visited[a[j]] = 0

  for i in range(size):
    a = array[indices[i]]
    for j in range(a[-1]):
      b_visited[a[j]] += 1
      if b_visited[a[j]] == size:
        intersect[counter] = a[j]
        counter += 1
        if counter == limit:
          return

def _create_halo_cells(cells: 'int[:, :]', faces: 'int[:, :]', node_halos: 'int[:]', node_haloid: 'int[:, :]',
                       b_visited: 'int8[:]', cell_halonid: 'int[:, :]', face_haloid: 'int[:]'):
  nb_cells = len(cells)
  nb_faces = len(faces)
  intersect_cell = np.zeros(shape=1, dtype=types.np_int_type)

  for i in range(0, len(node_halos), 2):
    node_id = node_halos[i]
    halo_id = node_halos[i + 1]
    size = node_haloid[node_id, -1]
    node_haloid[node_id, size] = halo_id
    node_haloid[node_id, -1] += 1

  for i in range(nb_faces):
    nb_nodes = np.int8(faces[i, -1])
    _intersect(faces[i, 0:nb_nodes], nb_nodes, node_haloid, b_visited, intersect_cell)
    face_haloid[i] = intersect_cell[0]

  for i in range(nb_cells):
    for j in range(cells[i, -1]):
      node = cells[i, j]
      n_halo = node_haloid[node]
      for k in range(n_halo[-1]):
        if _is_in_array(cell_halonid[i], n_halo[k]) == -1:
          size = cell_halonid[i, -1]
          cell_halonid[i, -1] += 1
          cell_halonid[i, size] = n_halo[k]


# The same as the original
def _face_gradient_info_2d(face_cellid: 'int[:,:]', faces: 'int[:,:]', face_to_phyid: 'int[:]', ghost_info_flt: 'float[:, :]', face_name: 'int[:]', face_normal: 'float[:,:]', cell_center: 'float[:,:]',
                           halo_centvol: 'float[:,:]', face_haloid: 'int[:]', nodes: 'float[:,:]',
                           face_air_diamond: 'float[:]', face_param1: 'float[:]', face_param2: 'float[:]',
                           face_param3: 'float[:]', face_param4: 'float[:]', face_f1: 'float[:,:]',
                           face_f2: 'float[:,:]', face_f3: 'float[:,:]', face_f4: 'float[:,:]',
                           cell_shift: 'float[:,:]'):
  for i in range(face_cellid.shape[0]):

    c_left = face_cellid[i][0]
    c_right = face_cellid[i][1]

    i_1 = faces[i][0]
    i_2 = faces[i][1]

    xy_1_0 = nodes[i_1][0]
    xy_1_1 = nodes[i_1][1]
    xy_2_0 = nodes[i_2][0]
    xy_2_1 = nodes[i_2][1]

    v_1_0 = cell_center[c_left][0]
    v_1_1 = cell_center[c_left][1]
    v_2_0 = 0.
    v_2_1 = 0.

    if face_name[i] == 0:
      v_2_0 = cell_center[c_right][0]
      v_2_1 = cell_center[c_right][1]
    elif face_name[i] == 11 or face_name[i] == 22:
      v_2_0 = cell_center[c_right][0] + cell_shift[c_right][0]
      v_2_1 = cell_center[c_right][1]
    elif face_name[i] == 33 or face_name[i] == 44:
      v_2_0 = cell_center[c_right][0]
      v_2_1 = cell_center[c_right][1] + cell_shift[c_right][1]
    elif face_name[i] == 10:
      v_2_0 = halo_centvol[face_haloid[i]][0]
      v_2_1 = halo_centvol[face_haloid[i]][1]
    elif face_to_phyid[i] != -1:
      ghost_id = face_to_phyid[i]
      v_2_0 = ghost_info_flt[ghost_id][0]
      v_2_1 = ghost_info_flt[ghost_id][1]

    f1_0 = v_1_0 - xy_1_0
    f1_1 = v_1_1 - xy_1_1
    f2_0 = xy_2_0 - v_1_0
    f2_1 = xy_2_1 - v_1_1
    f3_0 = v_2_0 - xy_2_0
    f3_1 = v_2_1 - xy_2_1
    f4_0 = xy_1_0 - v_2_0
    f4_1 = xy_1_1 - v_2_1

    face_f1[i][0] = f1_0
    face_f1[i][1] = f1_1
    face_f2[i][0] = f2_0
    face_f2[i][1] = f2_1
    face_f3[i][0] = f3_0
    face_f3[i][1] = f3_1
    face_f4[i][0] = f4_0
    face_f4[i][1] = f4_1

    n1 = face_normal[i][0]
    n2 = face_normal[i][1]

    air = 0.5 * ((xy_2_0 - xy_1_0) * (v_2_1 - v_1_1) + (v_1_0 - v_2_0) * (xy_2_1 - xy_1_1))
    face_air_diamond[i] = air
    inv_air2 = 1. / (2. * air)

    face_param1[i] = inv_air2 * ((f1_1 + f2_1) * n1 - (f1_0 + f2_0) * n2)
    face_param2[i] = inv_air2 * ((f2_1 + f3_1) * n1 - (f2_0 + f3_0) * n2)
    face_param3[i] = inv_air2 * ((f3_1 + f4_1) * n1 - (f3_0 + f4_0) * n2)
    face_param4[i] = inv_air2 * ((f4_1 + f1_1) * n1 - (f4_0 + f1_0) * n2)


def _face_gradient_info_3d(face_cellid: 'int[:,:]', faces: 'int[:,:]', face_to_phyid: 'int[:]', ghost_info_flt: 'float[:, :]', face_name: 'int[:]', face_normal: 'float[:,:]', cell_center: 'float[:,:]',
                           halo_centvol: 'float[:,:]', face_haloid: 'int[:]', nodes: 'float[:,:]',
                           face_air_diamond: 'float[:]', face_param1: 'float[:]', face_param2: 'float[:]',
                           face_param3: 'float[:]', face_f1: 'float[:,:]', face_f2: 'float[:,:]',
                           cell_shift: 'float[:,:]'):
  nbfaces = len(face_cellid)

  dim = 3
  v_2 = np.zeros(dim, dtype=face_air_diamond.dtype)

  for i in range(nbfaces):

    c_left = face_cellid[i][0]
    c_right = face_cellid[i][1]

    i_1 = faces[i][0]
    i_2 = faces[i][1]
    i_3 = faces[i][2]
    i_4 = i_3
    if faces[i][-1] == 4:
      i_4 = faces[i][3]

    v_1 = cell_center[c_left][0:dim]

    if face_name[i] == 0:
      v_2[:] = cell_center[c_right][0:dim]

    elif face_name[i] == 11 or face_name[i] == 22:
      v_2[0] = cell_center[c_right][0] + cell_shift[c_right][0]
      v_2[1] = cell_center[c_right][1]
      v_2[2] = cell_center[c_right][2]
    elif face_name[i] == 33 or face_name[i] == 44:
      v_2[0] = cell_center[c_right][0]
      v_2[1] = cell_center[c_right][1] + cell_shift[c_right][1]
      v_2[2] = cell_center[c_right][2]
    elif face_name[i] == 55 or face_name[i] == 66:
      v_2[0] = cell_center[c_right][0]
      v_2[1] = cell_center[c_right][1]
      v_2[2] = cell_center[c_right][2] + cell_shift[c_right][2]

    elif face_name[i] == 10:
      v_2[:] = halo_centvol[face_haloid[i]][0:dim]
    elif face_to_phyid[i] != -1:
      ghost_id = face_to_phyid[i]
      v_2[:] = ghost_info_flt[ghost_id][0:dim]
    else:
      raise RuntimeError("face_to_phyid[i]")

    s1 = v_2 - nodes[i_2][0:dim]
    s2 = nodes[i_4][0:dim] - nodes[i_2][0:dim]
    s3 = v_1 - nodes[i_2][0:dim]
    face_f1[i][:] = (0.5 * np.cross(s1, s2)) + (0.5 * np.cross(s2, s3))

    s4 = v_2 - nodes[i_3][0:dim]
    s5 = nodes[i_1][0:dim] - nodes[i_3][0:dim]
    s6 = v_1 - nodes[i_3][0:dim]
    face_f2[i][:] = (0.5 * np.cross(s4, s5)) + (0.5 * np.cross(s5, s6))

    s7 = v_2 - v_1
    n0 = face_normal[i, 0]
    n1 = face_normal[i, 1]
    n2 = face_normal[i, 2]
    face_air_diamond[i] = (n0 * s7[0]) + (n1 * s7[1]) + (n2 * s7[2])

    if face_air_diamond[i] == 0:
      raise RuntimeError("div 0")

    face_param1[i] = ((face_f1[i, 0] * n0) + (face_f1[i, 1] * n1) + (face_f1[i, 2] * n2)) / face_air_diamond[i]
    face_param2[i] = ((face_f2[i, 0] * n0) + (face_f2[i, 1] * n1) + (face_f2[i, 2] * n2)) / face_air_diamond[i]
    face_param3[i] = ((n0 * n0) + (n1 * n1) + (n2 * n2)) / face_air_diamond[i]



def _fv_face_geometry(face_cellid: 'int[:,:]', face_name: 'int[:]', face_normal: 'float[:,:]',
                            face_center: 'float[:,:]', face_haloid: 'int[:]', cell_center: 'float[:,:]',
                            halo_centvol: 'float[:,:]', cell_shift: 'float[:,:]', fv_coeff: 'float[:]',
                            fv_corrx: 'float[:]', fv_corry: 'float[:]', fv_corrz: 'float[:]',
                            fv_weight_left: 'float[:]'):
  for i in range(face_cellid.shape[0]):
    c_left = face_cellid[i, 0]
    c_right = face_cellid[i, 1]
    left_x = cell_center[c_left, 0]
    left_y = cell_center[c_left, 1]
    left_z = cell_center[c_left, 2]
    right_x = face_center[i, 0]
    right_y = face_center[i, 1]
    right_z = face_center[i, 2]
    has_right = 0
    nx = face_normal[i, 0]
    ny = face_normal[i, 1]
    nz = face_normal[i, 2]

    if face_name[i] == 0:
      right_x = cell_center[c_right, 0]
      right_y = cell_center[c_right, 1]
      right_z = cell_center[c_right, 2]
      has_right = 1
    elif face_name[i] == 11 or face_name[i] == 22:
      right_x = cell_center[c_right, 0] + cell_shift[c_right, 0]
      right_y = cell_center[c_right, 1]
      right_z = cell_center[c_right, 2]
      has_right = 1
    elif face_name[i] == 33 or face_name[i] == 44:
      right_x = cell_center[c_right, 0]
      right_y = cell_center[c_right, 1] + cell_shift[c_right, 1]
      right_z = cell_center[c_right, 2]
      has_right = 1
    elif face_name[i] == 55 or face_name[i] == 66:
      right_x = cell_center[c_right, 0]
      right_y = cell_center[c_right, 1]
      right_z = cell_center[c_right, 2] + cell_shift[c_right, 2]
      has_right = 1
    elif face_name[i] == 10:
      h = face_haloid[i]
      right_x = halo_centvol[h, 0]
      right_y = halo_centvol[h, 1]
      right_z = halo_centvol[h, 2]
      has_right = 1

    dx = right_x - left_x
    dy = right_y - left_y
    dz = right_z - left_z
    sfd = nx * dx + ny * dy + nz * dz
    if sfd == 0.0:
      raise RuntimeError("zero projected face distance in FV-like geometry")

    nsq = nx * nx + ny * ny + nz * nz
    abs_sfd = sfd
    if abs_sfd < 0.0:
      abs_sfd = -abs_sfd
    fv_coeff[i] = nsq / abs_sfd

    signed_coeff = nsq / sfd
    fv_corrx[i] = nx - signed_coeff * dx
    fv_corry[i] = ny - signed_coeff * dy
    fv_corrz[i] = nz - signed_coeff * dz

    if has_right == 1:
      dlx = face_center[i, 0] - left_x
      dly = face_center[i, 1] - left_y
      dlz = face_center[i, 2] - left_z
      drx = right_x - face_center[i, 0]
      dry = right_y - face_center[i, 1]
      drz = right_z - face_center[i, 2]
      dleft = math.sqrt(dlx * dlx + dly * dly + dlz * dlz)
      dright = math.sqrt(drx * drx + dry * dry + drz * drz)
      dist = dleft + dright
      if dist == 0.0:
        fv_weight_left[i] = 0.5
      else:
        fv_weight_left[i] = dright / dist
    else:
      fv_weight_left[i] = 1.0

def _variables_2d(cell_center: 'float[:,:]', node_cellid: 'int[:,:]', node_haloid: 'int[:,:]',
                  node_ghostid: 'int[:,:]', node_haloghostid: 'int[:,:]', node_periodicid: 'int[:,:]',
                  nodes: 'float[:,:]', node_oldname: 'int[:]',
                  ghost_info_flt: 'float[:,:]', ext_ghost_info_flt: 'float[:, :]', halo_centvol: 'float[:,:]', node_R_x: 'float[:]',
                  node_R_y: 'float[:]', node_lambda_x: 'float[:]', node_lambda_y: 'float[:]', node_number: 'int[:]',
                  cell_shift: 'float[:,:]'):
  nbnode = len(node_R_x)

  for i in range(nbnode):
    I_xx = 0.0
    I_yy = 0.0
    I_xy = 0.0

    for j in range(node_cellid[i][-1]):
      center = cell_center[node_cellid[i][j]][0:3]
      Rx = center[0] - nodes[i][0]
      Ry = center[1] - nodes[i][1]
      I_xx += (Rx * Rx)
      I_yy += (Ry * Ry)
      I_xy += (Rx * Ry)
      node_R_x[i] += Rx
      node_R_y[i] += Ry
      node_number[i] += 1

    for j in range(node_ghostid[i][-1]):
      center = ghost_info_flt[node_ghostid[i][j]][0:3]
      Rx = center[0] - nodes[i][0]
      Ry = center[1] - nodes[i][1]
      I_xx += (Rx * Rx)
      I_yy += (Ry * Ry)
      I_xy += (Rx * Ry)
      node_R_x[i] += Rx
      node_R_y[i] += Ry
      node_number[i] += 1

    # periodic boundary old vertex names)
    if node_oldname[i] >= 11:
      # Unified periodic branch with the FULL cell_shift vector, so a corner node
      # (periodic in x AND y) gets both its x- and y-partner cells imaged right.
      for j in range(node_periodicid[i][-1]):
        cell = node_periodicid[i][j]
        Rx = cell_center[cell][0] + cell_shift[cell][0] - nodes[i][0]
        Ry = cell_center[cell][1] + cell_shift[cell][1] - nodes[i][1]
        I_xx += (Rx * Rx)
        I_yy += (Ry * Ry)
        I_xy += (Rx * Ry)
        node_R_x[i] += Rx
        node_R_y[i] += Ry
        node_number[i] += 1


    for j in range(node_haloghostid[i][-1]):
      cell = node_haloghostid[i][j]

      center = ext_ghost_info_flt[cell]
      Rx = center[0] - nodes[i][0]
      Ry = center[1] - nodes[i][1]

      I_xx += (Rx * Rx)
      I_yy += (Ry * Ry)
      I_xy += (Rx * Ry)
      node_R_x[i] += Rx
      node_R_y[i] += Ry
      node_number[i] = node_number[i] + 1

      # if haloidn[i][-1] > 0:

    for j in range(node_haloid[i][-1]):
      cell = node_haloid[i][j]
      center = halo_centvol[cell][0:3]
      Rx = center[0] - nodes[i][0]
      Ry = center[1] - nodes[i][1]
      I_xx += (Rx * Rx)
      I_yy += (Ry * Ry)
      I_xy += (Rx * Ry)
      node_R_x[i] += Rx
      node_R_y[i] += Ry
      node_number[i] = node_number[i] + 1

    D = I_xx * I_yy - I_xy * I_xy

    if D == 0.0:
      raise RuntimeError("div 0")

    node_lambda_x[i] = (I_xy * node_R_y[i] - I_yy * node_R_x[i]) / D
    node_lambda_y[i] = (I_xy * node_R_x[i] - I_xx * node_R_y[i]) / D


def _variables_3d(cell_center: 'float[:,:]', node_cellid: 'int[:,:]', node_haloid: 'int[:,:]',
                  node_ghostid: 'int[:,:]', node_haloghostid: 'int[:,:]', node_periodicid: 'int[:,:]',
                  nodes: 'float[:,:]', node_oldname: 'int[:]', ghost_info_flt: 'float[:,:]',
                  ext_ghost_info_flt: 'float[:,:]', halo_centvol: 'float[:,:]', node_R_x: 'float[:]',
                  node_R_y: 'float[:]', node_R_z: 'float[:]', node_lambda_x: 'float[:]', node_lambda_y: 'float[:]',
                  node_lambda_z: 'float[:]', node_number: 'int[:]', cell_shift: 'float[:,:]'):
  nbnode = len(node_R_x)

  for i in range(nbnode):
    I_xx = 0.0
    I_yy = 0.0
    I_zz = 0.0
    I_xy = 0.0
    I_xz = 0.0
    I_yz = 0.0

    for j in range(node_cellid[i][-1]):
      center = cell_center[node_cellid[i][j]][0:3]
      Rx = center[0] - nodes[i][0]
      Ry = center[1] - nodes[i][1]
      Rz = center[2] - nodes[i][2]

      I_xx += (Rx * Rx)
      I_yy += (Ry * Ry)
      I_zz += (Rz * Rz)
      I_xy += (Rx * Ry)
      I_xz += (Rx * Rz)
      I_yz += (Ry * Rz)

      node_R_x[i] += Rx
      node_R_y[i] += Ry
      node_R_z[i] += Rz

      node_number[i] += 1

    for j in range(node_ghostid[i][-1]):
      center = ghost_info_flt[node_ghostid[i][j]][0:3]
      Rx = center[0] - nodes[i][0]
      Ry = center[1] - nodes[i][1]
      Rz = center[2] - nodes[i][2]

      I_xx += (Rx * Rx)
      I_yy += (Ry * Ry)
      I_zz += (Rz * Rz)
      I_xy += (Rx * Ry)
      I_xz += (Rx * Rz)
      I_yz += (Ry * Rz)

      node_R_x[i] += Rx
      node_R_y[i] += Ry
      node_R_z[i] += Rz

      node_number[i] += 1

    # periodic boundary old vertex names)
    if node_oldname[i] >= 11:
      # One unified periodic branch: apply the FULL cell_shift vector so that a
      # partner cell coming from ANY periodic direction is imaged correctly. An
      # edge/corner node carries partners from >1 direction (each partner cell
      # holds its own shift, zero on the non-periodic components).
      for j in range(node_periodicid[i][-1]):
        cell = node_periodicid[i][j]
        Rx = cell_center[cell][0] + cell_shift[cell][0] - nodes[i][0]
        Ry = cell_center[cell][1] + cell_shift[cell][1] - nodes[i][1]
        Rz = cell_center[cell][2] + cell_shift[cell][2] - nodes[i][2]

        I_xx += (Rx * Rx)
        I_yy += (Ry * Ry)
        I_zz += (Rz * Rz)
        I_xy += (Rx * Ry)
        I_xz += (Rx * Rz)
        I_yz += (Ry * Rz)

        node_R_x[i] += Rx
        node_R_y[i] += Ry
        node_R_z[i] += Rz
        node_number[i] = node_number[i] + 1

    for j in range(node_haloid[i][-1]):
      cell = node_haloid[i][j]
      center = halo_centvol[cell][0:3]
      Rx = center[0] - nodes[i][0]
      Ry = center[1] - nodes[i][1]
      Rz = center[2] - nodes[i][2]

      I_xx += (Rx * Rx)
      I_yy += (Ry * Ry)
      I_zz += (Rz * Rz)
      I_xy += (Rx * Ry)
      I_xz += (Rx * Rz)
      I_yz += (Ry * Rz)

      node_R_x[i] += Rx
      node_R_y[i] += Ry
      node_R_z[i] += Rz
      node_number[i] = node_number[i] + 1

    for j in range(node_haloghostid[i][-1]):
      cell = node_haloghostid[i][j]
      center = ext_ghost_info_flt[cell]
      Rx = center[0] - nodes[i][0]
      Ry = center[1] - nodes[i][1]
      Rz = center[2] - nodes[i][2]

      I_xx += (Rx * Rx)
      I_yy += (Ry * Ry)
      I_zz += (Rz * Rz)
      I_xy += (Rx * Ry)
      I_xz += (Rx * Rz)
      I_yz += (Ry * Rz)

      node_R_x[i] += Rx
      node_R_y[i] += Ry
      node_R_z[i] += Rz
      node_number[i] = node_number[i] + 1

    D = I_xx * I_yy * I_zz + 2 * I_xy * I_xz * I_yz - I_xx * I_yz * I_yz - I_yy * I_xz * I_xz - I_zz * I_xy * I_xy

    if D == 0.0:
      raise RuntimeError("div 0")

    node_lambda_x[i] = ((I_yz * I_yz - I_yy * I_zz) * node_R_x[i] + (I_xy * I_zz - I_xz * I_yz) * node_R_y[i] + (
              I_xz * I_yy - I_xy * I_yz) * node_R_z[i]) / D
    node_lambda_y[i] = ((I_xy * I_zz - I_xz * I_yz) * node_R_x[i] + (I_xz * I_xz - I_xx * I_zz) * node_R_y[i] + (
              I_yz * I_xx - I_xz * I_xy) * node_R_z[i]) / D
    node_lambda_z[i] = ((I_xz * I_yy - I_xy * I_yz) * node_R_x[i] + (I_yz * I_xx - I_xz * I_xy) * node_R_y[i] + (
              I_xy * I_xy - I_xx * I_yy) * node_R_z[i]) / D


def _create_normal_face_of_cell(cell_center: 'float[:,:]', face_center: 'float[:,:]', cell_faceid: 'int[:,:]',
                                face_normal: 'float[:,:]', cell_nf: 'float[:,:,:]'):
  # compute the outgoing normal faces for each cell
  for i in range(cell_faceid.shape[0]):
    cx = cell_center[i, 0]
    cy = cell_center[i, 1]
    cz = cell_center[i, 2]

    for j in range(cell_faceid[i, -1]):
      fid = cell_faceid[i, j]
      nx = face_normal[fid, 0]
      ny = face_normal[fid, 1]
      nz = face_normal[fid, 2]

      sx = cx - face_center[fid, 0]
      sy = cy - face_center[fid, 1]
      sz = cz - face_center[fid, 2]
      if sx * nx + sy * ny + sz * nz > 0.0:
        nx = -nx
        ny = -ny
        nz = -nz

      cell_nf[i, j, 0] = nx
      cell_nf[i, j, 1] = ny
      cell_nf[i, j, 2] = nz


def _distance_2d(x: 'float[:]', y: 'float[:]'):
  return np.sqrt((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2)


def _dist_ortho_function_2d(d_innerfaces: 'int[:]', d_boundaryfaces: 'int[:]', face_cellid: 'int[:,:]',
                            cell_center: 'float[:,:]', face_center: 'float[:,:]', face_normal: 'float[:,:]',
                            face_dist_ortho: 'float[:]'):
  for i in range(d_boundaryfaces.shape[0]):
    bf = d_boundaryfaces[i]
    K = face_cellid[bf, 0]
    u0 = face_normal[bf, 0]
    u1 = face_normal[bf, 1]
    v0 = cell_center[K, 0] - face_center[bf, 0]
    v1 = cell_center[K, 1] - face_center[bf, 1]
    dot = v0 * u0 + v1 * u1
    projection0 = cell_center[K, 0] - dot * u0
    projection1 = cell_center[K, 1] - dot * u1
    dx = cell_center[K, 0] - projection0
    dy = cell_center[K, 1] - projection1
    face_dist_ortho[bf] = 2. * math.sqrt(dx * dx + dy * dy)

  for i in range(d_innerfaces.shape[0]):
    bf = d_innerfaces[i]
    K = face_cellid[bf, 0]
    L = face_cellid[bf, 1]
    u0 = face_normal[bf, 0]
    u1 = face_normal[bf, 1]

    v0 = cell_center[K, 0] - face_center[bf, 0]
    v1 = cell_center[K, 1] - face_center[bf, 1]
    dot = v0 * u0 + v1 * u1
    projection0 = cell_center[K, 0] - dot * u0
    projection1 = cell_center[K, 1] - dot * u1
    dx = cell_center[K, 0] - projection0
    dy = cell_center[K, 1] - projection1

    v0_bis = cell_center[L, 0] - face_center[bf, 0]
    v1_bis = cell_center[L, 1] - face_center[bf, 1]
    dot_bis = v0_bis * u0 + v1_bis * u1
    projection0_bis = cell_center[L, 0] - dot_bis * u0
    projection1_bis = cell_center[L, 1] - dot_bis * u1
    dx_bis = cell_center[L, 0] - projection0_bis
    dy_bis = cell_center[L, 1] - projection1_bis
    face_dist_ortho[bf] = math.sqrt(dx * dx + dy * dy) + math.sqrt(dx_bis * dx_bis + dy_bis * dy_bis)


# #########################################################
# #########################################################
# #########################################################
# #########################################################
# #########################################################


# c_api aliases (no numba compilation involved, safe at module level)
compute_cell_center_volume_2d = manapy_c_api.compute_cell_center_area_2d
compute_cell_center_volume_3d = manapy_c_api.compute_cell_center_volume_3d


# =========================================================================
# NOTHING is compiled at import. Call setup(dim) once, uniformly on all MPI
# ranks, BEFORE using any kernel below — done at the top of Domain.create_domain
# and (idempotently) at the start of LocalDomain.__init__.
#
#  - agnostic kernels (used by partitioning AND LocalDomain) are compiled once;
#  - dimension-specific kernels are compiled only for the dimension(s) used.
#
# Nested helpers are compiled (and rebound to module globals) before the kernels
# that call them, so numba can resolve njit->njit calls.
# =========================================================================
_agnostic_done = False
_dims_done = set()

def _pair_periodic_faces(face_name: 'int[:]', face_center: 'float[:,:]',
                         face_cellid: 'int[:,:]', cell_shift: 'float[:,:]',
                         cmin: 'float[:]', name_lo: 'int', name_hi: 'int',
                         taxis0: 'int', taxis1: 'int', saxis: 'int',
                         L: 'float', dtol: 'float'):
  # Same-rank periodic face pairing (compiled). Matches faces tagged name_lo
  # (owner shift +L on component saxis) to name_hi (shift -L) by their transverse
  # coordinate(s) taxis0[,taxis1], and wires face_cellid[.,1] + cell_shift.
  # Matching is sort-based (no dict): a unique integer key is built from the
  # rounded transverse coords, both sides are argsorted, and paired in order.
  # Returns nlo on success, -1 if the two sides have different counts (cross-rank
  # leftover / malformed), -2 if a transverse key has no match.
  MULT = 2147483648  # 2^31, key = k0*MULT + k1 (fits int64 for any realistic mesh)
  nf = len(face_name)
  nlo = 0
  nhi = 0
  for i in range(nf):
    if face_name[i] == name_lo:
      nlo += 1
    elif face_name[i] == name_hi:
      nhi += 1
  if nlo == 0 and nhi == 0:
    return 0
  if nlo != nhi:
    return -1
  lo = np.empty(nlo, dtype=np.int64)
  hi = np.empty(nhi, dtype=np.int64)
  klo = np.empty(nlo, dtype=np.int64)
  khi = np.empty(nhi, dtype=np.int64)
  a = 0
  b = 0
  for i in range(nf):
    if face_name[i] == name_lo or face_name[i] == name_hi:
      k0 = np.int64((face_center[i][taxis0] - cmin[taxis0]) / dtol + 0.5)
      k1 = np.int64(0)
      if taxis1 >= 0:
        k1 = np.int64((face_center[i][taxis1] - cmin[taxis1]) / dtol + 0.5)
      key = k0 * MULT + k1
      if face_name[i] == name_lo:
        lo[a] = i
        klo[a] = key
        a += 1
      else:
        hi[b] = i
        khi[b] = key
        b += 1
  olo = np.argsort(klo)
  ohi = np.argsort(khi)
  for j in range(nlo):
    if klo[olo[j]] != khi[ohi[j]]:
      return -2
    f = lo[olo[j]]
    fb = hi[ohi[j]]
    ca = face_cellid[f][0]
    cb = face_cellid[fb][0]
    face_cellid[f][1] = cb
    face_cellid[fb][1] = ca
    cell_shift[ca][saxis] = L
    cell_shift[cb][saxis] = -L
  return nlo


def _node_periodic_bits(faces: 'int[:,:]', face_name: 'int[:]', node_bits: 'int[:]'):
  # Per-node bitmask of the periodic boundaries the node lies on, taken from the
  # periodic faces it is a vertex of. This is what lets an EDGE/CORNER node be
  # matched in every periodic direction it touches (node_oldname carries only one
  # tag and cannot express that). Bits: 1=11(x-lo) 2=22(x-hi) 4=33(y-hi)
  # 8=44(y-lo) 16=55(z-lo) 32=66(z-hi).
  nf = len(face_name)
  for f in range(nf):
    nm = face_name[f]
    bit = 0
    if nm == 11:
      bit = 1
    elif nm == 22:
      bit = 2
    elif nm == 33:
      bit = 4
    elif nm == 44:
      bit = 8
    elif nm == 55:
      bit = 16
    elif nm == 66:
      bit = 32
    if bit != 0:
      for j in range(faces[f][-1]):
        nd = faces[f][j]
        node_bits[nd] = node_bits[nd] | bit


def _accum_periodic_dir(node_bits: 'int[:]', nodes: 'float[:,:]', node_cellid: 'int[:,:]',
                        node_periodicid: 'int[:,:]', node_fill: 'int[:]', cmin: 'float[:]',
                        lo_bit: 'int', hi_bit: 'int', taxis0: 'int', taxis1: 'int', dtol: 'float'):
  # For ONE periodic axis: match the boundary nodes carrying lo_bit to those
  # carrying hi_bit by their transverse coordinate(s), and APPEND each side's
  # partner cells into node_periodicid (per-node running counter node_fill).
  # Called once per periodic axis, so an edge/corner node (which carries several
  # bits) accumulates partners from every direction. Tolerant two-pointer merge:
  # unmatched nodes (cross-rank) are left to the halo branch.
  MULT = 2147483648
  nn = len(node_bits)
  nlo = 0
  nhi = 0
  for i in range(nn):
    if (node_bits[i] & lo_bit) != 0:
      nlo += 1
    if (node_bits[i] & hi_bit) != 0:
      nhi += 1
  if nlo == 0 or nhi == 0:
    return 0
  lo = np.empty(nlo, dtype=np.int64)
  hi = np.empty(nhi, dtype=np.int64)
  klo = np.empty(nlo, dtype=np.int64)
  khi = np.empty(nhi, dtype=np.int64)
  a = 0
  b = 0
  for i in range(nn):
    haslo = (node_bits[i] & lo_bit) != 0
    hashi = (node_bits[i] & hi_bit) != 0
    if haslo or hashi:
      k0 = np.int64((nodes[i][taxis0] - cmin[taxis0]) / dtol + 0.5)
      k1 = np.int64(0)
      if taxis1 >= 0:
        k1 = np.int64((nodes[i][taxis1] - cmin[taxis1]) / dtol + 0.5)
      key = k0 * MULT + k1
      if haslo:
        lo[a] = i
        klo[a] = key
        a += 1
      if hashi:
        hi[b] = i
        khi[b] = key
        b += 1
  olo = np.argsort(klo)
  ohi = np.argsort(khi)
  ia = 0
  ib = 0
  while ia < nlo and ib < nhi:
    ka = klo[olo[ia]]
    kb = khi[ohi[ib]]
    if ka == kb:
      na = lo[olo[ia]]
      nb = hi[ohi[ib]]
      cnt_b = node_cellid[nb][-1]
      for j in range(cnt_b):
        node_periodicid[na][node_fill[na]] = node_cellid[nb][j]
        node_fill[na] += 1
      node_periodicid[na][-1] = node_fill[na]
      cnt_a = node_cellid[na][-1]
      for j in range(cnt_a):
        node_periodicid[nb][node_fill[nb]] = node_cellid[na][j]
        node_fill[nb] += 1
      node_periodicid[nb][-1] = node_fill[nb]
      ia += 1
      ib += 1
    elif ka < kb:
      ia += 1
    else:
      ib += 1
  return 0


def setup(dim):
  global _agnostic_done

  if not _agnostic_done:
    global _is_in_array, _binary_search, _intersect_nodes, _intersect
    global _create_cell_faces, _get_phyid, _search_halo_cell
    global count_max_node_cellid, create_node_cellid, create_cellfid
    global count_max_cell_cellnid, create_cell_cellnid, create_info
    global define_node_oldname, define_face_name
    global create_halo_cells, create_ghost_info, get_ghost_part_size, create_ghost_tables
    global count_max_bcell_halophyid, create_bcell_halophyid, create_ghost_new_index, create_halo_ghost_tables
    global create_normal_face_of_cell, get_max_b_ncellid, create_b_ncellid, create_bf_cellid, get_cell_nb_phyid
    global fv_face_geometry
    global pair_periodic_faces, node_periodic_bits, accum_periodic_dir

    # nested helpers first (must be dispatchers before their callers)
    _is_in_array = compile(_is_in_array)
    _binary_search = compile(_binary_search)
    _intersect_nodes = compile(_intersect_nodes)
    _intersect = compile(_intersect)
    _create_cell_faces = compile(_create_cell_faces)
    _get_phyid = compile(_get_phyid)
    _search_halo_cell = compile(_search_halo_cell)

    # agnostic entry points
    count_max_node_cellid = compile(_count_max_node_cellid)
    create_node_cellid = compile(_create_node_cellid)
    create_cellfid = compile(_create_cellfid, parallel=True)
    count_max_cell_cellnid = compile(_count_max_cell_cellnid)
    create_cell_cellnid = compile(_create_cell_cellnid)
    create_info = compile(_create_info)
    define_node_oldname = compile(_define_node_oldname)
    define_face_name = compile(_define_face_name)
    create_halo_cells = compile(_create_halo_cells)
    create_ghost_info = compile(_create_ghost_info)
    get_ghost_part_size = compile(_get_bf_recv_part_info)
    create_ghost_tables = compile(_create_ghost_tables)
    count_max_bcell_halophyid = compile(_count_max_bcell_halophyid)
    create_bcell_halophyid = compile(_create_bcell_halophyid)
    create_ghost_new_index = compile(_create_ghost_new_index)
    create_halo_ghost_tables = compile(_create_halo_ghost_tables)
    create_normal_face_of_cell = compile(_create_normal_face_of_cell)
    get_max_b_ncellid = compile(_get_max_b_ncellid)
    create_b_ncellid = compile(_create_b_ncellid)
    create_bf_cellid = compile(_create_bf_cellid)
    get_cell_nb_phyid = compile(_get_cell_nb_phyid)
    fv_face_geometry = compile(_fv_face_geometry)
    pair_periodic_faces = compile(_pair_periodic_faces)
    node_periodic_bits = compile(_node_periodic_bits)
    accum_periodic_dir = compile(_accum_periodic_dir)

    _agnostic_done = True

  if dim not in _dims_done:
    global _distance_2d, _triangle_area_3d, _triangle_normal_3d
    global compute_face_info_2d, compute_face_info_3d
    global face_gradient_info_2d, face_gradient_info_3d
    global variables_2d, variables_3d, dist_ortho_function_2d

    if dim == 2:
      _distance_2d = compile(_distance_2d)
      compute_face_info_2d = compile(_compute_face_info_2d)
      face_gradient_info_2d = compile(_face_gradient_info_2d)
      variables_2d = compile(_variables_2d)
      dist_ortho_function_2d = compile(_dist_ortho_function_2d)
    elif dim == 3:
      _triangle_area_3d = compile(_triangle_area_3d)
      _triangle_normal_3d = compile(_triangle_normal_3d)
      compute_face_info_3d = compile(_compute_face_info_3d)
      face_gradient_info_3d = compile(_face_gradient_info_3d)
      variables_3d = compile(_variables_3d)
    else:
      raise ValueError(f"Unsupported dimension: {dim}")

    _dims_done.add(dim)



def kernels_for(dim, backend=None):
  """Resolve host-side geometry kernels for one domain."""
  if backend is not None and backend.uses_native_kernels:
    return _NativeDomainKernels(backend.native.domain)
  if backend is not None and backend.name == "python":
    return _python_domain_kernels()

  import sys
  setup(dim)
  return sys.modules[__name__]


class _NativeDomainKernels:
  def __init__(self, module):
    self._module = module

  def __getattr__(self, name):
    return getattr(self._module, name)

  def compute_cell_center_volume_2d(self, cells, nodes, area, center):
    return self._module.compute_cell_center_area_2d(cells, nodes, area, center)

  def create_cellfid(self, cells, node_cellid, cell_type, max_cell_faceid, max_face_nodeid, cell_cellfid):
    return self._module.create_cellfid(cells, node_cellid, cell_type, cell_cellfid)


def _python_domain_kernels():
  # The Numba setup rebinds helper names in this module. Give pure Python
  # kernels their own globals so selecting Python after Numba stays interpreted.
  from types import FunctionType, SimpleNamespace

  namespace = globals().copy()
  exported = {}
  for name, value in list(namespace.items()):
    source = getattr(value, "py_func", value)
    if name.startswith("_") and isinstance(source, FunctionType) and source.__module__ == __name__:
      namespace[name] = FunctionType(
        source.__code__, namespace, name, source.__defaults__, source.__closure__
      )
      exported[name[1:]] = namespace[name]
  exported["compute_cell_center_volume_2d"] = compute_cell_center_volume_2d
  exported["compute_cell_center_volume_3d"] = compute_cell_center_volume_3d
  return SimpleNamespace(**exported)
