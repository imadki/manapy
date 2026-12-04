"""Interpolation of updated Dirichlet data between a face centre and its normal foot."""

import numpy as np


def correction_samples(domain, bc, anchors, centers, offsets):
    """Build local linear fits from face, halo-face and nodal samples of the same patch."""
    from scipy.spatial import cKDTree

    tag = bc.BCtypeindex
    faces = np.asarray(bc.BCfaces)
    halos = np.flatnonzero(domain.ghost.ext_info_int[:, 1] == tag)
    nodes = np.flatnonzero(domain.nodes.oldname == tag)
    points = np.vstack((domain.faces.center[faces, :3], domain.ghost.ext_info_flt[halos, 4:7],
                        domain.nodes.vertex[nodes, :3]))
    nf, nh = domain.nbfaces, domain.halos.sizehaloghost
    ids = np.concatenate((faces, nf + halos, nf + nh + nodes))
    host = domain.backend.to_host
    face_values, halo_values = host(bc.BCvalueface), host(bc.BCvaluehalo)
    values = np.concatenate((face_values[faces], halo_values[halos], host(bc.BCvaluenode)[nodes]))

    # Scale each patch direction before choosing neighbours. In a stretched
    # mesh the nearest samples in physical distance can all lie on one line.
    origin = points.mean(axis=0)
    _, lengths, axes = np.linalg.svd(points - origin, full_matrices=False)
    tolerance = max(64 * np.finfo(points.dtype).eps, np.sqrt(np.finfo(float).eps))
    basis = axes.T / np.where(lengths > tolerance * lengths[0], lengths, np.inf)
    patch_points = (points - origin) @ basis
    count = min(2 * domain.dim + 1, len(points))
    _, near = cKDTree(patch_points).query((centers - origin) @ basis, k=range(1, count + 1))
    displacements = (points[near] - centers[:, None, :]) @ basis
    inverse = np.linalg.pinv(displacements, rcond=tolerance)
    weights = np.einsum("ij,ijk->ik", offsets @ basis, inverse)
    anchor_values = face_values[anchors] if anchors[0] < nf else halo_values[anchors - nf]
    return np.column_stack((anchors, ids[near])), weights, np.column_stack((anchor_values, values[near]))
