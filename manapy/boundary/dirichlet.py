"""Geometric support for the Dirichlet trace at the foot of the wall normal."""

import numpy as np


def _face_coordinates(vertices, center, offset, dim):
    # Use the face's own tangential length scales, including on thin quadrangles.
    _, lengths, axes = np.linalg.svd(vertices - center, full_matrices=False)
    basis = axes[:dim - 1].T / lengths[:dim - 1]
    corners = (vertices - center) @ basis
    foot = offset @ basis
    if dim == 2:
        inside = corners.min() < foot[0] < corners.max()
    else:
        edges = np.roll(corners, -1, axis=0) - corners
        to_foot = foot - corners
        cross = edges[:, 0] * to_foot[:, 1] - edges[:, 1] * to_foot[:, 0]
        inside = np.all(cross > 0) or np.all(cross < 0)
        # A warped quad's projected interior need not lie on its surface.
        inside = inside and (len(lengths) < 3 or lengths[2] <= 64*np.finfo(float).eps*lengths[0])
    return basis, corners, foot, inside


def correction_samples(domain, bc, faces, offsets, value, sample):
    """Build owner stencils from incident same-patch faces, including remote ones."""
    nf, nh = domain.nbfaces, domain.halos.sizehaloghost
    geometry = domain.ghost
    tag = bc.BCtypeindex
    centers = np.vstack((domain.faces.center, geometry.ext_info_flt[:, 4:7], domain.nodes.vertex[:, :3]))
    host = domain.backend.to_host
    initial_values = np.concatenate((host(bc.BCvalueface), host(bc.BCvaluehalo), host(bc.BCvaluenode)))
    tags = np.concatenate((domain.faces.name, geometry.ext_info_int[:, 1]))
    samples, weights = [], []
    exact = np.zeros(len(faces), dtype=initial_values.dtype)
    inside_rows = []
    tolerance = 16 * np.finfo(centers.dtype).eps
    for j, face in enumerate(faces):
        row = domain.faces.nodeid[face]
        nodes = np.asarray(row[:row[-1]])
        vertices = np.asarray(domain.nodes.vertex[nodes, :3], dtype=float)
        center = np.asarray(centers[face], dtype=float)
        basis, corners, foot, inside = _face_coordinates(vertices, center, offsets[j], domain.dim)
        adjacent = set()
        for node in nodes:
            local = domain.nodes.ghostid[node]
            remote = domain.nodes.haloghostid[node]
            adjacent.update(geometry.faceid[local[:local[-1]]])
            adjacent.update(nf + remote[:remote[-1]])
        ids = np.array(sorted(i for i in adjacent if i != face and tags[i] == tag), dtype=np.intp)
        directions = (centers[ids] - center) @ basis
        # Face traces are authoritative. On a patch with too few incident faces,
        # its tagged vertices supply the otherwise undetermined tangential slope.
        lengths = np.linalg.svd(directions, compute_uv=False)
        if len(lengths) < domain.dim - 1 or lengths[-1] <= tolerance * lengths[0]:
            ids = np.concatenate((ids, nf + nh + nodes[domain.nodes.oldname[nodes] == tag]))
            directions = (centers[ids] - center) @ basis
        samples.append(ids)
        weights.append(foot @ np.linalg.pinv(directions, rcond=tolerance))
        if callable(value):
            if inside:
                inside_rows.append(j)
            else:
                vertex_values = sample(value, vertices)
                exact[j] = (foot @ np.linalg.pinv(corners)) @ (vertex_values - initial_values[face])

    if inside_rows:
        ids = faces[inside_rows]
        exact[inside_rows] = sample(value, centers[ids] + offsets[inside_rows]) - initial_values[ids]
    width = max(map(len, samples))
    indices = np.broadcast_to(faces[:, None], (len(faces), width + 1)).copy()
    coefficients = np.zeros((len(faces), width), dtype=exact.dtype)
    for j, ids in enumerate(samples):
        indices[j, 1:1 + len(ids)] = ids
        coefficients[j, :len(ids)] = weights[j]
    return indices, coefficients, initial_values[indices], exact
