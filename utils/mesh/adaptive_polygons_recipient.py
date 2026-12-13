# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative dense polygon geometry preparation for Adaptive Polygons.

Return None for unsupported topology so the caller can retain BMesh behavior.
Normals are Newell area vectors, including non-planar quads. Use float32
coordinates to match Blender mesh storage and float64 intermediates.
"""
import numpy as np

# Bound the cost of the convexity check on experimental n-gon groups.
MAX_NGON_SIDES = 32


def prepare_dense_faces(vertices, faces):
    if not len(faces):
        return None
    width = len(faces[0])
    if not 3 <= width <= MAX_NGON_SIDES or any(len(f) != width for f in faces):
        return None
    indices = np.asarray(faces)
    if indices.ndim != 2 or indices.dtype.kind not in 'iu':
        return None
    coords = np.asarray(vertices, dtype=np.float32).astype(np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        return None
    return _prepare_face_group(coords, indices)


def _prepare_face_group(coords, indices):
    if np.any(indices < 0) or np.any(indices >= len(coords)):
        return None
    sorted_indices = np.sort(indices, axis=1)
    if np.any(np.diff(sorted_indices, axis=1) == 0):
        return None
    # BMesh rejects duplicate faces, even when winding differs.
    if len(np.unique(sorted_indices, axis=0)) != len(indices):
        return None
    corners = coords[indices]
    # Translation-stable Newell normal via the triangle fan about corner 0.
    local = corners[:, 1:] - corners[:, :1]
    area = np.cross(local[:, :-1], local[:, 1:]).sum(axis=1)
    length = np.linalg.norm(area, axis=1)
    if np.any(length <= 1e-12) or not np.isfinite(length).all():
        return None
    normals = area / length[:, None]
    if indices.shape[1] > 4 and not _convex_planar_group(corners, normals):
        return None
    normals = normals.astype(np.float32)
    centers = corners.mean(axis=1).astype(np.float32)
    return corners.astype(np.float32), normals, centers


def _convex_planar_group(corners, normals):
    """Reject concave, self-intersecting, nonplanar and collinear n-gons.

    Every nonincident corner must be strictly inside every oriented edge.
    Work one edge at a time instead of allocating a faces*sides*sides array.
    """
    local = corners - corners[:, :1]
    extent = np.max(np.linalg.norm(local, axis=2), axis=1)
    tolerance = extent * 1e-6
    distance = np.einsum('fij,fj->fi', local, normals)
    if np.any(np.abs(distance) > tolerance[:, None]):
        return False
    width = corners.shape[1]
    area_tolerance = extent**2 * 1e-12
    for i in range(width):
        j = (i+1) % width
        edge = corners[:, j] - corners[:, i]
        other = [k for k in range(width) if k not in (i,j)]
        offset = corners[:, other] - corners[:, i:i+1]
        signed = np.einsum('fij,fj->fi', np.cross(edge[:, None], offset), normals)
        if np.any(signed <= area_tolerance[:, None]):
            return False
    return True


def prepare_recipient_faces(vertices, faces):
    """Prepare homogeneous or mixed polygon arities, in original face order.

    Each arity is processed as a dense array. The mixed result contains
    corner views, not an object-dtype array. Unsupported arities or any
    invalid group reject the whole recipient.
    """
    if not len(faces):
        return None
    groups = {}
    for i, face in enumerate(faces):
        width = len(face)
        if not 3 <= width <= MAX_NGON_SIDES:
            return None
        groups.setdefault(width, []).append(i)
    if len(groups) == 1:
        return prepare_dense_faces(vertices, faces)
    coords = np.asarray(vertices, dtype=np.float32).astype(np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        return None
    corners = [None] * len(faces)
    normals = np.empty((len(faces), 3), dtype=np.float32)
    centers = np.empty_like(normals)
    for ids in groups.values():
        indices = np.asarray([faces[i] for i in ids])
        if indices.ndim != 2 or indices.dtype.kind not in 'iu':
            return None
        prepared = _prepare_face_group(coords, indices)
        if prepared is None:
            return None
        group_corners, normals[ids], centers[ids] = prepared
        for i, face_corners in zip(ids, group_corners):
            corners[i] = face_corners
    return corners, normals, centers


def _accumulate_vertex_normals(result, used, indices, corners, normals):
    corners = np.asarray(corners, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    prev = np.roll(corners, 1, axis=1) - corners
    nxt = np.roll(corners, -1, axis=1) - corners
    if np.any(np.linalg.norm(prev, axis=2) <= 1e-12):
        return False
    cross = np.linalg.norm(np.cross(prev, nxt), axis=2)
    dot = np.einsum('ijk,ijk->ij', prev, nxt)
    angles = np.arctan2(cross, dot)
    if np.any(angles <= 1e-12):
        return False
    np.add.at(result, indices.ravel(),
              (normals[:, None, :] * angles[:, :, None]).reshape(-1, 3))
    used[indices] = True
    return True


def prepare_vertex_normals(vertex_count, faces, corners, face_normals):
    """Scatter angle-weighted contributions, then normalize once per vertex.

    Mixed polygon recipients accumulate into the same vertex domain,
    so shared vertices receive contributions from both arities.
    """
    result = np.zeros((vertex_count, 3), dtype=np.float64)
    used = np.zeros(vertex_count, dtype=bool)
    if isinstance(corners, np.ndarray):
        if not _accumulate_vertex_normals(result, used, np.asarray(faces, dtype=np.int64),
                                          corners, face_normals):
            return None
    else:
        groups = {}
        for i, face in enumerate(faces):
            groups.setdefault(len(face), []).append(i)
        for ids in groups.values():
            indices = np.asarray([faces[i] for i in ids], dtype=np.int64)
            if not _accumulate_vertex_normals(result, used, indices,
                                              [corners[i] for i in ids], face_normals[ids]):
                return None
    lengths = np.linalg.norm(result, axis=1)
    if np.any(lengths[used] <= 1e-12) or not np.isfinite(lengths).all():
        return None
    np.divide(result, lengths[:, None], out=result, where=lengths[:, None] > 0)
    return result.astype(np.float32)
