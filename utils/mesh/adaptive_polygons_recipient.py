# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative dense triangle/quad geometry preparation for Adaptive Polygons.

Return None for unsupported topology so the caller can retain BMesh behavior.
Normals are Newell area vectors, including non-planar quads. Use float32
coordinates to match Blender mesh storage and float64 intermediates.
"""
import numpy as np


def prepare_dense_faces(vertices, faces):
    if not len(faces):
        return None
    width = len(faces[0])
    if width not in (3, 4) or any(len(f) != width for f in faces):
        return None
    indices = np.asarray(faces)
    if indices.ndim != 2 or indices.dtype.kind not in 'iu':
        return None
    coords = np.asarray(vertices, dtype=np.float32).astype(np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        return None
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
    normals = (area / length[:, None]).astype(np.float32)
    centers = corners.mean(axis=1).astype(np.float32)
    return corners.astype(np.float32), normals, centers
