# SPDX-License-Identifier: GPL-3.0-or-later
"""NumPy kernels for mapping planar donor coordinates onto recipient patches.

Keep donor weights separate from recipient geometry, following the packed
per-face approach used by Inset Special. No Blender or optional dependencies.
"""
import numpy as np


def triangle_weights(vertices, source, axes=(0, 1), width=1.0):
    """Return affine weights of each donor point in the source triangle.

    Only the two planar coordinates participate; extrapolation is allowed.
    Scaling the source by 1/width preserves the existing width convention.
    """
    source = np.asarray(source, dtype=np.float64)[:, axes]
    points = np.asarray(vertices, dtype=np.float64)[:, axes]
    a, b, c = source
    ab, ac = b - a, c - a
    det = ab[0] * ac[1] - ab[1] * ac[0]
    if det == 0.0:
        raise ValueError("Adaptive Polygons: degenerate donor bounding triangle")
    rel = points * width - a
    wb = (rel[:, 0] * ac[1] - rel[:, 1] * ac[0]) / det
    wc = (ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / det
    return np.column_stack((1.0 - wb - wc, wb, wc))


def quad_weights(vertices, axes=(0, 1), width=1.0):
    """Return bilinear weights for donor coordinates in [-.5, .5]."""
    points = np.asarray(vertices, dtype=np.float64)
    u = points[:, axes[0]] * width + 0.5
    v = points[:, axes[1]] * width + 0.5
    return np.column_stack(((1-u)*(1-v), u*(1-v), u*v, (1-u)*v))


def map_patch(weights, corners, heights, normals=None, face_normal=None,
              unit_normals=False):
    """Map one donor onto a patch and displace it along recipient normals.

    The destination corners and normals may coincide: unlike a tetrahedral
    transform, direct affine interpolation needs no destination inverse.
    Heights already include the requested Z scale and offset.
    """
    positions = weights @ np.asarray(corners, dtype=np.float64)
    if normals is not None:
        direction = weights @ np.asarray(normals, dtype=np.float64)
        if unit_normals:
            lengths = np.linalg.norm(direction, axis=1, keepdims=True)
            np.divide(direction, lengths, out=direction, where=lengths != 0)
    else:
        direction = np.asarray(face_normal, dtype=np.float64)
    return positions + direction * np.asarray(heights)[:, None]
