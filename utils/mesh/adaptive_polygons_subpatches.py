# SPDX-License-Identifier: GPL-3.0-or-later
"""Build cyclic subpatch corners in original recipient face order."""
import numpy as np


def subpatch_corners(corners, center, mode, width=0.5):
    """Return (sides, patch_sides, 3) geometry, preserving winding.

    Accept face coordinates or normals. The caller chooses the center,
    including the distinct shell-factor normal conventions of the node.
    """
    corners = np.asarray(corners, dtype=np.float64)
    center = np.broadcast_to(np.asarray(center, dtype=np.float64), corners.shape)
    following = np.roll(corners, -1, axis=0)
    if mode == 'FAN':
        return np.stack((corners, following, center), axis=1)
    if mode == 'SUB_QUADS':
        mid = (corners + following) * 0.5
        return np.stack((corners, mid, center, np.roll(mid, 1, axis=0)), axis=1)
    if mode == 'FRAME':
        inner = corners + (center - corners) * width
        return np.stack((corners, following, np.roll(inner, -1, axis=0), inner), axis=1)
    raise ValueError("Unsupported subpatch mode: " + str(mode))
