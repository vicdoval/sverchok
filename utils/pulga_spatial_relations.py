# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact finite-radius particle pairs without SciPy or dense pair matrices."""
import numpy as np


def _pairs_in_block(points, left, right, radius, same_cell):
    # Bound temporary allocations even in densely populated cells.
    limit = 256
    for a in range(0, len(left), limit):
        first = left[a:a+limit]
        for b in range(a if same_cell else 0, len(right), limit):
            second = right[b:b+limit]
            diff = points[first, None, :] - points[second[None, :], :]
            distance = np.linalg.norm(diff, axis=2)
            mask = distance <= radius
            if same_cell and a == b:
                mask &= np.triu(np.ones(mask.shape, dtype=bool), k=1)
            i, j = np.nonzero(mask)
            if len(i):
                yield np.column_stack((np.minimum(first[i], second[j]),
                                       np.maximum(first[i], second[j])))


def spatial_pairs(points, radius):
    """Return unique i<j pairs in lexicographic order, including cutoff ties.

    The hash uses cells of width twice the radius and tests the 27 neighboring cells.
    Extreme coordinates and non-finite radii use bounded brute-force blocks
    instead of overflowing integer cell coordinates.
    """
    points = np.asarray(points, dtype=np.float64)
    radius = float(radius)
    n = len(points)
    empty = np.empty((0, 2), dtype=np.intp)
    if n < 2:
        return empty
    if not np.isfinite(points).all():
        raise ValueError("Spatial Hash requires finite particle positions")
    # Match cKDTree's effective absolute radius for negative query radii.
    radius = abs(radius)
    if np.isnan(radius):
        return empty
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        scaled = (points - points.min(axis=0)) / radius
    if radius == 0 or not np.isfinite(scaled).all() or scaled.max() >= 2**50:
        ids = np.arange(n, dtype=np.intp)
        chunks = list(_pairs_in_block(points, ids, ids, radius, True))
    else:
        # A slightly wider cell makes boundary roundoff conservative.
        cells = np.floor(scaled * 0.5).astype(np.int64)
        order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
        sorted_cells = cells[order]
        starts = np.r_[0, np.flatnonzero(np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1))+1, n]
        groups = {tuple(sorted_cells[a]): order[a:b] for a,b in zip(starts[:-1],starts[1:])}
        offsets = [(x,y,z) for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1)
                   if (x,y,z) > (0,0,0)]
        chunks = []
        for key, ids in groups.items():
            chunks.extend(_pairs_in_block(points, ids, ids, radius, True))
            for dx,dy,dz in offsets:
                other = groups.get((key[0]+dx,key[1]+dy,key[2]+dz))
                if other is not None:
                    chunks.extend(_pairs_in_block(points, ids, other, radius, False))
    if not chunks:
        return empty
    pairs = np.concatenate(chunks)
    return pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
