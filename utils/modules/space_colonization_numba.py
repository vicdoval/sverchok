# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional standalone fused kernels for the space colonization algorithm."""
import numpy as np
from numba import njit


@njit(cache=True)
def nearest_dense(points, queries):
    # No dense distance matrix: constant working storage per query.
    best = np.full(len(queries), np.inf)
    ids = np.zeros(len(queries), dtype=np.intp)
    for i in range(len(queries)):
        x, y, z = queries[i]
        for j in range(len(points)):
            dx = x - points[j, 0]
            dy = y - points[j, 1]
            dz = z - points[j, 2]
            d2 = dx*dx + dy*dy + dz*dz
            if d2 < best[i]:
                best[i] = d2
                ids[i] = j
    return best, ids


@njit(cache=True)
def update_attractors(points, candidates, bpn, bi, kill2, influence2,
                      assignment, best, directions):
    # Keep IEEE comparisons and original rounded squared distances. No fastmath.
    x, y, z = bpn
    for i in candidates:
        if assignment[i] == -1:
            continue
        dx = points[i, 0] - x
        dy = points[i, 1] - y
        dz = points[i, 2] - z
        d2 = dx*dx + dy*dy + dz*dz
        if d2 <= kill2:
            assignment[i] = -1
        elif d2 < best[i] and d2 < influence2:
            d = np.sqrt(d2)
            if d <= 1e-12:
                assignment[i] = -1
            else:
                assignment[i] = bi
                best[i] = d*d
                directions[i, 0] = dx/d
                directions[i, 1] = dy/d
                directions[i, 2] = dz/d


_ready = False


def warmup():
    global _ready
    if _ready:
        return
    points = np.zeros((1, 3), dtype=np.float64)
    indices = np.zeros(1, dtype=np.intp)
    nearest_dense(points, points)
    update_attractors(points, indices, points[0], 0, 0., 1.,
                      indices.copy(), np.full(1, np.inf), points.copy())
    _ready = True
