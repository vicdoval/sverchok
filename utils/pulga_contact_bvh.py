# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative AABB hierarchy for moving Pulga collision primitives.

Morton ordering is used only for tree quality, never for rejection. The
original primitive IDs are returned in ascending order to preserve reactions.
The hierarchy and query scratch space have linear memory cost.
"""
import numpy as np

try:
    from sverchok.dependencies import numba
except ImportError:
    numba = None


def _build_contact_bvh(bounds, enabled):
    n = len(bounds)
    if not enabled or n < 32 or not np.isfinite(bounds[:, :6]).all():
        return np.empty((0,6), dtype=np.float64), np.empty(0,dtype=np.int64), 0
    centers = bounds[:, :3]*0.5 + bounds[:, 3:6]*0.5
    lo = np.empty(3, dtype=np.float64)
    span = np.empty(3, dtype=np.float64)
    for axis in range(3):
        lo[axis] = np.min(centers[:,axis])
        span[axis] = np.max(centers[:,axis])-lo[axis]
        if not np.isfinite(span[axis]):
            return np.empty((0,6), dtype=np.float64), np.empty(0,dtype=np.int64), 0
    codes = np.zeros(n, dtype=np.int64)
    for j in range(n):
        for axis in range(3):
            q = 0
            if span[axis] > 0.0:
                q = min(1023,max(0,int((centers[j,axis]-lo[axis])/span[axis]*1023)))
            for bit in range(10):
                codes[j] |= ((q >> bit) & 1) << (3*bit+axis)
    order = np.argsort(codes)
    base = 1
    while base < n:
        base *= 2
    tree = np.empty((base*2,6),dtype=np.float64)
    tree[:,:3] = np.inf
    tree[:,3:] = -np.inf
    for j in range(n):
        tree[base+j,:] = bounds[order[j],:6]
    for j in range(base-1,0,-1):
        for axis in range(3):
            tree[j,axis] = min(tree[2*j,axis],tree[2*j+1,axis])
            tree[j,axis+3] = max(tree[2*j,axis+3],tree[2*j+1,axis+3])
    return tree,order,base


def _query_contact_bvh(tree, order, base, px, py, pz, radius, stack, candidates):
    count = 0
    top = 1
    stack[0] = 1
    while top:
        top -= 1
        j = stack[top]
        if (px<tree[j,0]-radius or px>tree[j,3]+radius or
            py<tree[j,1]-radius or py>tree[j,4]+radius or
            pz<tree[j,2]-radius or pz>tree[j,5]+radius):
            continue
        if j >= base:
            leaf = j-base
            if leaf < len(order):
                candidates[count] = order[leaf]
                count += 1
        else:
            stack[top] = 2*j
            stack[top+1] = 2*j+1
            top += 2
    candidates[:count].sort()
    return count


if numba is not None:
    _build_contact_bvh = numba.extending.register_jitable(_build_contact_bvh)
    _query_contact_bvh = numba.extending.register_jitable(_query_contact_bvh)
