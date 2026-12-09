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


def _refit_contact_bvh(bounds, tree, order, base):
    """Update all leaf and parent bounds; never reuse stale geometry."""
    for j in range(len(order)):
        tree[base+j,:] = bounds[order[j],:6]
    for j in range(base-1,0,-1):
        for axis in range(3):
            tree[j,axis] = min(tree[2*j,axis],tree[2*j+1,axis])
            tree[j,axis+3] = max(tree[2*j,axis+3],tree[2*j+1,axis+3])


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
    _refit_contact_bvh(bounds,tree,order,base)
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
    _refit_contact_bvh = numba.extending.register_jitable(_refit_contact_bvh)
    _build_contact_bvh = numba.extending.register_jitable(_build_contact_bvh)
    _query_contact_bvh = numba.extending.register_jitable(_query_contact_bvh)


def _contact_bvh_quality(tree, base):
    """Normalized sum of internal box widths, including flat/line geometry.

    Higher values indicate larger overlapping traversal regions. Uniform
    translation/scale do not change the score in exact arithmetic.
    """
    if base <= 1:
        return 0.
    root = 0.
    for axis in range(3):
        root += tree[1,axis+3]-tree[1,axis]
    if root <= 0. or not np.isfinite(root):
        return 0.
    total = 0.
    for j in range(1,base):
        if tree[j,0] <= tree[j,3]:
            for axis in range(3):
                total += (tree[j,axis+3]-tree[j,axis])/root
    return total


_quality_jit = None
if numba is not None and not numba.config.DISABLE_JIT:
    _quality_jit = numba.njit(cache=True)(_contact_bvh_quality)


def _quality_score(tree, base):
    if _quality_jit is not None:
        return _quality_jit(tree,base)
    if base <= 1:
        return 0.
    root = np.sum(tree[1,3:]-tree[1,:3])
    if root <= 0. or not np.isfinite(root):
        return 0.
    boxes=tree[1:base]
    valid=boxes[:,0]<=boxes[:,3]
    return float(np.sum((boxes[valid,3:]-boxes[valid,:3])/root))


class ContactBVHCache:
    """Owned by one force instance; refit until traversal quality degrades.

    Reordering only affects traversal cost, not correctness. A new solver
    setup creates a new cache, so topology and mutable buffers never cross
    independent simulations.
    """
    def __init__(self, rebuild_interval=64, quality_interval=4, quality_ratio=1.5):
        self.tree = np.empty((0,6), dtype=np.float64)
        self.order = np.empty(0, dtype=np.int64)
        self.base = 0
        self.age = 0
        self.rebuild_interval = rebuild_interval
        self.quality_interval = quality_interval
        self.quality_ratio = quality_ratio
        self.reference_quality = None
        self.rebuild_requested = False
        self.rebuilds = 0

    def arguments(self):
        if self.age >= self.rebuild_interval or self.rebuild_requested:
            self.tree = np.empty((0,6), dtype=np.float64)
            self.order = np.empty(0,dtype=np.int64)
            self.base = 0
            self.age = 0
            self.reference_quality = None
            self.rebuild_requested = False
        return self.tree,self.order,self.base

    def update(self, tree, order, base):
        # A newly allocated tree also occurs when topology/count changes.
        rebuilt = base > 0 and not np.shares_memory(tree,self.tree)
        self.tree,self.order,self.base = tree,order,base
        if rebuilt:
            self.age = 0
            self.reference_quality = None
            self.rebuild_requested = False
            self.rebuilds += 1
        self.age += 1
        if base > 0 and self.quality_interval > 0:
            if self.reference_quality is None:
                self.reference_quality = _quality_score(tree,base)
            elif self.age % self.quality_interval == 0:
                quality = _quality_score(tree,base)
                if quality > self.quality_ratio * self.reference_quality:
                    self.rebuild_requested = True


def _prepare_contact_bvh(bounds, enabled, tree, order, base):
    if (enabled and base > 0 and len(order) == len(bounds)
            and np.isfinite(bounds[:,:6]).all()):
        _refit_contact_bvh(bounds,tree,order,base)
        return tree,order,base
    return _build_contact_bvh(bounds,enabled)


if numba is not None:
    _prepare_contact_bvh = numba.extending.register_jitable(_prepare_contact_bvh)
