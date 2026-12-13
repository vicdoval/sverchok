# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact finite-radius particle pairs without SciPy or dense pair matrices."""
import numpy as np
import warnings

try:
    from sverchok.dependencies import numba
except ImportError:
    numba = None

HAS_NUMBA = numba is not None and not numba.config.DISABLE_JIT
_CELL_KEY = numba.types.UniTuple(numba.types.int64, 3) if HAS_NUMBA else None


def _cell_pairs_loop(points, keys, order, starts, radius, max_pairs=-1):
    # The dictionary is local to this evaluation. Each unordered cell pair
    # is visited once, with a first pass counting and a second filling.
    lookup = numba.typed.Dict.empty(key_type=_CELL_KEY, value_type=numba.types.int64)
    for g in range(len(keys)):
        lookup[(keys[g,0], keys[g,1], keys[g,2])] = g
    # Resolve each cell neighborhood once instead of hashing the same
    # coordinates again in the fill pass. At most 14 entries per cell.
    neighbors = np.empty((len(keys),14), dtype=np.int64)
    counts = np.zeros(len(keys), dtype=np.int64)
    for g in range(len(keys)):
        x,y,z = keys[g,0],keys[g,1],keys[g,2]
        for dx in range(0,2):
            for dy in range(-1,2):
                for dz in range(-1,2):
                    if dx == 0 and (dy < 0 or (dy == 0 and dz < 0)):
                        continue
                    key = (x+dx,y+dy,z+dz)
                    if key in lookup:
                        neighbors[g,counts[g]] = lookup[key]
                        counts[g] += 1
    pairs = np.empty((0,2), dtype=np.int64)
    for phase in range(2):
        cursor = 0
        for g in range(len(keys)):
            for neighbor in range(counts[g]):
                other = neighbors[g,neighbor]
                for a in range(starts[g],starts[g+1]):
                    i = order[a]
                    begin = a+1 if other == g else starts[other]
                    for b in range(begin,starts[other+1]):
                        j = order[b]
                        vx = points[i,0]-points[j,0]
                        vy = points[i,1]-points[j,1]
                        vz = points[i,2]-points[j,2]
                        if np.sqrt(vx*vx+vy*vy+vz*vz) <= radius:
                            if phase == 1:
                                pairs[cursor,0] = min(i,j)
                                pairs[cursor,1] = max(i,j)
                            cursor += 1
                            if phase == 0 and max_pairs >= 0 and cursor > max_pairs:
                                return None
        if phase == 0:
            pairs = np.empty((cursor,2), dtype=np.int64)
    return pairs


_cell_pairs_numba = numba.njit(cache=True)(_cell_pairs_loop) if HAS_NUMBA else None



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


def _collect_pair_chunks(chunks, budget):
    result=[]
    count=0
    for chunk in chunks:
        count+=len(chunk)
        if budget>=0 and count>budget:
            return None
        result.append(chunk)
    return result


def spatial_pairs(points, radius, use_numba=False, max_pairs=None):
    """Return unique i<j pairs in lexicographic order, including cutoff ties.

    The hash uses cells of width twice the radius and tests the 27 neighboring cells.
    Extreme coordinates and non-finite radii use bounded brute-force blocks
    instead of overflowing integer cell coordinates. If max_pairs is supplied,
    return None (not a truncated list) when the exact result exceeds that budget.
    """
    points = np.asarray(points, dtype=np.float64)
    radius = float(radius)
    budget = -1 if max_pairs is None else int(max_pairs)
    if max_pairs is not None and budget < 0:
        raise ValueError('max_pairs must be non-negative')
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
    if radius < np.sqrt(np.finfo(np.float64).tiny) or not np.isfinite(radius) or not np.isfinite(scaled).all() or scaled.max() >= 2**50:
        ids = np.arange(n, dtype=np.intp)
        chunks = _collect_pair_chunks(_pairs_in_block(points, ids, ids, radius, True),budget)
    else:
        # A slightly wider cell makes boundary roundoff conservative.
        cells = np.floor(scaled * 0.5).astype(np.int64)
        order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
        sorted_cells = cells[order]
        starts = np.r_[0, np.flatnonzero(np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1))+1, n]
        if use_numba and HAS_NUMBA:
            keys = np.ascontiguousarray(sorted_cells[starts[:-1]])
            try:
                pairs = _cell_pairs_numba(points, keys, order, starts, radius, budget)
            except numba.core.errors.NumbaError as error:
                warnings.warn(f"Pulga spatial hash JIT failed; using NumPy: {error}",
                              RuntimeWarning, stacklevel=2)
            else:
                if pairs is None:
                    return None
                return pairs[np.lexsort((pairs[:,1],pairs[:,0]))].astype(np.intp,copy=False)
        groups = {tuple(sorted_cells[a]): order[a:b] for a,b in zip(starts[:-1],starts[1:])}
        offsets = [(x,y,z) for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1)
                   if (x,y,z) > (0,0,0)]
        def group_chunks():
            for key, ids in groups.items():
                yield from _pairs_in_block(points, ids, ids, radius, True)
                for dx,dy,dz in offsets:
                    other = groups.get((key[0]+dx,key[1]+dy,key[2]+dz))
                    if other is not None:
                        yield from _pairs_in_block(points, ids, other, radius, False)
        chunks = _collect_pair_chunks(group_chunks(),budget)
    if chunks is None:
        return None
    if not chunks:
        return empty
    pairs = np.concatenate(chunks)
    return pairs[np.lexsort((pairs[:,1],pairs[:,0]))]


def _filter_verlet_loop(points, pairs, radius):
    """Filter ordered candidate pairs with one byte of scratch per pair."""
    keep=np.empty(len(pairs),dtype=np.bool_)
    count=0
    for i in range(len(pairs)):
        a,b=pairs[i,0],pairs[i,1]
        x=points[a,0]-points[b,0]
        y=points[a,1]-points[b,1]
        z=points[a,2]-points[b,2]
        active=np.sqrt(x*x+y*y+z*z)<=radius
        keep[i]=active
        count+=int(active)
    result=np.empty((count,2),dtype=np.intp)
    cursor=0
    for i in range(len(pairs)):
        if keep[i]:
            result[cursor,0]=pairs[i,0]
            result[cursor,1]=pairs[i,1]
            cursor+=1
    return result


_filter_verlet_numba=numba.njit(cache=True,boundscheck=True)(_filter_verlet_loop) if HAS_NUMBA else None


class VerletPairCache:
    """Bounded, solver-owned neighbor cache for slowly moving particles.

    A list built at radius R can answer radius r when every particle has
    moved less than (R-r)/2. Always filter using the current snapshot.
    Large/dense lists are not retained, and unusually scaled queries fall
    back to the exact spatial query.
    """
    def __init__(self, skin_fraction=0.25, max_entries=4):
        self.skin_fraction = skin_fraction
        self.max_entries = max_entries
        self.entries = []
        self.rebuilds = 0
        self.hits = 0
        self.budget_rejections = 0
        self._dense_cooldown = 0
        self._dense_radius = None
        self._dense_count = None
        self._filter_jit_failed = False

    def query(self, points, radius):
        radius = abs(float(radius))
        if (len(points) < 2 or not np.isfinite(radius) or radius <= 1e-150
                or radius >= 1e150 or not np.isfinite(points).all()
                or np.max(np.abs(points)) > 1e150):
            return spatial_pairs(points,radius,use_numba=True)
        for index in range(len(self.entries)-1,-1,-1):
            reference, coverage, pairs = self.entries[index]
            # Avoid using a very large list for a much smaller cutoff.
            if reference.shape != points.shape or not radius < coverage <= 2*radius:
                continue
            displacement = np.linalg.norm(points-reference,axis=1)
            if np.max(displacement) <= 0.49*(coverage-radius):
                self.hits += 1
                self.entries.append(self.entries.pop(index))
                return self._filter_cached(points,pairs,radius)
        # Skip speculative expansions for a few calls after a dense query.
        # This is only an optimization: the exact requested radius is always
        # evaluated, and a smaller radius/new particle count is retried.
        if (self._dense_cooldown>0 and self._dense_count==len(points)
                and self._dense_radius<=radius):
            self._dense_cooldown-=1
            return spatial_pairs(points,radius,use_numba=True)
        coverage = radius*(1+self.skin_fraction)
        budget=min(32*len(points),1_000_000)
        pairs = spatial_pairs(points,coverage,use_numba=True,max_pairs=budget)
        self.rebuilds += 1
        if pairs is None:
            self.budget_rejections+=1
            self._dense_cooldown=8
            self._dense_radius=radius
            self._dense_count=len(points)
            return spatial_pairs(points,radius,use_numba=True)
        self._dense_cooldown=0
        self.entries.append((points.copy(),coverage,pairs))
        if len(self.entries) > self.max_entries:
            self.entries.pop(0)
        return self._filter(points,pairs,radius)

    def _filter_cached(self,points,pairs,radius):
        if (_filter_verlet_numba is not None and not self._filter_jit_failed
                and len(pairs)>=256 and points.dtype==np.float64
                and points.ndim==2 and points.shape[1]==3
                and pairs.dtype==np.intp):
            try:
                return _filter_verlet_numba(points,pairs,radius)
            except numba.core.errors.NumbaError as error:
                self._filter_jit_failed=True
                warnings.warn(f"Pulga Verlet filter JIT failed; using NumPy: {error}",
                              RuntimeWarning,stacklevel=2)
        return self._filter(points,pairs,radius)

    @staticmethod
    def _filter(points,pairs,radius):
        if not len(pairs):
            return pairs.copy()
        delta = points[pairs[:,0]]-points[pairs[:,1]]
        return pairs[np.linalg.norm(delta,axis=1)<=radius]


class SpatialPairQuery:
    """Iteration-local query adapter with a stable position snapshot.

    Repeated identical radii share candidates, but each force can still
    evaluate distances, masses and velocities according to its own rules.
    """
    def __init__(self, points, verlet_cache=None):
        self.verlet_cache = verlet_cache
        self.points = np.array(points, dtype=np.float64, copy=True, order='C')
        self._cache = {}

    def query_pairs(self, r, output_type='ndarray'):
        if output_type != 'ndarray':
            raise ValueError('SpatialPairQuery only supports ndarray output')
        radius = float(r)
        if radius not in self._cache:
            pairs = (self.verlet_cache.query(self.points,radius) if self.verlet_cache is not None
                     else spatial_pairs(self.points, radius, use_numba=True))
            pairs.setflags(write=False)
            self._cache[radius] = pairs
        return self._cache[radius]
