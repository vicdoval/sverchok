# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone space colonization (NumPy, optional SciPy and Numba).

Adapted from elfnor/spacetree-sverchok, snl_tree_generator.py (CC0 1.0).
https://github.com/elfnor/spacetree-sverchok

No Blender or Sverchok imports; sibling JIT module is loaded only on demand.
"""
import warnings
import numpy as np

# Neither optional package is imported until a suitable backend is requested.
def _scipy_tree():
    try:
        from scipy.spatial import cKDTree
        return cKDTree
    except Exception:
        return None


def _numba_kernels():
    try:
        from numba import config
        if config.DISABLE_JIT:
            return None
        if __package__:
            from . import space_colonization_numba as kernels
        else:
            import space_colonization_numba as kernels
        return kernels
    except Exception:
        return None


def numba_available():
    return _numba_kernels() is not None

_KILLED = -1
_UNASSIGNED = -2
_EPS = 1e-12
_PAIR_LIMIT = 65536


def _points_array(points, name):
    a = np.asarray(points, dtype=np.float64)
    if a.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite list of XYZ points")
    return a


def _nonnegative(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _nearest_dense(points, queries):
    """Bounded-memory argmin, preserving the first index on equal distances."""
    n = len(queries)
    best = np.full(n, np.inf)
    ids = np.zeros(n, dtype=np.intp)
    # Chunk both axes to bound temporary memory even for very large trees.
    for j in range(0, n, 256):
        q = queries[j:j+256]
        qbest = best[j:j+len(q)]
        qids = ids[j:j+len(q)]
        step = max(1, _PAIR_LIMIT // len(q))
        row = np.arange(len(q))
        for i in range(0, len(points), step):
            block = points[i:i+step]
            diff = q[:, 0, None] - block[None, :, 0]
            d2 = diff * diff
            for axis in (1, 2):
                diff = q[:, axis, None] - block[None, :, axis]
                d2 += diff * diff
            loc = d2.argmin(axis=1)
            dist2 = d2[row, loc]
            update = dist2 < qbest
            qbest[update] = dist2[update]
            qids[update] = i + loc[update]
    return best, ids


def _nearest(points, queries, tree_type=None, kernels=None):
    if not len(queries):
        return np.empty(0), np.empty(0, dtype=np.intp)
    if not len(points):
        raise ValueError("Nearest search requires at least one branch")
    if tree_type is None or len(points) == 1 or len(points)*len(queries) <= _PAIR_LIMIT:
        if kernels is not None:
            return kernels.nearest_dense(points, queries)
        return _nearest_dense(points, queries)
    # The second neighbour detects equal-distance cases. Resolve those
    # directly using the original first-index tie convention.
    d, idx = tree_type(points).query(queries, k=2)
    ids = idx[:, 0].astype(np.intp, copy=True)
    delta = queries - points[ids]
    d2 = (delta * delta).sum(axis=1)
    tied = np.isclose(d[:, 0], d[:, 1], rtol=1e-12, atol=1e-14)
    if tied.any():
        d2[tied], ids[tied] = _nearest_dense(points, queries[tied])
    return d2, ids


def _normalize(vectors):
    norm = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(norm) & (norm > _EPS)
    out = np.zeros_like(vectors, dtype=np.float64)
    out[valid] = vectors[valid] / norm[valid, None]
    return out, valid


class SpaceColonization:
    def __init__(self, attractors, roots=None, *, branch_length=0.05,
                 max_iterations=100, kill_distance=0.05, influence_radius=2.0,
                 tropism=None, max_vertices=100000, max_children=2, backend="AUTO"):
        """Set up a forest with shared attractions, then call iterate()."""
        backend = backend.upper()
        if backend not in ("AUTO", "NUMPY", "SCIPY", "NUMBA", "NUMBA_SCIPY"):
            raise ValueError("Unknown backend: " + backend)
        self.tree_type = None if backend in ("NUMPY", "NUMBA") else _scipy_tree()
        if backend in ("SCIPY", "NUMBA_SCIPY") and self.tree_type is None:
            warnings.warn("SciPy unavailable; using unindexed search", RuntimeWarning)
        self.kernels = _numba_kernels() if backend.startswith("NUMBA") else None
        if backend.startswith("NUMBA") and self.kernels is None:
            warnings.warn("Numba unavailable; using SciPy or NumPy", RuntimeWarning)
        # Warm the signatures before any mutation: a JIT/cache/import failure
        # can fall back without leaving partly changed attraction assignments.
        if self.kernels is not None:
            try:
                self.kernels.warmup()
            except Exception as exc:
                warnings.warn(f"Numba initialization failed; using SciPy or NumPy: {exc}",
                              RuntimeWarning)
                self.kernels = None
        if backend == "NUMBA" and self.kernels is None:
            self.tree_type = _scipy_tree()
        self.backend = ("NUMBA_SCIPY" if self.tree_type else "NUMBA") if self.kernels else (
            "SCIPY" if self.tree_type else "NUMPY")
        self.max_children = int(_nonnegative(max_children, "Max Children"))
        if self.max_children < 1:
            raise ValueError("Max Children must be at least one")
        self.branchlength = _nonnegative(branch_length, "Branch Length")
        if self.branchlength == 0:
            raise ValueError("Branch Length must be positive")
        self.killdistance = _nonnegative(kill_distance, "Kill Distance")
        self.kill2 = self.killdistance ** 2
        influence = float(influence_radius)
        if not np.isfinite(influence):
            raise ValueError("Influence Radius must be finite")
        self.influence = influence if influence > 0 else np.inf
        self.influence2 = self.influence ** 2
        self.maxiterations = int(_nonnegative(max_iterations, "Max Iterations"))
        self.max_vertices = int(_nonnegative(max_vertices, "Max Vertices"))
        self.tropism = np.zeros(3) if tropism is None else np.asarray(tropism, dtype=float)
        # SNL vector sockets at n=1 normally pass a one-vector list.
        if self.tropism.shape == (1, 3):
            self.tropism = self.tropism[0]
        if self.tropism.shape != (3,) or not np.isfinite(self.tropism).all():
            raise ValueError("Tropism must be a finite XYZ vector")
        roots = _points_array([] if roots is None else roots, "Root Points")
        if not len(roots):
            roots = np.zeros((1, 3))
        if self.max_vertices and self.max_vertices < len(roots):
            raise ValueError("Max Vertices cannot be smaller than the root count")
        self._size = len(roots)
        self._points = np.empty((max(64, self._size), 3))
        self._points[:self._size] = roots
        self._eligible = np.ones(len(self._points), dtype=bool)
        self.parents = [-1] * self._size
        self.children = [0] * self._size
        self.generations = [0] * self._size
        self.epn = np.ascontiguousarray(_points_array(
            attractors, "Attractors")).copy()
        self.epbn = np.full(len(self.epn), _UNASSIGNED, dtype=np.intp)
        # Cache squared, rounded distances once on update to reproduce the
        # original sqrt-then-square comparisons without recomputing each time.
        self.epd2 = np.full(len(self.epn), np.inf)
        self.epvn = np.zeros_like(self.epn)
        self._active = np.arange(len(self.epn), dtype=np.intp)
        # Attraction spatial index, rebuilt only when many attractors are consumed.
        self._tree_ids = self._active
        self._attractor_tree = (self.tree_type(self.epn) if self.tree_type is not None
                                and len(self.epn) >= 128 and np.isfinite(self.influence)
                                else None)
        self.stop_reason = "not_started"
        self._assign(self._active, np.arange(self._size, dtype=np.intp), kill=True)

    @property
    def _positions(self):
        return self._points[:self._size]

    def _assign(self, attraction_ids, branch_ids, kill=False):
        if not len(attraction_ids):
            return
        d2, local = _nearest(self._points[branch_ids], self.epn[attraction_ids],
                             self.tree_type, self.kernels)
        parents = branch_ids[local]
        assigned = d2 < self.influence2
        self.epbn[attraction_ids] = _UNASSIGNED
        self.epd2[attraction_ids] = np.inf
        self.epvn[attraction_ids] = 0.0
        if kill:
            killed = d2 <= self.kill2
            self.epbn[attraction_ids[killed]] = _KILLED
            assigned &= ~killed
        ids = attraction_ids[assigned]
        vec = self.epn[ids] - self._points[parents[assigned]]
        directions, valid = _normalize(vec)
        self.epbn[ids[valid]] = parents[assigned][valid]
        self.epd2[ids[valid]] = np.sqrt(d2[assigned][valid])**2
        self.epvn[ids[valid]] = directions[valid]
        # Coincident points must never produce NaNs (even with Kill Distance 0).
        self.epbn[ids[~valid]] = _KILLED

    def _append_point(self, point, parent, generation):
        if self._size == len(self._points):
            buffer = np.empty((2 * len(self._points), 3))
            buffer[:self._size] = self._positions
            self._points = buffer
            eligible = np.ones(len(buffer), dtype=bool)
            eligible[:self._size] = self._eligible
            self._eligible = eligible
        idx = self._size
        self._points[idx] = point
        self._size += 1
        self.parents.append(int(parent))
        self.children.append(0)
        self.generations.append(generation + 1)
        self.children[parent] += 1
        if self.children[parent] == self.max_children:
            self._eligible[parent] = False
        return idx

    def _add_branch_point(self, bpn, pi, generation, candidates=None):
        bi = self._append_point(bpn, pi, generation)
        # Only candidates within max(kill, influence) can change assignment.
        if candidates is None:
            candidates = self._active
        else:
            candidates = self._tree_ids[np.asarray(candidates, dtype=np.intp)]

        if self.kernels is not None:
            self.kernels.update_attractors(self.epn, candidates, bpn, bi,
                                          self.kill2, self.influence2,
                                          self.epbn, self.epd2, self.epvn)
        else:
            candidates = candidates[self.epbn[candidates] != _KILLED]
            if len(candidates):
                delta = self.epn[candidates] - bpn
                d2 = (delta * delta).sum(axis=1)
                killed = d2 <= self.kill2
                self.epbn[candidates[killed]] = _KILLED
                update = (~killed) & (d2 < self.epd2[candidates]) & (d2 < self.influence2)
                ids = candidates[update]
                if len(ids):
                    d = np.sqrt(d2[update])
                    valid = d > _EPS
                    good = ids[valid]
                    self.epbn[good] = bi
                    self.epd2[good] = d[valid]**2
                    self.epvn[good] = delta[update][valid] / d[valid, None]
                    self.epbn[ids[~valid]] = _KILLED

        # Preserve incremental retirement order and the configured child cap.
        if self.children[pi] == self.max_children:
            affected = np.flatnonzero(self.epbn == pi)
            if len(affected):
                eligible = np.flatnonzero(self._eligible[:self._size])
                self._assign(affected, eligible)

    def _grow_branches(self, generation):
        self._active = self._active[self.epbn[self._active] != _KILLED]
        if self._attractor_tree is not None and len(self._active) < len(self._tree_ids) // 2:
            self._tree_ids = self._active
            self._attractor_tree = self.tree_type(self.epn[self._tree_ids]) if len(self._tree_ids) else None
        assigned = self._active[self.epbn[self._active] >= 0]
        if not len(assigned):
            return 0
        parents = self.epbn[assigned]
        # Compress parent IDs so bincount doesn't allocate one entry per vertex.
        bis, inverse = np.unique(parents, return_inverse=True)
        directions = self.epvn[assigned]
        sums = np.column_stack([np.bincount(inverse, weights=directions[:, j])
                                for j in range(3)])
        n_hat, valid = _normalize(sums)
        n_tilde, valid_tropism = _normalize(n_hat + self.tropism)
        valid &= valid_tropism
        bis = bis[valid]
        newbps = self._points[bis] + n_tilde[valid] * self.branchlength
        # Reject numerical stagnation at extreme coordinate scales.
        valid = np.isfinite(newbps).all(axis=1) & np.any(newbps != self._points[bis], axis=1)
        bis, newbps = bis[valid], newbps[valid]
        if self.max_vertices:
            remaining = self.max_vertices - self._size
            bis, newbps = bis[:remaining], newbps[:remaining]
        # Query consecutive candidates in bounded batches. Assignment and
        # retirement still run in parent-index order (same as incremental SNL).
        if self._attractor_tree is None:
            for newbp, newbpp in zip(newbps, bis):
                self._add_branch_point(newbp, newbpp, generation)
        else:
            radius = np.nextafter(max(self.influence, self.killdistance), np.inf)
            batch = max(1, min(64, 262144 // len(self._tree_ids)))
            for start in range(0, len(bis), batch):
                pos = newbps[start:start+batch]
                candidates = self._attractor_tree.query_ball_point(pos, radius,
                                                                  return_sorted=False)
                for newbp, parent, ids in zip(pos, bis[start:start+batch], candidates):
                    self._add_branch_point(newbp, parent, generation, ids)
        return len(bis)

    def iterate(self):
        """Grow to a deterministic stop condition."""
        if self.stop_reason != "not_started":
            return
        for i in range(self.maxiterations):
            if np.all(self.epbn == _KILLED):
                self.stop_reason = "all_attractors_reached"
                return
            if self.max_vertices and self._size >= self.max_vertices:
                self.stop_reason = "max_vertices"
                return
            if not self._grow_branches(i):
                self.stop_reason = "no_growth"
                return
        if np.all(self.epbn == _KILLED):
            self.stop_reason = "all_attractors_reached"
        elif self.max_vertices and self._size >= self.max_vertices:
            self.stop_reason = "max_vertices"
        else:
            self.stop_reason = "max_iterations"

    def radii_counts(self):
        counts = [int(c == 0) for c in self.children]
        for i in range(self._size - 1, -1, -1):
            p = self.parents[i]
            if p >= 0:
                counts[p] += counts[i]
        return counts

    def vertices(self):
        return self._positions.copy()

    def edges(self):
        parents = np.asarray(self.parents, dtype=np.intp)
        ids = np.flatnonzero(parents >= 0)
        return np.column_stack((parents[ids], ids))

    def tips_mask(self):
        return np.asarray(self.children) == 0

    def radii(self, tip_radius=0.01, exponent=2.0):
        radius = _nonnegative(tip_radius, "Tip Radius")
        exponent = _nonnegative(exponent, "Radius Exponent")
        if exponent == 0:
            raise ValueError("Radius Exponent must be positive")
        return radius * np.asarray(self.radii_counts(), dtype=float)**(1.0 / exponent)

    def tip_matrices(self):
        ends = self.tips_mask()
        mats = np.empty((0, 4, 4), dtype=float)
        # X follows the terminal segment. Preserve old Y orientation except
        # for near-vertical branches. Z now forms a right-handed frame.
        tip_ids = np.flatnonzero(np.asarray(ends) & (np.asarray(self.parents) >= 0))
        if len(tip_ids):
            parent_ids = np.asarray(self.parents)[tip_ids]
            x, valid = _normalize(self._points[tip_ids] - self._points[parent_ids])
            tip_ids, x = tip_ids[valid], x[valid]
            refs = np.zeros_like(x)
            refs[:, 2] = 1
            near_vertical = np.abs(x[:, 2]) > 0.999999
            refs[near_vertical] = (1, 0, 0)
            y, _ = _normalize(np.cross(x, refs))
            z = np.cross(x, y)
            matrices = np.broadcast_to(np.eye(4), (len(tip_ids), 4, 4)).copy()
            matrices[:, :3, 0] = x
            matrices[:, :3, 1] = y
            matrices[:, :3, 2] = z
            matrices[:, :3, 3] = self._points[tip_ids]
            mats = matrices
        return mats

    def remaining_attractors(self):
        return self.epn[self.epbn != _KILLED].copy()


