# SPDX-License-Identifier: GPL-3.0-or-later
"""Experimental Numba clipping backend, deliberately not imported by the node.

The Python wrapper preserves the existing batch clipping contract. Unsupported
rings and small cuts use the original NumPy/Python implementation. Compilation
is lazy, without fastmath; coordinates remain the responsibility of the core.
"""
import numpy as np
from numba import njit
import mesh_bisect_numpy as core

NUMPY_BATCH_CLIP = core._batch_clip_faces
MIN_CROSSING_FACES = 64


@njit(cache=False)
def clip_strict_rings(rings, sides, vertex_count, clear_inner, clear_outer):
    count, width = rings.shape
    # At most two output rings and width cut edges per input ring.
    pos = np.zeros((count, 2 * width), dtype=np.int64)
    neg = np.zeros_like(pos)
    lengths = np.zeros((count, 2), dtype=np.int64)
    pairs = np.empty((count * width, 2), dtype=np.int64)
    edge_ids = {}
    cut_count = 0
    for i in range(count):
        # Reject the entire batch, just like the existing fast path.
        for j in range(width):
            a = rings[i, j]
            if sides[a] == 0:
                return False, pos, neg, lengths, pairs[:0]
            for k in range(j):
                if a == rings[i, k]:
                    return False, pos, neg, lengths, pairs[:0]
        np_ = 0
        nn_ = 0
        for j in range(width):
            a = rings[i, j]
            b = rings[i, (j + 1) % width]
            positive = sides[a] > 0
            next_positive = sides[b] > 0
            if positive and not clear_outer:
                pos[i, np_] = a
                np_ += 1
            if not positive and not clear_inner:
                neg[i, nn_] = a
                nn_ += 1
            if positive != next_positive:
                lo = min(a, b)
                hi = max(a, b)
                key = lo * vertex_count + hi
                cut = edge_ids.get(key, -1)
                if cut < 0:
                    cut = vertex_count + cut_count
                    edge_ids[key] = cut
                    pairs[cut_count, 0] = a
                    pairs[cut_count, 1] = b
                    cut_count += 1
                if not clear_outer:
                    pos[i, np_] = cut
                    np_ += 1
                if not clear_inner:
                    neg[i, nn_] = cut
                    nn_ += 1
        lengths[i, 0] = np_
        lengths[i, 1] = nn_
    return True, pos, neg, lengths, pairs[:cut_count]


def numba_batch_clip(polys, dense, sides, positive, negative, concave,
                     vertex_count, clear_inner, clear_outer):
    """Same ordered face and intersection output as the NumPy batch path."""
    args = (polys, dense, sides, positive, negative, concave,
            vertex_count, clear_inner, clear_outer)
    if positive is None or (clear_inner and clear_outer):
        return NUMPY_BATCH_CLIP(*args)
    crossing = positive & negative
    indices = np.flatnonzero(crossing)
    if len(indices) < MIN_CROSSING_FACES or vertex_count > 3037000499:
        return NUMPY_BATCH_CLIP(*args)
    if dense is not None:
        if dense.shape[1] not in (3, 4):
            return NUMPY_BATCH_CLIP(*args)
        rings = dense[indices]
    else:
        selected = [polys[i] for i in indices.tolist()]
        width = len(selected[0])
        if width not in (3, 4) or any(len(f) != width for f in selected):
            return NUMPY_BATCH_CLIP(*args)
        rings = np.asarray(selected, dtype=np.int64)
    if rings.shape[1] == 4 and (concave is None or np.any(concave[indices])):
        return NUMPY_BATCH_CLIP(*args)
    valid, pos, neg, lengths, pairs = clip_strict_rings(
        rings, sides, vertex_count, bool(clear_inner), bool(clear_outer))
    if not valid:
        return NUMPY_BATCH_CLIP(*args)
    # Convert only the initialized prefixes; never expose padded memory.
    counts = lengths.tolist()
    pos_rows = pos.tolist() if not clear_outer else None
    neg_rows = neg.tolist() if not clear_inner else None
    # Merge in original face order; intersection IDs are first encounter.
    kept = crossing | ((~negative) if not clear_outer else False) | (
        (~positive) if not clear_inner else False)
    faces = []
    cut_indices = indices.tolist()
    cursor = 0
    for i in np.flatnonzero(kept).tolist():
        if cursor < len(cut_indices) and i == cut_indices[cursor]:
            p, n = counts[cursor]
            if p:
                faces.append(pos_rows[cursor][:p])
            if n:
                faces.append(neg_rows[cursor][:n])
            cursor += 1
        else:
            faces.append(polys[i])
    return faces, pairs.tolist()
