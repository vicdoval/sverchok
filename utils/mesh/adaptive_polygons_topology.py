# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable joined topology for Adaptive Polygons donor copies.

Dense, equal-arity topology uses a single output array. Mixed arity retains
ordinary polygon lists; topology is never represented by an object array.
Block order, winding and per-copy vertex offsets are preserved.
"""
from collections import OrderedDict
import numpy as np


def join_topology(blocks, vertex_counts, output_numpy=False,
                  temporary_budget=8 * 1024**2, *, legacy_edges=False):
    """Join one edge or polygon domain, independent of the other domain.

    ``blocks`` contains one donor topology per output patch (possibly empty).
    ``vertex_counts`` contains the corresponding generated vertex counts.
    Repeated blocks may share object identity. Nonempty homogeneous domains
    return int64 arrays when requested; mixed arity always returns lists.
    With output_numpy=False, output is a list of index lists, except
    legacy_edges preserves tuple rows for non-array donor edge blocks.
    """
    if len(blocks) != len(vertex_counts):
        raise ValueError('Expected one topology block per vertex block')
    counts = np.asarray(vertex_counts, dtype=np.int64)
    if counts.ndim != 1 or np.any(counts < 0):
        raise ValueError('Expected non-negative per-patch vertex counts')
    if not len(blocks):
        return []
    v_offsets = np.empty(len(counts)+1, dtype=np.int64)
    v_offsets[0] = 0
    np.cumsum(counts, out=v_offsets[1:])
    row_counts = np.fromiter((len(block) for block in blocks), dtype=np.int64,
                             count=len(blocks))
    row_offsets = np.empty(len(blocks)+1, dtype=np.int64)
    row_offsets[0] = 0
    np.cumsum(row_counts, out=row_offsets[1:])
    if not row_offsets[-1]:
        return []

    # Cache only arity metadata, not copies of potentially large donors.
    # Source blocks remain alive in the caller's sequence throughout the call.
    arities = {}
    width = None
    homogeneous = True
    for block in blocks:
        if not len(block):
            continue
        key = id(block)
        if key not in arities:
            if isinstance(block, np.ndarray) and block.ndim == 2:
                arities[key] = block.shape[1]
            else:
                first = len(block[0])
                arities[key] = first if all(len(row) == first for row in block) else None
        arity = arities[key]
        if arity is None or (width is not None and arity != width):
            homogeneous = False
            break
        width = arity
    if not homogeneous:
        return [[int(index) + int(offset) for index in row]
                for block, offset in zip(blocks, v_offsets) for row in block]

    result = np.empty((int(row_offsets[-1]), width), dtype=np.int64)
    # Each contiguous run shares the same donor topology. Use broadcasted
    # addition directly into its disjoint output view (no tiled input mesh).
    # A bounded cache avoids rebuilding small repeated non-contiguous donors.
    dense_cache = OrderedDict()
    begin = 0
    while begin < len(blocks):
        block = blocks[begin]
        end = begin+1
        while end < len(blocks) and blocks[end] is block:
            end += 1
        n = len(block)
        if n:
            key = id(block)
            if key not in dense_cache:
                dense_cache[key] = np.asarray(block, dtype=np.int64).reshape(n,width)
                if len(dense_cache) > 16:
                    dense_cache.popitem(last=False)
            else:
                dense_cache.move_to_end(key)
            dense = dense_cache[key]
            # Output view is preallocated; bound work per call for large runs.
            chunk = max(1, int(temporary_budget)//max(1,n*width*8))
            for i in range(begin,end,chunk):
                j = min(i+chunk,end)
                view = result[row_offsets[i]:row_offsets[j]].reshape(j-i,n,width)
                np.add(dense[None,:,:],v_offsets[i:j,None,None],out=view)
        begin = end
    if output_numpy:
        return result
    if not legacy_edges or width != 2:
        return result.tolist()
    # Do not first allocate a Python list for every edge only to replace
    # it with a tuple. Convert columns directly and zip contiguous runs
    # of Python donors; retain list rows for ndarray donors.
    rows = []
    begin = 0
    while begin < len(blocks):
        array_rows = isinstance(blocks[begin], np.ndarray)
        end = begin + 1
        while end < len(blocks) and isinstance(blocks[end], np.ndarray) == array_rows:
            end += 1
        view = result[row_offsets[begin]:row_offsets[end]]
        if array_rows:
            rows.extend(view.tolist())
        else:
            rows.extend(zip(view[:, 0].tolist(), view[:, 1].tolist()))
        begin = end
    return rows


def topology_array(block):
    """Return dense integer topology, preserving empty and ragged domains."""
    if not len(block):
        return []
    if isinstance(block, np.ndarray) and block.ndim == 2:
        return np.asarray(block, dtype=np.int64)
    width = len(block[0])
    if all(len(row) == width for row in block):
        return np.asarray(block, dtype=np.int64)
    return block
