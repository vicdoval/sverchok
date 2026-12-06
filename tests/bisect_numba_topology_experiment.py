# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated optional topology/remap experiment; not imported by the addon."""
import numpy as np
from numba import njit
import mesh_bisect_numpy as core

ORIGINAL_EDGES = core._face_edges
ORIGINAL_REMAP = core._remap_face_indices


@njit(cache=False)
def packed_edge_keys(corners, lengths, vertex_count, keep_self):
    # Generate only the necessary packed keys, without successor, lo, hi,
    # and boolean-mask arrays. Preserve all corners for vertex retention.
    keys = np.empty(len(corners), dtype=np.int64)
    start = write = 0
    for length in lengths:
        end = start + length
        for i in range(start, end):
            a = corners[i]
            b = corners[start if i + 1 == end else i + 1]
            if keep_self or a != b:
                keys[write] = min(a, b) * vertex_count + max(a, b)
                write += 1
        start = end
    return keys[:write]


def numba_face_edges(faces, vertex_count, *, array=None, keep_self=False):
    # Same integer packing limit and lexicographic output as the core.
    if len(faces) < 128 or vertex_count <= 0 or vertex_count > 3037000499:
        return ORIGINAL_EDGES(faces, vertex_count, array=array, keep_self=keep_self)
    if array is not None:
        corners = np.asarray(array, dtype=np.int64).ravel()
        lengths = np.full(len(array), array.shape[1], dtype=np.int64)
    else:
        lengths = np.fromiter((len(f) for f in faces), dtype=np.int64,
                              count=len(faces))
        corners = np.fromiter((i for f in faces for i in f), dtype=np.int64,
                              count=int(lengths.sum()))
    # Keep the optimized native NumPy sort/unique rather than assume that
    # compiling sort will be faster.
    keys = np.unique(packed_edge_keys(corners, lengths, vertex_count, keep_self))
    return np.column_stack((keys // vertex_count, keys % vertex_count)), corners


@njit(cache=False)
def gather_remap(corners, mapping):
    result = np.empty(len(corners), dtype=np.int64)
    for i in range(len(corners)):
        result[i] = mapping[corners[i]]
    return result


def _unflatten(faces, flat):
    result = []
    start = 0
    for face in faces:
        stop = start + len(face)
        result.append(flat[start:stop])
        start = stop
    return result


def numpy_flat_remap(faces, corners, mapping):
    return _unflatten(faces, mapping[corners].tolist())


def numba_flat_remap(faces, corners, mapping):
    return _unflatten(faces, gather_remap(corners, mapping).tolist())
