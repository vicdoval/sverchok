# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional classification and cap-contour experiments, not used by the addon."""
import numpy as np
from numba import njit
import mesh_bisect_numpy as core

ORIGINAL_FLAGS = core._dense_face_flags
ORIGINAL_LOOPS = core._boundary_loops


@njit(cache=False)
def classify_faces(sides, rings):
    positive = np.zeros(len(rings), dtype=np.bool_)
    negative = np.zeros(len(rings), dtype=np.bool_)
    for i in range(len(rings)):
        p = n = False
        for j in range(rings.shape[1]):
            side = sides[rings[i, j]]
            p = p or side > 0
            n = n or side < 0
            if p and n:
                break
        positive[i] = p
        negative[i] = n
    return positive, negative


def numba_face_flags(sides, rings):
    if len(rings) < 64:
        return ORIGINAL_FLAGS(sides, rings)
    return classify_faces(sides, rings)


@njit(cache=False)
def on_plane_keys(corners, lengths, on_plane, vertex_count):
    keys = np.empty(len(corners), dtype=np.int64)
    start = write = 0
    for length in lengths:
        end = start + length
        for i in range(start, end):
            a = corners[i]
            b = corners[start if i + 1 == end else i + 1]
            if on_plane[a] and on_plane[b]:
                keys[write] = min(a, b) * vertex_count + max(a, b)
                write += 1
        start = end
    return keys[:write]


@njit(cache=False)
def walk_closed_loops(keys, vertex_count):
    # Sorted undirected edge keys give the same starting vertex and
    # orientation as the original sorted-link traversal.
    count = len(keys)
    first = np.full(vertex_count, -1, dtype=np.int64)
    second = np.full(vertex_count, -1, dtype=np.int64)
    degree = np.zeros(vertex_count, dtype=np.uint8)
    for key in keys:
        a, b = key // vertex_count, key % vertex_count
        if a == b or degree[a] >= 2 or degree[b] >= 2:
            return False, np.empty(0, np.int64), np.empty(0, np.int64)
        if degree[a] == 0:
            first[a] = b
        else:
            second[a] = b
        if degree[b] == 0:
            first[b] = a
        else:
            second[b] = a
        degree[a] += 1
        degree[b] += 1
    for d in degree:
        if d == 1:
            return False, np.empty(0, np.int64), np.empty(0, np.int64)
    visited = np.zeros(vertex_count, dtype=np.bool_)
    vertices = np.empty(count, dtype=np.int64)
    lengths = np.empty(count // 3 + 1, dtype=np.int64)
    write = loops = 0
    for key in keys:
        a, b = key // vertex_count, key % vertex_count
        if visited[a]:
            continue
        start = write
        vertices[write] = a
        write += 1
        visited[a] = True
        previous, current = a, b
        while current != a:
            if visited[current] or write >= count:
                return False, np.empty(0, np.int64), np.empty(0, np.int64)
            vertices[write] = current
            write += 1
            visited[current] = True
            nxt = second[current] if first[current] == previous else first[current]
            previous, current = current, nxt
        if write - start < 3:
            return False, np.empty(0, np.int64), np.empty(0, np.int64)
        lengths[loops] = write - start
        loops += 1
    return True, vertices[:write], lengths[:loops]


def numba_boundary_loops(faces, signed, threshold):
    n = len(signed)
    if len(faces) < 128 or n <= 0 or n > 3037000499:
        return ORIGINAL_LOOPS(faces, signed, threshold)
    on_plane = np.abs(np.asarray(signed)) <= max(threshold * 2, 1e-12)
    if not np.any(on_plane):
        return []
    lengths = np.fromiter((len(f) for f in faces), dtype=np.int64, count=len(faces))
    corners = np.fromiter((i for f in faces for i in f), dtype=np.int64,
                          count=int(lengths.sum()))
    keys = on_plane_keys(corners, lengths, on_plane, n)
    unique, counts = np.unique(keys, return_counts=True)
    boundary = unique[counts == 1]
    if not len(boundary):
        return []
    # Do not change the behavior of open/non-manifold or degenerate seams.
    # Avoid dense per-vertex graph buffers when the contour is very sparse.
    if n > 32 * len(boundary):
        return ORIGINAL_LOOPS(faces, signed, threshold)
    valid, flat, sizes = walk_closed_loops(boundary, n)
    if not valid:
        return ORIGINAL_LOOPS(faces, signed, threshold)
    flat = flat.tolist()
    result = []
    start = 0
    for size in sizes.tolist():
        result.append(flat[start:start + size])
        start += size
    return result
