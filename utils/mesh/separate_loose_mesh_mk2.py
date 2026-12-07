# ##### BEGIN GPL LICENSE BLOCK #####
#
#  This program is free software; you can redistribute it and/or
#  modify it under the terms of the GNU General Public License
#  as published by the Free Software Foundation; either version 2
#  of the License, or (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program; if not, write to the Free Software Foundation,
#  Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
#
# ##### END GPL LICENSE BLOCK #####

"""Connected mesh components with separate edge and polygon topology.

The Python backend does not require NumPy or Blender. All backends share
validation, component ordering and reconstruction, including original indices.
"""
from functools import lru_cache
from operator import index as integer_index


def _rows(rows, count, minimum, maximum=None):
    """Keep row order and source indices, ignoring empty rows."""
    result = []
    for row_index, row in enumerate(rows):
        if not len(row):
            continue
        if len(row) < minimum or (maximum is not None and len(row) > maximum):
            raise ValueError('Invalid edge or polygon length')
        indices = [integer_index(i) for i in row]
        if min(indices) < 0 or max(indices) >= count:
            raise ValueError('Topology index outside vertex range')
        result.append((row_index, indices))
    return result


def _pairs(edges, polygons):
    # A star connects every vertex of a face without a quadratic clique.
    for rows in (edges, polygons):
        for _, row in rows:
            root = row[0]
            for i in range(1, len(row)):
                yield root, row[i]


def _union_pairs(parent, pairs):
    """Union/find with path halving, shared by Python and Numba."""
    for a, b in pairs:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a < b:
            parent[b] = a
        elif b < a:
            parent[a] = b
    # Parents always point to a lower index, so one ascending pass suffices.
    for i in range(len(parent)):
        parent[i] = parent[parent[i]]
    return parent


@lru_cache(maxsize=1)
def _numba_kernel():
    try:
        import numba
    except ImportError:
        return None
    if numba.config.DISABLE_JIT:
        return None
    return numba.njit(_union_pairs)


def resolve_backend(backend):
    """Report the effective backend, without making Numba mandatory."""
    if backend == 'PYTHON':
        return backend
    if backend not in ('NUMPY', 'NUMBA'):
        raise ValueError('Unknown separate-loose backend: ' + str(backend))
    try:
        import numpy
    except ImportError:
        return 'PYTHON'
    if backend == 'NUMBA' and _numba_kernel() is None:
        return 'PYTHON'
    return backend


def _numpy_labels(parent, pairs, np):
    """Vectorized monotone hooking with path compression.

    Repeated hooking is needed when several edges share a root. minimum.at
    handles duplicate indices, unlike ordinary advanced assignment.
    """
    if not len(pairs):
        return parent
    u, v = pairs.T
    while True:
        a, b = parent[u], parent[v]
        if np.array_equal(a, b):
            return parent
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while True:
            compressed = parent[parent]
            if np.array_equal(compressed, parent):
                break
            parent = compressed


def _labels(count, edges, polygons, backend):
    if backend == 'PYTHON':
        return _union_pairs(list(range(count)), _pairs(edges, polygons))
    import numpy as np
    pairs = np.asarray(list(_pairs(edges, polygons)), dtype=np.intp).reshape(-1, 2)
    parent = np.arange(count, dtype=np.intp)
    if backend == 'NUMBA':
        return _numba_kernel()(parent, pairs)
    return _numpy_labels(parent, pairs, np)


def separate_mesh(vertices, edges=(), polygons=(), *, backend='PYTHON'):
    """Return six aligned lists of parts: vertices, edges, polygons and
    their respective original vertex, edge and polygon indices.

    Explicit edges and polygon incidence jointly define connectivity.
    Isolated vertices become singleton parts. No implicit edges are emitted.
    Parts and their vertices are ordered by original vertex index; topology
    rows preserve input order, duplicates and winding. Inputs are not mutated.
    """
    count = len(vertices)
    edges = _rows(edges, count, 2, 2)
    polygons = _rows(polygons, count, 3)
    labels = _labels(count, edges, polygons, resolve_backend(backend))
    part_by_root = {}
    part_of = [0] * count
    local_of = [0] * count
    vs, es, ps, vi, ei, pi = [], [], [], [], [], []
    for i, root in enumerate(labels):
        root = int(root)
        part = part_by_root.get(root)
        if part is None:
            part = len(vs)
            part_by_root[root] = part
            vs.append([])
            es.append([])
            ps.append([])
            vi.append([])
            ei.append([])
            pi.append([])
        part_of[i] = part
        local_of[i] = len(vi[part])
        vi[part].append(i)
        vertex = vertices[i]
        # Independent coordinate rows; ndarray rows become normal lists.
        vs[part].append(vertex if isinstance(vertex, tuple) else list(vertex))
    for rows, topology, indices in ((edges, es, ei), (polygons, ps, pi)):
        for original_index, row in rows:
            part = part_of[row[0]]
            topology[part].append([local_of[i] for i in row])
            indices[part].append(original_index)
    return vs, es, ps, vi, ei, pi
