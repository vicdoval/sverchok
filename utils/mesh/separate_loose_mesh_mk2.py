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
        indices = list(map(integer_index, row))
        if min(indices) < 0 or max(indices) >= count:
            raise ValueError('Topology index outside vertex range')
        result.append((row_index, indices))
    return result


def _prepare_rows(rows, count, minimum, maximum, backend):
    """Use a dense integer matrix when possible; ragged rows stay Python."""
    if backend != 'PYTHON' and len(rows):
        import numpy as np
        try:
            dense = np.asarray(rows)
        except (ValueError, TypeError, OverflowError):
            dense = None
        if (dense is not None and dense.ndim == 2
                and dense.dtype.kind in 'iu' and dense.shape[1] >= minimum
                and (maximum is None or dense.shape[1] <= maximum)):
            if int(dense.min()) < 0 or int(dense.max()) >= count:
                raise ValueError('Topology index outside vertex range')
            return dense.astype(np.intp, copy=False)
    return _rows(rows, count, minimum, maximum)


def _iter_rows(rows):
    if isinstance(rows, list):
        return iter(rows)
    return enumerate(rows.tolist())


def _row_indices(rows):
    if isinstance(rows, list):
        return [i for i, _ in rows]
    return list(range(len(rows)))


def _topology_rows(rows):
    if isinstance(rows, list):
        return [row for _, row in rows]
    return rows.tolist()


def _row_starts(rows):
    if isinstance(rows, list):
        return ((i, row[0]) for i, row in rows)
    return enumerate(rows[:, 0].tolist())


def _dense_pairs(rows, np):
    if isinstance(rows, list):
        return np.asarray(list(_pairs(rows, ())), dtype=np.intp).reshape(-1, 2)
    if rows.shape[1] == 2:
        return rows
    pairs = np.empty((len(rows), rows.shape[1]-1, 2), dtype=np.intp)
    pairs[:, :, 0] = rows[:, :1]
    pairs[:, :, 1] = rows[:, 1:]
    return pairs.reshape(-1, 2)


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
    ep = _dense_pairs(edges, np)
    pp = _dense_pairs(polygons, np)
    pairs = np.concatenate((ep, pp)) if len(ep) and len(pp) else (ep if len(ep) else pp)
    parent = np.arange(count, dtype=np.intp)
    if backend == 'NUMBA':
        return _numba_kernel()(parent, pairs)
    return _numpy_labels(parent, pairs, np)


def separate_mesh(vertices, edges=(), polygons=(), *, backend='PYTHON'):
    """Return all six aligned lists: V, E, P and their original indices.

    Explicit edges and polygon incidence jointly define connectivity.
    Isolated vertices become singleton parts. No implicit edges are emitted.
    Parts and their vertices are ordered by original vertex index; topology
    rows preserve input order, duplicates and winding. Inputs are not mutated.
    """
    result, _ = separate_mesh_selected(vertices, edges, polygons, backend=backend)
    return result


def _copy_vertex(vertex):
    # Independent coordinate rows; ndarray rows become normal lists.
    return vertex if isinstance(vertex, tuple) else list(vertex)


def separate_mesh_selected(vertices, edges=(), polygons=(), *, backend='PYTHON',
                           outputs=(True,)*6):
    """Return (six outputs, part count); unrequested outputs are empty lists.

    Connectivity and validation always use both types of topology. Only
    requested data is reconstructed, even when only the part count is needed.
    """
    want_v, want_e, want_p, want_vi, want_ei, want_pi = outputs
    count = len(vertices)
    backend = resolve_backend(backend)
    edges = _prepare_rows(edges, count, 2, 2, backend)
    polygons = _prepare_rows(polygons, count, 3, None, backend)
    labels = _labels(count, edges, polygons, backend)
    if not count:
        return ([], [], [], [], [], []), 0

    # In the frequent single-component case the vertex mapping is identity.
    # Validation has already made independent topology rows.
    single = (labels.count(0) == count if isinstance(labels, list)
              else not labels.any())
    if single:
        return (
            [[_copy_vertex(v) for v in vertices]] if want_v else [],
            [_topology_rows(edges)] if want_e else [],
            [_topology_rows(polygons)] if want_p else [],
            [list(range(count))] if want_vi else [],
            [_row_indices(edges)] if want_ei else [],
            [_row_indices(polygons)] if want_pi else [],
        ), 1

    # Convert NumPy scalars once; Python indexing of ndarray scalars is
    # relatively expensive during reconstruction.
    if not isinstance(labels, list):
        labels = labels.tolist()
    part_by_root = {}
    need_local = want_e or want_p
    need_parts = need_local or want_ei or want_pi
    part_of = [0] * count if need_parts else None
    local_of = [0] * count if need_local else None
    sizes = [] if need_local else None
    vs, es, ps, vi, ei, pi = [], [], [], [], [], []
    selected = tuple(out for out, want in zip((vs, es, ps, vi, ei, pi), outputs)
                     if want)
    for i, root in enumerate(labels):
        part = part_by_root.get(root)
        if part is None:
            part = len(part_by_root)
            part_by_root[root] = part
            for out in selected:
                out.append([])
            if need_local:
                sizes.append(0)
        if need_parts:
            part_of[i] = part
        if need_local:
            local_of[i] = sizes[part]
            sizes[part] += 1
        if want_vi:
            vi[part].append(i)
        if want_v:
            vs[part].append(_copy_vertex(vertices[i]))
    for rows, topology, indices, want_t, want_i in (
            (edges, es, ei, want_e, want_ei),
            (polygons, ps, pi, want_p, want_pi)):
        if not (want_t or want_i):
            continue
        if want_t:
            for original_index, row in _iter_rows(rows):
                part = part_of[row[0]]
                topology[part].append([local_of[i] for i in row])
                if want_i:
                    indices[part].append(original_index)
        else:
            for original_index, start in _row_starts(rows):
                indices[part_of[start]].append(original_index)
    return (vs, es, ps, vi, ei, pi), len(part_by_root)
