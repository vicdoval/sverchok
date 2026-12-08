# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable, immutable mesh values for Sverchok sockets."""
from dataclasses import dataclass
import numpy as np

from .buffers import RaggedArray


@dataclass(frozen=True, slots=True, eq=False)
class _FrozenBuffer:
    """Immutable bytes and metadata, without retaining any ndarray."""
    payload: bytes
    shape: tuple
    dtype: str

    @classmethod
    def from_array(cls, array):
        a = np.ascontiguousarray(array)
        return cls(a.tobytes(), a.shape, a.dtype.str)

    def view(self):
        # Both the view and its base ndarray are local to each accessor.
        return np.frombuffer(self.payload, dtype=self.dtype).reshape(self.shape)


def _matrix(value, width, dtype, name, integer=False):
    array = np.asarray(value)
    if array.shape == (0,):
        array = array.reshape(0, width)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f'{name} must have shape (N, {width})')
    if integer and array.size and array.dtype.kind not in 'iu':
        raise ValueError(f'{name} must contain integer indices')
    if not integer and array.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must contain real coordinates')
    return np.asarray(array, dtype=dtype)


def _faces(rows):
    if isinstance(rows, RaggedArray):
        ragged = RaggedArray(rows.indices, rows.offsets)
    else:
        # BMesh and legacy modifiers often produce a list of equal-width
        # faces. A single dense conversion avoids one ndarray allocation
        # per polygon and the later concatenate of all those tiny arrays.
        if (isinstance(rows, (list, tuple)) and len(rows)
                and isinstance(rows[0], (list, tuple))):
            width = len(rows[0])
            # Do not let NumPy promote invalid per-row dtypes (e.g. a
            # boolean-only row alongside integer rows) into valid integers.
            if (all(type(row) in (list, tuple) and len(row) == width for row in rows)
                    and all(type(i) is int for row in rows for i in row)):
                try:
                    dense = np.asarray(rows)
                except (TypeError, ValueError):
                    dense = None
                if dense is not None and dense.ndim == 2 and dense.dtype.kind in 'iu':
                    rows = dense
        if isinstance(rows, np.ndarray) and rows.ndim == 2:
            if rows.size and rows.dtype.kind not in 'iu':
                raise ValueError('Faces must contain integer index sequences')
        else:
            for row in rows:
                a = np.asarray(row)
                if a.ndim != 1 or a.dtype.kind not in 'iu':
                    raise ValueError('Faces must contain integer index sequences')
        ragged = RaggedArray.from_rows(rows)
    if np.any(np.diff(ragged.offsets) < 3):
        raise ValueError('Each face must contain at least three indices')
    return ragged


def _check_indices(indices, count, name):
    if indices.size and (indices.min() < 0 or indices.max() >= count):
        raise ValueError(f'{name} contain indices outside the vertex range')


@dataclass(frozen=True, eq=False, init=False, slots=True)
class SvMesh:
    """One mesh, not a batch. Edges are explicit; none are inferred from faces.

    Buffers are owned by the value and immutable. No Blender imports. Equality
    is by identity; compare components explicitly for geometric equality.
    """
    _vertices: _FrozenBuffer
    _edges: _FrozenBuffer
    _face_indices: _FrozenBuffer
    _face_offsets: _FrozenBuffer
    _uniform_face_width: int | None

    @property
    def vertices(self):
        return self._vertices.view()

    @property
    def edges(self):
        return self._edges.view()

    @property
    def faces(self):
        # The storage was validated on construction. Create a fresh wrapper
        # without revalidating all offsets on every access. Do not change
        # RaggedArray's behavior for other geometry algorithms.
        result = object.__new__(RaggedArray)
        object.__setattr__(result, 'indices', self._face_indices.view())
        object.__setattr__(result, 'offsets', self._face_offsets.view())
        return result

    def uniform_face_indices(self):
        """Read-only dense view for nonempty uniform faces; None otherwise."""
        if self._uniform_face_width is None:
            return None
        return self._face_indices.view().reshape(-1, self._uniform_face_width)

    def shares_topology(self, other):
        """Whether the same immutable topology buffers are shared."""
        return (isinstance(other, SvMesh) and self._edges is other._edges
                and self._face_indices is other._face_indices
                and self._face_offsets is other._face_offsets)

    def __init__(self, vertices, edges=(), faces=()):
        v = _matrix(vertices, 3, np.float64, 'Vertices')
        e = _matrix(edges, 2, np.intp, 'Edges', integer=True)
        f = _faces(faces)
        _check_indices(e, len(v), 'Edges')
        _check_indices(f.indices, len(v), 'Faces')
        object.__setattr__(self, '_vertices', _FrozenBuffer.from_array(v))
        object.__setattr__(self, '_edges', _FrozenBuffer.from_array(e))
        object.__setattr__(self, '_face_indices', _FrozenBuffer.from_array(f.indices))
        object.__setattr__(self, '_face_offsets', _FrozenBuffer.from_array(f.offsets))
        width = int(f.offsets[1]) if len(f) else 0
        uniform = width if width and np.all(np.diff(f.offsets) == width) else None
        object.__setattr__(self, '_uniform_face_width', uniform)

    def with_vertices(self, vertices):
        v = _matrix(vertices, 3, np.float64, 'Vertices')
        if len(v) != self._vertices.shape[0]:
            raise ValueError('with_vertices requires the same vertex count')
        result = object.__new__(type(self))
        object.__setattr__(result, '_vertices', _FrozenBuffer.from_array(v))
        object.__setattr__(result, '_edges', self._edges)
        object.__setattr__(result, '_face_indices', self._face_indices)
        object.__setattr__(result, '_face_offsets', self._face_offsets)
        object.__setattr__(result, '_uniform_face_width', self._uniform_face_width)
        return result

    def to_pydata(self):
        return self.vertices.tolist(), self.edges.tolist(), self.faces.to_list()

    def __repr__(self):
        return (f'<SvMesh: {self._vertices.shape[0]} vertices, '
                f'{self._edges.shape[0]} edges, {self._face_offsets.shape[0]-1} faces>')


def map_meshes(data, func):
    """Map mesh leaves without flattening groups (including empty groups)."""
    if isinstance(data, SvMesh):
        return func(data)
    if isinstance(data, (list, tuple)):
        return [map_meshes(item, func) for item in data]
    raise TypeError(f'Expected SvMesh or a list of meshes, got {type(data).__name__}')


def mesh_component(data, component):
    """Legacy outputs are independent Python lists, not shared NumPy buffers."""
    def extract(mesh):
        if component == 'VERTICES':
            return mesh.vertices.tolist()
        if component == 'EDGES':
            return mesh.edges.tolist()
        if component == 'FACES':
            return mesh.faces.to_list()
        if component == 'FACES_OR_EDGES':
            return mesh.faces.to_list() if len(mesh.faces) else mesh.edges.tolist()
        raise ValueError(f'Unknown mesh component: {component}')
    return map_meshes(data, extract)


def _vertex_leaf(value):
    if isinstance(value, np.ndarray):
        return value.ndim == 2 and value.shape[1] == 3
    if not isinstance(value, (tuple, list)):
        raise TypeError('Expected vertex lists or NumPy arrays')
    if not value:
        return True
    for row in value:
        if not isinstance(row, (tuple, list, np.ndarray)) or len(row) != 3:
            return False
        if not all(isinstance(x, (int, float, np.integer, np.floating)) for x in row):
            return False
    return True


def compose_meshes(vertices, edges=None, faces=None):
    """Compose matched object trees. None means omitted topology, not a list.

    Explicit inputs must have identical object/group counts. An empty list at
    object level represents an empty mesh; a completely empty root is no data.
    """
    def visit(v, e, f):
        if _vertex_leaf(v):
            return SvMesh(v, () if e is None else e, () if f is None else f)
        return group(v, e, f)

    def group(v, e, f):
        if not isinstance(v, (list, tuple, np.ndarray)):
            raise TypeError('Expected a group of vertex lists')
        for name, value in (('Edges', e), ('Faces', f)):
            if value is not None and (not isinstance(value, (list, tuple, np.ndarray))
                                      or len(value) != len(v)):
                raise ValueError(f'{name} must match the vertex object/group count')
        return [visit(item, None if e is None else e[i], None if f is None else f[i])
                for i, item in enumerate(v)]
    return group(vertices, edges, faces)
