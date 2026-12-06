# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable, immutable mesh values for Sverchok sockets."""
from dataclasses import dataclass
import numpy as np

from .buffers import RaggedArray


def _frozen_array(array):
    # A read-only view over immutable bytes: even setflags(write=True) fails.
    a = np.ascontiguousarray(array)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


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
        ragged = rows
    else:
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
    return RaggedArray(_frozen_array(ragged.indices), _frozen_array(ragged.offsets))


def _check_indices(indices, count, name):
    if indices.size and (indices.min() < 0 or indices.max() >= count):
        raise ValueError(f'{name} contain indices outside the vertex range')


@dataclass(frozen=True, eq=False, init=False)
class SvMesh:
    """One mesh, not a batch. Edges are explicit; none are inferred from faces.

    Buffers are owned by the value and immutable. No Blender imports. Equality
    is by identity; compare components explicitly for geometric equality.
    """
    vertices: np.ndarray
    edges: np.ndarray
    faces: RaggedArray

    def __init__(self, vertices, edges=(), faces=()):
        v = _matrix(vertices, 3, np.float64, 'Vertices')
        e = _matrix(edges, 2, np.intp, 'Edges', integer=True)
        f = _faces(faces)
        _check_indices(e, len(v), 'Edges')
        _check_indices(f.indices, len(v), 'Faces')
        object.__setattr__(self, 'vertices', _frozen_array(v))
        object.__setattr__(self, 'edges', _frozen_array(e))
        object.__setattr__(self, 'faces', f)

    def with_vertices(self, vertices):
        v = _matrix(vertices, 3, np.float64, 'Vertices')
        if len(v) != len(self.vertices):
            raise ValueError('with_vertices requires the same vertex count')
        result = object.__new__(type(self))
        object.__setattr__(result, 'vertices', _frozen_array(v))
        object.__setattr__(result, 'edges', self.edges)
        object.__setattr__(result, 'faces', self.faces)
        return result

    def to_pydata(self):
        return self.vertices.tolist(), self.edges.tolist(), self.faces.to_list()

    def __repr__(self):
        return (f'<SvMesh: {len(self.vertices)} vertices, {len(self.edges)} edges, '
                f'{len(self.faces)} faces>')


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
