# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 1: a mesh is a borrowed bundle of the existing components.

No conversion, validation scan, serialization, cache or geometry algorithm.
Components are treated as read-only by convention, exactly like borrowed
legacy socket data. A consumer that writes must first take a private copy.
"""
from dataclasses import dataclass, field
from copy import deepcopy
from numbers import Real


@dataclass(frozen=True, slots=True, eq=False)
class SvMesh:
    vertices: object
    edges: object = field(default_factory=list)
    faces: object = field(default_factory=list)

    def with_vertices(self, vertices):
        """Share topology only when vertex correspondence is preserved."""
        if len(vertices) != len(self.vertices):
            raise ValueError('Mesh deformation must preserve vertex count')
        return SvMesh(vertices, self.edges, self.faces)

    def copy(self):
        return SvMesh(*(deepcopy(value) for value in (self.vertices,self.edges,self.faces)))

    def __repr__(self):
        return f'<SvMesh: {len(self.vertices)} vertices, {len(self.edges)} edges, {len(self.faces)} faces>'


def map_meshes(data, fn):
    if isinstance(data, SvMesh):
        return fn(data)
    if isinstance(data, (tuple,list)):
        return [map_meshes(item,fn) for item in data]
    raise TypeError('Expected mesh values')


def iter_meshes(data):
    if isinstance(data, SvMesh):
        yield data
    elif isinstance(data, (tuple,list)):
        for item in data:
            yield from iter_meshes(item)
    else:
        raise TypeError('Expected mesh values')


def _vertex_leaf(value):
    # Inspect the existing shape or only the first coordinate, not all V.
    shape = getattr(value, 'shape', None)
    if shape is not None:
        return len(shape) == 2 and shape[1] == 3 or shape == (0,)
    if not isinstance(value, (tuple,list)):
        raise TypeError('Expected vertex collection')
    if not value:
        return True
    first = value[0]
    return (hasattr(first,'__len__') and len(first) == 3
            and isinstance(first[0],Real))


def compose_meshes(vertices, edges=None, faces=None):
    """Match already-aligned component trees; no per-vertex validation.

    Empty leaves represent empty meshes; empty root means no objects.
    None means omitted topology. Nonempty trees must have matching shapes.
    """
    def visit(v,e,f):
        if _vertex_leaf(v):
            return SvMesh(v, [] if e is None else e, [] if f is None else f)
        return group(v,e,f)
    def group(v,e,f):
        for value in (e,f):
            if value is not None and len(value) != len(v):
                raise ValueError('Component object/group counts must match')
        return [visit(item,None if e is None else e[i],None if f is None else f[i])
                for i,item in enumerate(v)]
    return group(vertices,edges,faces)


def component_tree(data, name, *, flatten=False):
    """Borrow one component; only outer list containers are created."""
    if flatten:
        return [getattr(mesh,name) for mesh in iter_meshes(data)]
    return map_meshes(data,lambda mesh: getattr(mesh,name))
