# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit input/output boundaries for shared geometry algorithms."""
from .buffers import RaggedArray
from .mesh import SvMesh, compose_meshes


def iter_meshes(data):
    if isinstance(data, SvMesh):
        yield data
    elif isinstance(data, (tuple, list)):
        for value in data:
            yield from iter_meshes(value)
    else:
        raise TypeError('Expected SvMesh or a list of meshes')


def mesh_components(data, *, representation='PYDATA', flatten=False):
    """Return three parallel component trees, preserving groups by default.

    PYDATA: independent writable lists, safe for existing algorithms.
    NUMPY_COPY: independent writable arrays and RaggedArray buffers.
    NUMPY_READONLY: independent read-only views for audited read-only kernels.

    NUMPY_DENSE_READONLY: uniform nonempty faces as read-only 2D views;
    otherwise fall back to PYDATA (including empty or mixed faces).

    Matching/broadcasting stays with the existing algorithm.
    """
    if representation not in ('PYDATA', 'NUMPY_COPY', 'NUMPY_READONLY', 'NUMPY_DENSE_READONLY'):
        raise ValueError(f'Unsupported mesh representation: {representation}')

    def leaf(mesh):
        if representation == 'PYDATA':
            return mesh.to_pydata()
        if representation == 'NUMPY_DENSE_READONLY':
            dense = mesh.uniform_face_indices()
            return mesh.to_pydata() if dense is None else (mesh.vertices, mesh.edges, dense)
        v, e, f = mesh.vertices, mesh.edges, mesh.faces
        if representation == 'NUMPY_COPY':
            return v.copy(), e.copy(), RaggedArray(f.indices.copy(), f.offsets.copy())
        return v, e, f

    def collect(triples):
        v, e, f = [], [], []
        for vs, es, fs in triples:
            v.append(vs)
            e.append(es)
            f.append(fs)
        return v, e, f

    def visit(value):
        if isinstance(value, SvMesh):
            return leaf(value)
        if not isinstance(value, (tuple, list)):
            raise TypeError('Expected SvMesh or a list of meshes')
        return collect(visit(item) for item in value)

    return collect(leaf(mesh) for mesh in iter_meshes(data)) if flatten else visit(data)


def pack_components(vertices, edges=None, faces=None, *, omitted_empty=False):
    """Pack existing kernel results only when a Mesh output is requested.

    Kernels using an empty top-level list to mean absent topology may opt
    in to omitted_empty. Explicit nonempty trees must still match vertices.
    """
    if omitted_empty:
        if edges is not None and len(edges) == 0:
            edges = None
        if faces is not None and len(faces) == 0:
            faces = None
    return compose_meshes(vertices, edges, faces)
