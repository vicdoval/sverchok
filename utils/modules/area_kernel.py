# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone triangle/quad area kernels; requires only NumPy.

Numba is an optional, explicitly requested experimental backend. No Blender
or Sverchok imports are needed. Quads use the historical fixed diagonal 0-2.
"""
import numpy as np


def can_vectorize_areas(verts, polygons):
    return (isinstance(verts, np.ndarray) and verts.ndim == 2
            and verts.shape[1] == 3 and verts.dtype.kind in 'fiu'
            and isinstance(polygons, np.ndarray) and polygons.ndim == 2
            and polygons.shape[1] in (3, 4) and polygons.dtype.kind in 'iu'
            and len(polygons) >= 32)


def prepare_dense(verts, polygons):
    """Return dense buffers, or None for unsupported geometry."""
    try:
        faces = np.asarray(polygons)
    except (ValueError, TypeError):
        return None
    if faces.ndim == 1 and faces.size == 0:
        faces = np.empty((0, 3), dtype=np.intp)
    if (faces.ndim != 2 or faces.shape[1] not in (3, 4)
            or faces.dtype.kind not in 'iu'):
        return None
    vertices = np.asarray(verts, dtype=np.float32)
    if vertices.ndim == 1 and vertices.size == 0:
        vertices = vertices.reshape(0, 3)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        return None
    return vertices, faces


def numpy_dense(vertices, faces):
    """Area array, bounded temporary memory; inputs are prepared buffers."""
    # NumPy may wrap uint64 indices to signed pointer-sized integers.
    if faces.size and faces.dtype.kind == 'u' and faces.dtype.itemsize >= np.dtype(np.intp).itemsize:
        if int(faces.max()) >= len(vertices):
            raise IndexError("face index out of bounds")
    result = np.empty(len(faces), dtype=np.float64)
    for start in range(0, len(faces), 65536):
        xyz = vertices[faces[start:start + 65536]]

        def tri(i, j, k):
            return (0.5 * np.linalg.norm(np.cross(
                xyz[:, j] - xyz[:, i], xyz[:, k] - xyz[:, i]),
                axis=1)).astype(np.float64)

        areas = tri(0, 1, 2)
        if faces.shape[1] == 4:
            areas += tri(0, 2, 3)
        result[start:start + len(areas)] = areas
    return result


def group_areas(areas, groups):
    """Preserve zip truncation and the historical None-first group ordering."""
    grouped = {}
    for key, value in zip(groups, areas):
        grouped.setdefault(key, []).append(value)
    keys = sorted(grouped, key=lambda x: (x is not None, x))
    return [sum(grouped[key]) for key in keys], keys


def numba_available():
    """Import lazily; NumPy-only installations need not import Numba."""
    try:
        from numba import config
    except ImportError:
        return False
    return not config.DISABLE_JIT


def numba_dense(vertices, faces, parallel=False):
    """Experimental backend. Validate indices before unchecked native loops."""
    if not numba_available():
        raise RuntimeError("Numba JIT is unavailable")
    if faces.size:
        if faces.dtype.kind == 'i' and int(faces.min()) < -len(vertices):
            raise IndexError("face index out of bounds")
        if int(faces.max()) >= len(vertices):
            raise IndexError("face index out of bounds")
    # Normalize signatures to avoid compiling for every input dtype/layout.
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.intp)
    # Read-only arrays are safe. Keep them read-only rather than copying.
    if __package__:
        from .area_numba import serial_areas, parallel_areas
    else:
        from area_numba import serial_areas, parallel_areas
    fn = parallel_areas if parallel else serial_areas
    return fn(vertices, faces)


def dense_areas(verts, polygons, backend='numpy', output_numpy=False):
    """Standalone public entry point; accepts dense lists or NumPy arrays.

    Irregular polygons/ngons are intentionally outside this kernel's contract.
    Forced Numba backends report unavailable JIT instead of silently changing
    the benchmark's algorithm. Auto currently uses NumPy.
    """
    data = prepare_dense(verts, polygons)
    if data is None:
        raise ValueError("dense triangle or quad geometry required")
    if backend in ('auto', 'numpy'):
        result = numpy_dense(*data)
    elif backend in ('numba', 'numba_parallel'):
        result = numba_dense(*data, parallel=backend == 'numba_parallel')
    else:
        raise ValueError("unknown backend: " + backend)
    return result if output_numpy else result.tolist()
