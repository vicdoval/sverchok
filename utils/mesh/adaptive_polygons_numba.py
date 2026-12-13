# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional Numba backend for compatible groups of Adaptive Polygons patches.

Import this module only when Numba is available. The parallel loop owns
disjoint slices, as in Inset Special. No fastmath: preserve finite zero
normals and avoid introducing different interpolation semantics.
"""
import numpy as np
from numba import njit, prange

# Standalone tests/benchmarks import this file by its short name. Numba's
# disk cache serializes the module name, so do not populate the production
# cache with entries that a fresh Blender process cannot import.
_CACHE = __name__ == 'sverchok.utils.mesh.adaptive_polygons_numba'


@njit(cache=_CACHE, inline='always')
def _map_one_patch(p, weights, corners, heights, scales, offsets, normals,
                   face_normals, map_normals, unit_normals, out):
    for v in range(len(weights)):
        x = y = z = 0.0
        nx = ny = nz = 0.0
        for k in range(weights.shape[1]):
            w = weights[v,k]
            x += w * corners[p,k,0]
            y += w * corners[p,k,1]
            z += w * corners[p,k,2]
            if map_normals:
                nx += w * normals[p,k,0]
                ny += w * normals[p,k,1]
                nz += w * normals[p,k,2]
        if map_normals:
            if unit_normals:
                length = np.sqrt(nx*nx + ny*ny + nz*nz)
                if length > 0.0:
                    nx /= length
                    ny /= length
                    nz /= length
        else:
            nx = face_normals[p,0]
            ny = face_normals[p,1]
            nz = face_normals[p,2]
        height = heights[v]*scales[p] + offsets[p]
        out[p,v,0] = x + nx*height
        out[p,v,1] = y + ny*height
        out[p,v,2] = z + nz*height


@njit(cache=_CACHE)
def _map_serial(weights, corners, heights, scales, offsets, normals,
                face_normals, map_normals, unit_normals, out):
    for p in range(len(corners)):
        _map_one_patch(p, weights, corners, heights, scales, offsets, normals,
                       face_normals, map_normals, unit_normals, out)


@njit(cache=_CACHE, parallel=True)
def _map_parallel(weights, corners, heights, scales, offsets, normals,
                  face_normals, map_normals, unit_normals, out):
    for p in prange(len(corners)):
        _map_one_patch(p, weights, corners, heights, scales, offsets, normals,
                       face_normals, map_normals, unit_normals, out)


def map_patch_batch_numba(weights, corners, donor_heights, z_scale=1.0,
                          z_offset=0.0, normals=None, face_normals=None,
                          unit_normals=False, out=None, parallel=False):
    """Same geometry contract as map_patch_batch, without intermediate arrays."""
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    corners = np.ascontiguousarray(corners, dtype=np.float64)
    heights = np.ascontiguousarray(donor_heights, dtype=np.float64)
    count, donor_count = len(corners), len(weights)
    if (weights.ndim != 2 or corners.shape != (count, weights.shape[1], 3)
            or heights.shape != (donor_count,)):
        raise ValueError("Incompatible donor weights, patch corners or heights")
    scales = np.ascontiguousarray(np.broadcast_to(z_scale, (count,)), dtype=np.float64)
    offsets = np.ascontiguousarray(np.broadcast_to(z_offset, (count,)), dtype=np.float64)
    map_normals = normals is not None
    if map_normals:
        normals = np.ascontiguousarray(normals, dtype=np.float64)
        if normals.shape != corners.shape:
            raise ValueError("Patch normals must match patch corners")
        face_normals = np.empty((0,3), dtype=np.float64)
    else:
        face_normals = np.ascontiguousarray(face_normals, dtype=np.float64)
        if face_normals.shape != (count,3):
            raise ValueError("Expected one face normal per patch")
        normals = np.empty((0,0,3), dtype=np.float64)
    shape = (count, donor_count, 3)
    if out is None:
        out = np.empty(shape, dtype=np.float64)
    elif out.shape != shape or out.dtype != np.float64:
        raise ValueError("Output must match expected shape and dtype float64")
    if not count or not donor_count:
        return out
    kernel = _map_parallel if parallel else _map_serial
    kernel(weights, corners, heights, scales, offsets, normals, face_normals,
           map_normals, unit_normals, out)
    return out
