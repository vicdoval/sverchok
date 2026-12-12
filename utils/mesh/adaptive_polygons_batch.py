# SPDX-License-Identifier: GPL-3.0-or-later
"""Batched interpolation for groups of compatible Adaptive Polygons patches.

As in Inset Special's packed geometry path, allocate the output once and
let each patch own a disjoint slice. No Blender/Numba dependency.
"""
import numpy as np


def patch_offsets(vertex_counts):
    """Exclusive prefix sums for variable donor sizes, in output order."""
    counts = np.asarray(vertex_counts, dtype=np.int64)
    if counts.ndim != 1 or np.any(counts < 0):
        raise ValueError("Expected non-negative per-patch vertex counts")
    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return offsets


def map_patch_batch(weights, corners, donor_heights, z_scale=1.0, z_offset=0.0,
                    normals=None, face_normals=None, unit_normals=False,
                    out=None, temporary_budget=32 * 1024**2):
    """Map one prepared donor to a batch of compatible recipient patches.

    weights: (donor vertices, 3 or 4)
    corners: (patches, 3 or 4, xyz)
    donor_heights: (donor vertices,)
    z_scale, z_offset: scalar or (patches,)
    normals: optional (patches, 3 or 4, xyz)
    face_normals: (patches, xyz), used when normals is None
    out: optional writable float64 (patches, donor vertices, xyz)

    Process bounded chunks; the budget covers estimated temporary buffers,
    not caller-owned inputs or the final output.
    """
    weights = np.asarray(weights, dtype=np.float64)
    corners = np.asarray(corners, dtype=np.float64)
    donor_heights = np.asarray(donor_heights, dtype=np.float64)
    count, donor_count = len(corners), len(weights)
    if (weights.ndim != 2 or corners.shape != (count, weights.shape[1], 3)
            or donor_heights.shape != (donor_count,)):
        raise ValueError("Incompatible donor weights, patch corners or heights")
    scales = np.broadcast_to(np.asarray(z_scale, dtype=np.float64), (count,))
    offsets = np.broadcast_to(np.asarray(z_offset, dtype=np.float64), (count,))
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float64)
        if normals.shape != corners.shape:
            raise ValueError("Patch normals must match patch corners")
    else:
        face_normals = np.asarray(face_normals, dtype=np.float64)
        if face_normals.shape != (count, 3):
            raise ValueError("Expected one face normal per patch")
    shape = (count, donor_count, 3)
    if out is None:
        out = np.empty(shape, dtype=np.float64)
    elif out.shape != shape or out.dtype != np.float64:
        raise ValueError("Output must have shape (patches, donor vertices, 3) and dtype float64")
    if not count or not donor_count:
        return out

    # Height, direction and normalization temporaries plus some headroom.
    bytes_per_patch = max(1, donor_count * 8 * 8)
    chunk = max(1, int(temporary_budget) // bytes_per_patch)
    for begin in range(0, count, chunk):
        end = min(begin + chunk, count)
        result = out[begin:end]
        np.matmul(weights, corners[begin:end], out=result)
        heights = (scales[begin:end, None] * donor_heights[None, :]
                   + offsets[begin:end, None])
        if normals is not None:
            directions = np.matmul(weights, normals[begin:end])
            if unit_normals:
                lengths = np.linalg.norm(directions, axis=2, keepdims=True)
                np.divide(directions, lengths, out=directions, where=lengths != 0)
            directions *= heights[:, :, None]
            result += directions
        else:
            result += face_normals[begin:end, None, :] * heights[:, :, None]
    return out


def auto_z_scale_batch(corners, source_lengths):
    """Geometric mean of valid cyclic edge ratios for each recipient patch.

    Calculate destination edge lengths in float32, as Mathutils does.
    Ratios and their product use float64. Ignore edges of length <= 1e-6
    in either domain, and return zero when no valid edges remain.
    """
    corners = np.asarray(corners, dtype=np.float32)
    source = np.asarray(source_lengths, dtype=np.float64)
    if corners.ndim != 3 or corners.shape[1:] != (len(source), 3):
        raise ValueError("Incompatible automatic Z scale inputs")
    delta = corners - np.roll(corners, -1, axis=1)
    destination = np.linalg.norm(delta, axis=2).astype(np.float64)
    valid = (source > 1e-6) & (destination > 1e-6)
    ratios = np.ones_like(destination)
    np.divide(destination, source, out=ratios, where=valid)
    count = valid.sum(axis=1)
    exponent = np.zeros(len(corners), dtype=np.float64)
    np.divide(1., count, out=exponent, where=count > 0)
    return np.where(count > 0, np.prod(ratios, axis=1)**exponent, 0.)
