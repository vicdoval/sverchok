# SPDX-License-Identifier: GPL-3.0-or-later
"""Compiled per-face kernels for Inset Special (Center and Fan).

The caller groups faces by arity to preserve the established output ordering.
No Blender dependencies; the optional Numba import is only needed by this backend.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def center_geometry(vertices, faces, rates, distances, normals, fan):
    """Return generated coordinates and side faces for a homogeneous group.

    normals is either empty (derive normals) or one vector per face.
    The caller appends inner faces and metadata in the usual order.
    """
    count, sides = faces.shape
    stride = 1 if fan else sides
    width = 3 if fan else 4
    points = np.empty((count * stride, 3), dtype=np.float64)
    polygons = np.empty((count * sides, width), dtype=np.int64)
    for i in range(count):
        cx = cy = cz = 0.0
        for j in range(sides):
            v = vertices[faces[i, j]]
            cx += v[0]
            cy += v[1]
            cz += v[2]
        cx /= sides
        cy /= sides
        cz /= sides

        dx = dy = dz = 0.0
        distance = distances[i]
        if distance != 0.0:
            if len(normals):
                dx, dy, dz = normals[i, 0], normals[i, 1], normals[i, 2]
            else:
                origin = vertices[faces[i, 0]]
                for j in range(1, sides - 1):
                    a = vertices[faces[i, j]]
                    b = vertices[faces[i, j + 1]]
                    ax, ay, az = a[0]-origin[0], a[1]-origin[1], a[2]-origin[2]
                    bx, by, bz = b[0]-origin[0], b[1]-origin[1], b[2]-origin[2]
                    dx += ay*bz - az*by
                    dy += az*bx - ax*bz
                    dz += ax*by - ay*bx
                length = np.sqrt(dx*dx + dy*dy + dz*dz)
                if length > 0.0:
                    dx /= length
                    dy /= length
                    dz /= length
            dx *= distance
            dy *= distance
            dz *= distance

        start = i * stride
        if fan:
            points[start, 0] = cx + dx
            points[start, 1] = cy + dy
            points[start, 2] = cz + dz
        for j in range(sides):
            k = (j + 1) % sides
            row = i * sides + j
            polygons[row, 0] = faces[i, j]
            polygons[row, 1] = faces[i, k]
            if fan:
                polygons[row, 2] = len(vertices) + start
            else:
                v = vertices[faces[i, j]]
                rate = rates[i]
                points[start+j, 0] = cx + (v[0]-cx)*rate + dx
                points[start+j, 1] = cy + (v[1]-cy)*rate + dy
                points[start+j, 2] = cz + (v[2]-cz)*rate + dz
                polygons[row, 2] = len(vertices) + start + k
                polygons[row, 3] = len(vertices) + start + j
    return points, polygons


def center_group(vertices, faces, rates, distances, normals, index_offset=0, fan=False):
    """Normalize inputs and apply the offset from preceding polygon groups."""
    points, polygons = center_geometry(
        np.ascontiguousarray(vertices, dtype=np.float64),
        np.ascontiguousarray(faces, dtype=np.int64),
        np.ascontiguousarray(rates, dtype=np.float64),
        np.ascontiguousarray(distances, dtype=np.float64),
        np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3),
        fan)
    polygons[:, 2:] += index_offset
    return points, polygons
