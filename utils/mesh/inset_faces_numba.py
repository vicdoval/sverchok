# SPDX-License-Identifier: GPL-3.0-or-later
"""Compiled per-face kernels for Inset Special (Center, Fan, Sides and Matrix).

The packed path preserves the established output ordering by sorting face IDs.
No Blender dependencies; the optional Numba import is only needed by this backend.
"""
import numpy as np
from numba import njit, prange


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


@njit(cache=True, inline='always')
def unit_xyz(x, y, z):
    length = np.sqrt(x*x+y*y+z*z)
    if length > 0.0:
        return x/length, y/length, z/length
    return x, y, z


@njit(cache=True, error_model='numpy', inline='always')
def side_offset(v, nxt, prev, cx, cy, cz, nx, ny, nz, rate,
                concave, perimeter):
    ax, ay, az = unit_xyz(nxt[0]-v[0], nxt[1]-v[1], nxt[2]-v[2])
    bx, by, bz = unit_xyz(prev[0]-v[0], prev[1]-v[1], prev[2]-v[2])
    x, y, z = unit_xyz(ax+bx, ay+by, az+bz)
    if concave and x == 0.0 and y == 0.0 and z == 0.0:
        # Match the existing NumPy fallback (unnormalized cross product).
        x, y, z = ny*az-nz*ay, nz*ax-nx*az, nx*ay-ny*ax
    dot = ax*x+ay*y+az*z
    if dot > 1.0:
        dot = 1.0
    elif dot < -1.0:
        dot = -1.0
    scale = rate/np.sqrt(1.0-dot*dot)
    x, y, z = x*scale, y*scale, z*scale
    if concave and (cx-v[0])*x+(cy-v[1])*y+(cz-v[2])*z < 0.0:
        x, y, z = -x, -y, -z
    return x*perimeter, y*perimeter, z*perimeter


def _packed_center_geometry(vertices, indices, offsets, order, rates, distances,
                           normals, make_inners, regular_count, sides_mode=False,
                           concave=True, proportional=False, matrices=None, old_vertex=False):
    """Single pass over sorted face IDs, with flat input and output buffers."""
    n = len(order)
    # Prefix sums must remain serial. Every subsequent face owns disjoint slices.
    v_offsets = np.empty(n + 1, dtype=np.int64)
    side_offsets = np.empty(n + 1, dtype=np.int64)
    inner_offsets = np.empty(n + 1, dtype=np.int64)
    v_offsets[0] = side_offsets[0] = inner_offsets[0] = 0
    for i in range(n):
        face = order[i]
        sides = offsets[face+1] - offsets[face]
        fan = i >= regular_count
        v_offsets[i+1] = v_offsets[i] + (1 if fan else sides)
        side_offsets[i+1] = side_offsets[i] + sides
        inner_offsets[i+1] = inner_offsets[i] + (sides if not fan and make_inners[face] else 0)
    regular_sides = side_offsets[regular_count]
    points = np.empty((v_offsets[-1], 3), dtype=np.float64)
    quads = np.empty((regular_sides, 4), dtype=np.int64)
    triangles = np.empty((side_offsets[-1]-regular_sides, 3), dtype=np.int64)
    inner = np.empty(inner_offsets[-1], dtype=np.int64)
    origins = np.empty(v_offsets[-1] if old_vertex else 0, dtype=np.int64)
    for i in prange(n):
        face = order[i]
        begin, end = offsets[face], offsets[face+1]
        sides = end-begin
        fan = i >= regular_count
        cx = cy = cz = 0.0
        for j in range(begin, end):
            v = vertices[indices[j]]
            cx += v[0]
            cy += v[1]
            cz += v[2]
        cx /= sides
        cy /= sides
        cz /= sides
        nx = ny = nz = 0.0
        distance = distances[face]
        if distance != 0.0 or (sides_mode and concave) or matrices is not None:
            if len(normals):
                nx, ny, nz = normals[face, 0], normals[face, 1], normals[face, 2]
            else:
                origin = vertices[indices[begin]]
                for j in range(begin+1, end-1):
                    a, b = vertices[indices[j]], vertices[indices[j+1]]
                    ax, ay, az = a[0]-origin[0], a[1]-origin[1], a[2]-origin[2]
                    bx, by, bz = b[0]-origin[0], b[1]-origin[1], b[2]-origin[2]
                    nx += ay*bz-az*by
                    ny += az*bx-ax*bz
                    nz += ax*by-ay*bx
                nx, ny, nz = unit_xyz(nx, ny, nz)
        dx, dy, dz = nx*distance, ny*distance, nz*distance
        perimeter = 1.0
        if sides_mode and proportional:
            perimeter = 0.0
            for j in range(sides):
                a = vertices[indices[begin+j]]
                b = vertices[indices[begin+(j+1)%sides]]
                ex, ey, ez = b[0]-a[0], b[1]-a[1], b[2]-a[2]
                perimeter += np.sqrt(ex*ex+ey*ey+ez*ez)
        # Initialize frame locals explicitly for the parallel compiler.
        ax = ay = az = bx = by = bz = 0.0
        aa = bb = nn = 1.0
        if matrices is not None:
            # Same (not necessarily unit) orthogonal basis as matrix_mode_inset.
            if nx == 0.0 and ny == 0.0:
                sign = 1.0 if nz > 0.0 else -1.0
                ax, ay, az = sign, 0.0, 0.0
                bx, by, bz = 0.0, sign, 0.0
                nx, ny, nz = 0.0, 0.0, sign
            else:
                ax, ay, az = -ny, nx, 0.0
                bx, by, bz = -nz*nx, -nz*ny, nx*nx+ny*ny
            aa = ax*ax+ay*ay+az*az
            bb = bx*bx+by*by+bz*bz
            nn = nx*nx+ny*ny+nz*nz
        start = v_offsets[i]
        base = len(vertices)+start
        if fan:
            if old_vertex:
                origins[start] = indices[begin]
            points[start, 0] = cx+dx
            points[start, 1] = cy+dy
            points[start, 2] = cz+dz
        for j in range(sides):
            k = (j+1) % sides
            row = side_offsets[i]+j
            if fan:
                row -= regular_sides
                triangles[row, 0] = indices[begin+j]
                triangles[row, 1] = indices[begin+k]
                triangles[row, 2] = base
            else:
                if old_vertex:
                    origins[start+j] = indices[begin+j]
                v = vertices[indices[begin+j]]
                rate = rates[face]
                if matrices is not None:
                    # F @ M @ inv(F) applied in local coordinates; preserve
                    # the legacy homogeneous transform without dividing by w.
                    px, py, pz = v[0]-cx, v[1]-cy, v[2]-cz
                    u = (px*ax+py*ay+pz*az)/aa
                    w = (px*bx+py*by+pz*bz)/bb
                    t = (px*nx+py*ny+pz*nz)/nn
                    m = matrices[face]
                    x = m[0,0]*u+m[0,1]*w+m[0,2]*t+m[0,3]
                    y = m[1,0]*u+m[1,1]*w+m[1,2]*t+m[1,3]
                    z = m[2,0]*u+m[2,1]*w+m[2,2]*t+m[2,3]
                    h = m[3,0]*u+m[3,1]*w+m[3,2]*t+m[3,3]
                    points[start+j, 0] = ax*x+bx*y+nx*z+cx*h
                    points[start+j, 1] = ay*x+by*y+ny*z+cy*h
                    points[start+j, 2] = az*x+bz*y+nz*z+cz*h
                elif sides_mode:
                    nxt = vertices[indices[begin+k]]
                    prev = vertices[indices[begin+(j-1)%sides]]
                    x, y, z = side_offset(v, nxt, prev, cx, cy, cz,
                                          nx, ny, nz, rate, concave, perimeter)
                    points[start+j, 0] = x+v[0]+dx
                    points[start+j, 1] = y+v[1]+dy
                    points[start+j, 2] = z+v[2]+dz
                else:
                    points[start+j, 0] = cx+(v[0]-cx)*rate+dx
                    points[start+j, 1] = cy+(v[1]-cy)*rate+dy
                    points[start+j, 2] = cz+(v[2]-cz)*rate+dz
                quads[row, 0] = indices[begin+j]
                quads[row, 1] = indices[begin+k]
                quads[row, 2] = base+k
                quads[row, 3] = base+j
                if make_inners[face]:
                    inner[inner_offsets[i]+j] = base+j
    return points, quads, triangles, inner, v_offsets, side_offsets, inner_offsets, origins


# prange behaves like range in the serial specialization. Compile the exact
# same algorithm twice; avoid sharing disk-cache entries across target options.
packed_center_geometry = njit(cache=True, error_model='numpy')(_packed_center_geometry)
packed_parallel_geometry = njit(parallel=True, error_model='numpy')(_packed_center_geometry)


def pack_faces(faces):
    """CSR connectivity; avoid object arrays and repeated polygon gathers."""
    from itertools import chain
    if isinstance(faces, np.ndarray) and faces.ndim == 2:
        n, sides = faces.shape
        offsets = np.arange(n+1, dtype=np.int64)*sides
        return np.ascontiguousarray(faces, dtype=np.int64).ravel(), offsets
    lengths = np.fromiter(map(len, faces), dtype=np.int64, count=len(faces))
    offsets = np.empty(len(faces)+1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    indices = np.fromiter(chain.from_iterable(faces), dtype=np.int64,
                          count=int(offsets[-1]))
    return indices, offsets


def polygon_blocks_output(blocks):
    """Dense int64 array if all nonempty blocks have the same arity.

    Keep ragged topology as ordinary polygon lists, never object arrays.
    Blocks retain legacy ordering; empty output retains the legacy [].
    """
    blocks = [block for block in blocks if len(block)]
    if not blocks:
        return []
    width = blocks[0].shape[1]
    if all(block.shape[1] == width for block in blocks):
        return np.concatenate(blocks, axis=0)
    return [face for block in blocks for face in block.tolist()]


def inset_center_packed(vertices, faces, rates, distances, ignores, make_inners,
                        normals, zero_mode, old_face, old_vertex, groups, new_mask,
                        sides_mode=False, concave=True, proportional=False, matrices=None,
                        output_numpy_vertices=False, parallel=False, output_numpy_polygons=False):
    """Produce the legacy eight outputs without materializing polygon groups.

    Inputs per face have already been repeat-matched. Ordering is stable by
    arity within regular faces and fans, then ignored faces in input order.
    """
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    indices, offsets = pack_faces(faces)
    lengths = np.diff(offsets)
    count = len(lengths)
    # Numba kernels use unchecked indexing; validate buffer dimensions at
    # the Python boundary, before entering either compiled specialization.
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError('Inset vertices must have shape (n, 3)')
    for name, values in (('rates', rates), ('distances', distances),
                         ('ignores', ignores), ('make_inners', make_inners)):
        if values.shape != (count,):
            raise ValueError(f'Inset {name} must have one value per face')
    if normals.shape not in ((0, 3), (count, 3)):
        raise ValueError('Inset normals must be empty or have shape (n, 3)')
    if matrices is not None and matrices.shape != (count, 4, 4):
        raise ValueError('Inset matrices must have shape (n, 4, 4)')
    if np.any(lengths < 3):
        raise ValueError("Inset requires faces with at least three corners")
    if len(indices) and (indices.min() < -len(vertices) or indices.max() >= len(vertices)):
        raise IndexError("Inset face vertex index out of bounds")
    if sides_mode or matrices is not None:
        # Zero is a valid side offset (e.g. pure extrusion), not Skip/Fan.
        regular = np.flatnonzero(~ignores)
        fan = np.empty(0, dtype=np.int64)
        ignored = np.flatnonzero(ignores)
    else:
        regular = np.flatnonzero(~ignores & (rates != 0))
        fan = np.flatnonzero(~ignores & (rates == 0)) if zero_mode == "FAN" else np.empty(0, dtype=np.int64)
        ignored = np.flatnonzero(ignores if zero_mode == "FAN" else ignores | (rates == 0))
    regular = regular[np.argsort(lengths[regular], kind="stable")]
    fan = fan[np.argsort(lengths[fan], kind="stable")]
    order = np.concatenate((regular, fan))
    n_regular = len(regular)
    kernel = packed_parallel_geometry if parallel else packed_center_geometry
    points, quads, triangles, inner, vo, so, io, origins = kernel(
        vertices, indices, offsets, order, rates, distances, normals, make_inners,
        n_regular, sides_mode, concave, proportional, matrices, old_vertex)
    if output_numpy_vertices:
        new_vertices = np.concatenate((vertices, points), axis=0)
    else:
        new_vertices = vertices.tolist()
        new_vertices.extend(points.tolist())
    new_faces, new_insets, vertex_ids, face_ids, pol_groups = [], [], [], [], []
    face_blocks, inset_blocks = [], []
    if old_vertex:
        vertex_ids = list(range(len(vertices)))
        vertex_ids.extend(origins.tolist())
    # Convert fixed-width output slices to lists in bulk. No regrouping
    # or copying the input polygons; only boundaries for legacy face order.
    arities = lengths[order]
    breaks = np.flatnonzero(arities[1:] != arities[:-1])+1
    boundaries = np.unique(np.concatenate(([0, n_regular, len(order)], breaks)))
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if a == b:
            continue
        sides = int(arities[a])
        ids = order[a:b]
        if a < n_regular:
            side_faces = quads[so[a]:so[b]]
            inset_faces = inner[io[a]:io[b]].reshape(-1, sides)
            if output_numpy_polygons:
                face_blocks.extend((side_faces, inset_faces))
                inset_blocks.append(inset_faces)
            else:
                new_faces.extend(side_faces.tolist())
                inset_list = inset_faces.tolist()
                new_faces.extend(inset_list)
                new_insets.extend(inset_list)
            if old_face:
                face_ids.extend(np.repeat(ids, sides).tolist())
                face_ids.extend(ids[make_inners[ids]].tolist())
            if groups:
                pol_groups.extend([1]*len(side_faces))
                pol_groups.extend([2]*len(inset_faces))
        else:
            start = so[n_regular]
            fan_faces = triangles[so[a]-start:so[b]-start]
            if output_numpy_polygons:
                face_blocks.append(fan_faces)
            else:
                new_faces.extend(fan_faces.tolist())
            if old_face:
                # Historical Fan metadata is nested, unlike regular faces.
                face_ids.extend(np.repeat(ids[:, None], sides, axis=1).tolist())
            if groups:
                pol_groups.extend([1]*len(fan_faces))
    if output_numpy_polygons:
        new_faces = polygon_blocks_output(face_blocks)
        new_insets = polygon_blocks_output(inset_blocks)
        if len(ignored) and np.all(lengths[ignored] == lengths[ignored[0]]):
            width = int(lengths[ignored[0]])
            new_ignores = indices[offsets[ignored, None] + np.arange(width)]
        else:
            new_ignores = [list(faces[i]) for i in ignored]
        if len(new_ignores):
            if not len(new_faces):
                new_faces = new_ignores.copy()
            elif (isinstance(new_faces, np.ndarray) and isinstance(new_ignores, np.ndarray)
                  and new_faces.shape[1] == new_ignores.shape[1]):
                new_faces = np.concatenate((new_faces, new_ignores), axis=0)
            else:
                if isinstance(new_faces, np.ndarray):
                    new_faces = new_faces.tolist()
                new_faces.extend(new_ignores.tolist() if isinstance(new_ignores, np.ndarray) else new_ignores)
    else:
        new_ignores = [list(faces[i]) for i in ignored]
        new_faces.extend(new_ignores)
    if old_face:
        face_ids.extend(ignored.tolist())
    # Preserve the legacy ignored-face group markers even when not requested.
    pol_groups.extend([0]*len(ignored))
    mask = [0]*len(vertices)+[1]*len(points) if new_mask else []
    return (new_vertices, new_faces, new_ignores, new_insets, vertex_ids,
            face_ids, pol_groups, mask)
