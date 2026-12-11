# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-side Mesh Draw attribute preparation.

Mesh components are borrowed. Colours are prepared only for the chosen
domain, with explicit element counts rather than cyclic data matching.
"""
import numpy as np


DOMAIN_COMPONENT = {'VERTEX': 'vertices', 'EDGE': 'edges', 'FACE': 'faces'}


def element_count(mesh, domain):
    return 1 if domain == 'OBJECT' else len(getattr(mesh, DOMAIN_COMPONENT[domain]))


def object_groups(groups, count, label):
    """One group for all objects, or exactly one group per object."""
    if len(groups) == 1:
        return [groups[0]] * count
    if len(groups) == count:
        return groups
    raise ValueError(f'{label}: expected one group or {count} groups, got {len(groups)}')


def element_values(value, count, mode):
    if mode == 'COLOR':
        data = np.asarray(value, dtype=np.float32)
        if data.ndim == 1 and len(data) in (3, 4):
            data = data[None, :]
        if data.size == 0:
            data = np.empty((0, 4), dtype=np.float32)
        if data.ndim != 2 or data.shape[1] not in (3, 4):
            raise ValueError('Color data must contain RGB or RGBA rows')
        if not np.isfinite(data).all():
            raise ValueError('Color data must be finite')
        if data.shape[1] == 3:
            data = np.column_stack((data, np.ones(len(data), dtype=np.float32)))
        data = np.clip(data, 0, 1)
    else:
        data = np.asarray(value, dtype=np.float64)
        if data.ndim == 0:
            data = data.reshape(1)
        if data.ndim != 1:
            raise ValueError('Scalar and Boolean data must be one-dimensional per object')
        if mode == 'BOOLEAN':
            if not np.isin(data, (0, 1)).all():
                raise ValueError('Boolean data must contain True/False or 0/1')
            data = data.astype(bool)
    if len(data) == count:
        return data
    if len(data) == 1:
        return np.repeat(data, count, axis=0)
    raise ValueError(f'{mode.title()} data: expected 1 or {count} values, got {len(data)}')


def domain_colors(meshes, domain, mode, groups, masks=None, *,
                  low=(0.12, 0.3, 0.9, 1), high=(0.95, 0.2, 0.1, 1),
                  invalid=(0.7, 0.1, 0.7, 1), masked=(0.2, 0.2, 0.2, 1),
                  value_range=None):
    """Map data to RGBA without modifying the input or the source mesh.

    Auto range is global over finite, unmasked values. Constant ranges
    use the midpoint; NaN/Inf have a separate colour. A mask highlights
    false elements with the masked colour instead of deleting topology.
    """
    counts = [element_count(mesh, domain) for mesh in meshes]
    values = [element_values(g, n, mode) for g, n in
              zip(object_groups(groups, len(meshes), 'Data'), counts)]
    selected = ([np.ones(n, dtype=bool) for n in counts] if masks is None else
                [element_values(g, n, 'BOOLEAN') for g, n in
                 zip(object_groups(masks, len(meshes), 'Mask'), counts)])
    lo, hi = np.asarray(low, dtype=np.float32), np.asarray(high, dtype=np.float32)
    if mode == 'SCALAR':
        if value_range is None:
            ranges = []
            for v, m in zip(values, selected):
                valid = v[np.isfinite(v) & m]
                if len(valid):
                    ranges.append((valid.min(), valid.max()))
            minimum, maximum = ((min(a for a, _ in ranges), max(b for _, b in ranges))
                                if ranges else (0., 1.))
        else:
            minimum, maximum = map(float, value_range)
            if not np.isfinite([minimum, maximum]).all() or maximum < minimum:
                raise ValueError('Range must be finite with Min <= Max')
    output = []
    for v, m in zip(values, selected):
        if mode == 'SCALAR':
            finite = np.isfinite(v)
            t = np.full(len(v), 0.5, dtype=np.float64)
            if maximum != minimum:
                # Scale first to avoid overflow with extreme finite values.
                scale = max(abs(minimum), abs(maximum), np.finfo(float).tiny)
                t[finite] = np.clip((v[finite] / scale - minimum / scale) /
                                    (maximum / scale - minimum / scale), 0, 1)
            c = (lo + t[:, None] * (hi - lo)).astype(np.float32)
            c[~finite] = invalid
        elif mode == 'BOOLEAN':
            c = np.where(v[:, None], hi, lo).astype(np.float32)
        elif mode == 'COLOR':
            c = v.copy()
        else:
            raise ValueError(f'Unsupported display mode: {mode}')
        c[~m] = masked
        output.append(c)
    return output
