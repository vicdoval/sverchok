# SPDX-License-Identifier: GPL-3.0-or-later
"""Stream G-code and collect only the requested preview geometry."""

from dataclasses import dataclass
from math import dist, isfinite, pi
from typing import NamedTuple


@dataclass(frozen=True)
class Settings:
    gcode_mode: str = 'CONT'
    scale_all: float = 1.0
    nozzle_section: str = 'SQUR'
    nozzle: float = 0.4
    filament: float = 1.75
    feed: int = 1000
    feed_horizontal: int = 2000
    feed_vertical: int = 500
    pull: float = 5.0
    push: float = 5.0
    dz: float = 2.0
    auto_sort: bool = True
    close_all: bool = False


class Preview(NamedTuple):
    info: str
    vertices: list
    printed: list
    travel: list


def _number(value, name, positive=False):
    value = float(value)
    if not isfinite(value) or value < 0 or (positive and value == 0):
        requirement = 'positive' if positive else 'non-negative'
        raise ValueError(f"{name} must be finite and {requirement}")
    return value


def _groups(data, depth):
    """Flatten extra object levels, keeping curves and parameter rows intact."""
    if isinstance(data, (str, bytes)):
        raise ValueError("Expected numeric G-code data, got text")
    if not hasattr(data, '__len__'):
        yield (data,)
        return
    if not len(data):
        yield data
        return
    first = data
    for _ in range(depth):
        if not hasattr(first, '__len__') or not len(first):
            break
        first = first[0]
    if not hasattr(first, '__len__'):
        yield data
    else:
        for group in data:
            yield from _groups(group, depth)


def _records(vertices, flow, height, sort):
    curves = list(_groups(vertices, 2))
    factors = list(_groups(flow, 1))
    layers = list(_groups(height, 1))
    for name, rows in (('Flow Mult', factors), ('Layer Height', layers)):
        if len(rows) not in (1, len(curves)):
            raise ValueError(f"{name}: expected one row or {len(curves)} rows, got {len(rows)}")

    records = []
    for i, curve in enumerate(curves):
        if not len(curve):
            continue
        factor = factors[0 if len(factors) == 1 else i]
        layer = layers[0 if len(layers) == 1 else i]
        for name, row in (('Flow Mult', factor), ('Layer Height', layer)):
            if len(row) not in (1, len(curve)):
                raise ValueError(f"{name}, curve {i}: expected 1 or {len(curve)} values, got {len(row)}")
        records.append((i, curve, factor, layer))
    if sort:
        records.sort(key=lambda row: sum(float(v[2]) for v in row[1]) / len(row[1]))
    return records


def generate(vertices, flow, height, settings, stream=None, *,
             want_vertices=True, want_printed=True, want_travel=True):
    """Use one scaled position for distances, G-code and preview edges."""
    retract = settings.gcode_mode == 'RETR'
    scale = _number(settings.scale_all, "Scale", positive=True)
    cylinder = pi * (_number(settings.filament, "Filament diameter", positive=True) / 2) ** 2
    nozzle = _number(settings.nozzle, "Nozzle")
    section = settings.nozzle_section
    feed = _number(settings.feed, "Print rate", positive=True)
    if retract:
        vertical = _number(settings.feed_vertical, "Z lift rate", positive=True)
        horizontal = _number(settings.feed_horizontal, "Travel rate", positive=True)
        hop = _number(settings.dz, "Z hop")
        pull = _number(settings.pull, "Retraction")
        push = _number(settings.push, "Preload")

    def extrusion_rate(multiplier, layer):
        if section == 'SQUR':
            area = layer * nozzle
        elif section == 'CRCL':
            area = pi * (layer / 2) ** 2
        else:
            area = layer * nozzle + pi * (layer / 2) ** 2
        return multiplier * (area / cylinder)

    records = _records(vertices, flow, height, retract and settings.auto_sort)
    if stream is not None and not records:
        raise ValueError("No vertices to export")
    write = stream.write if stream is not None else None
    points, printed, travel = [], [], []
    previous = None
    index = -1
    next_index = 0
    max_z = -float('inf')
    position_e = deposited = length = 0.0
    restore_feed = ''

    def travel_to(point, lift):
        nonlocal position_e, next_index, restore_feed
        position_e -= pull
        if write:
            write(f'G0 E{position_e:.4f}\n')
            write(f'G1 X{previous[0]:.4f} Y{previous[1]:.4f} Z{lift:.4f} F{vertical:.0f}\n')
            write(f'G1 X{point[0]:.4f} Y{point[1]:.4f} Z{lift:.4f} F{horizontal:.0f}\n')
            write(f'G1 X{point[0]:.4f} Y{point[1]:.4f} Z{point[2]:.4f} F{vertical:.0f}\n')
        position_e += push
        if write:
            write(f'G1 E{position_e:.4f}\n')
            restore_feed = f' F{feed:.0f}'
        if want_vertices:
            points.extend(((previous[0], previous[1], lift), (point[0], point[1], lift)))
        if want_travel:
            travel.extend(((next_index, index), (next_index + 1, next_index),
                           (next_index + 2, next_index + 1)))
        next_index += 2

    def extrude(point, target, rate, closing=False):
        nonlocal length, deposited, position_e, restore_feed
        distance = dist(previous, point)
        amount = distance * rate
        length += distance
        deposited += amount
        position_e += amount
        if not (isfinite(position_e) and isfinite(length)):
            raise ValueError(f"Non-finite motion at curve {i}")
        if write:
            write(f'G1 X{point[0]:.4f} Y{point[1]:.4f} Z{point[2]:.4f} E{position_e:.4f}{restore_feed}\n')
            restore_feed = ''
        if want_printed:
            printed.append([index, target] if closing else [target, index])

    for i, curve, factors, layers in records:
        single_flow = len(factors) == 1
        single_layer = len(layers) == 1
        flow_label = f"Flow Mult, curve {i}"
        layer_label = f"Layer Height, curve {i}"
        if single_flow:
            multiplier = _number(factors[0], flow_label)
        if single_layer:
            layer = _number(layers[0], layer_label)
        if single_flow and single_layer:
            rate = extrusion_rate(multiplier, layer)

        for j, (x, y, z) in enumerate(curve):
            point = (float(x) * scale, float(y) * scale, float(z) * scale)
            if not (isfinite(point[0]) and isfinite(point[1]) and isfinite(point[2])):
                raise ValueError(f"Non-finite coordinates at curve {i}, vertex {j}")
            if not single_flow:
                multiplier = _number(factors[j], flow_label)
            if not single_layer:
                layer = _number(layers[j], layer_label)
            if not (single_flow and single_layer):
                rate = extrusion_rate(multiplier, layer)

            if retract:
                max_z = max(max_z, point[2])
            if previous is None:
                if write:
                    write('G92 E0 \n')
                    write(f'G1 X{point[0]:.4f} Y{point[1]:.4f} Z{point[2]:.4f} F{feed:.0f}\n')
            elif retract and j == 0:
                travel_to(point, max_z + hop)
            else:
                extrude(point, next_index, rate)

            if want_vertices:
                points.append(point)
            previous, index = point, next_index
            next_index += 1
            if j == 0:
                first, first_index, first_rate = point, index, rate

        # A closing move reuses an existing point, without rewinding next_index.
        if retract and settings.close_all and previous != first:
            extrude(first, first_index, first_rate, closing=True)
            previous, index = first, first_index

    info = (f"Extruded Filament: {deposited:.2f}\n"
            f"Extruded Volume: {deposited * cylinder:.2f}\n"
            f"Printed Path: {length:.2f}")
    return Preview(info, points, printed, travel)
