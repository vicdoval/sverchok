# SPDX-License-Identifier: GPL-3.0-or-later
"""Large-mesh scaling of the packed inset kernel and Python output adapter.

No bpy dependency. Kernel tests use prepared CSR data, while adapter tests
include sorting, packing and the actual list/array output generation.
"""
import argparse
import csv
import gc
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import numba

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'utils' / 'mesh'))
from inset_faces_numba import (pack_faces, packed_center_geometry,
                              packed_parallel_geometry, inset_center_packed)


def mesh(n, mixed):
    # Shared vertices in a planar strip/grid, alternating triangles and
    # quads in the mixed case. Unlike isolated faces this exercises reuse.
    width = 1000
    height = (n + width - 1) // width
    ids = np.arange((height+1)*(width+1), dtype=np.int64)
    verts = np.empty((len(ids), 3), dtype=np.float64)
    verts[:, 0] = ids % (width+1)
    verts[:, 1] = ids // (width+1)
    verts[:, 2] = .15*np.sin(verts[:, 0]*.1)*np.cos(verts[:, 1]*.1)
    i = np.arange(n, dtype=np.int64)
    a = i + i//width
    quads = np.column_stack((a, a+1, a+width+2, a+width+1))
    if not mixed:
        return verts, quads
    return [verts, [p[:3] if j%2 else p for j, p in enumerate(quads.tolist())]]


def parameters(n, mode):
    rates = np.full(n, .6 if mode in ('CENTER', 'FAN') else .1)
    if mode == 'FAN':
        rates[::3] = 0.
    distances = np.full(n, .2)
    normals = np.empty((0, 3), dtype=float)
    inners = np.ones(n, dtype=bool)
    matrices = (np.broadcast_to(np.diag([.8, .7, 1., 1.]), (n, 4, 4)).copy()
                if mode == 'MATRIX' else None)
    if matrices is not None:
        distances.fill(0.)
    return rates, distances, normals, inners, matrices


def check_equal(a, b):
    for x, y in zip(a, b):
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y)
        else:
            assert x == y


def measure(calls, repeats):
    times = {key: [] for key in calls}
    keys = list(calls)
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(repeats):
            k = i % len(keys)
            for key in keys[k:]+keys[:k]:
                run, threads = calls[key]
                if threads:
                    numba.set_num_threads(threads)
                start = time.perf_counter()
                out = run()
                times[key].append((time.perf_counter()-start)*1000)
                del out
    finally:
        if enabled:
            gc.enable()
    return {key: statistics.median(values) for key, values in times.items()}


def emit(writer, stream, stage, n, mixed, mode, output, times):
    base = times['serial']
    for key, ms in times.items():
        row = dict(stage=stage, faces=n, mixed=mixed, mode=mode, output=output,
                   backend=key, ms=round(ms, 3), speedup=round(base/ms, 3))
        writer.writerow(row)
        print(row, flush=True)
    stream.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('--max-faces', type=int, default=1000000)
    opts = parser.parse_args()
    opts.csv.parent.mkdir(parents=True, exist_ok=True)
    threads = [t for t in (1, 2, 4) if t <= numba.config.NUMBA_NUM_THREADS]
    previous = numba.get_num_threads()
    print(f'Numba threads tested: {threads}', flush=True)
    try:
        with opts.csv.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['stage', 'faces', 'mixed',
                                    'mode', 'output', 'backend', 'ms', 'speedup'])
            writer.writeheader()
            for n in (1000, 10000, 100000, 1000000):
                if n > opts.max_faces:
                    continue
                # Avoid creating a million Python face lists for kernel-only cases.
                for mixed in ((False, True) if n <= 100000 else (False,)):
                    verts, faces = mesh(n, mixed)
                    indices, offsets = pack_faces(faces)
                    lengths = np.diff(offsets)
                    for mode in ('CENTER', 'FAN', 'SIDES', 'SIDES_PROP', 'MATRIX'):
                        rates, distances, normals, inners, matrices = parameters(n, mode)
                        regular = np.flatnonzero(rates != 0)
                        fans = np.flatnonzero(rates == 0)
                        regular = regular[np.argsort(lengths[regular], kind='stable')]
                        fans = fans[np.argsort(lengths[fans], kind='stable')]
                        order = np.concatenate((regular, fans))
                        args = (verts, indices, offsets, order, rates, distances, normals,
                                inners, len(regular), mode.startswith('SIDES'), True,
                                mode == 'SIDES_PROP', matrices, True)
                        serial = lambda: packed_center_geometry(*args)
                        parallel = lambda: packed_parallel_geometry(*args)
                        expected = serial()
                        for t in threads:
                            numba.set_num_threads(t)
                            actual = parallel()
                            check_equal(expected, actual)
                            del actual
                        del expected
                        calls = {'serial': (serial, None)}
                        calls.update({f'parallel_{t}': (parallel, t) for t in threads})
                        emit(writer, stream, 'kernel', n, mixed, mode, 'buffers',
                             measure(calls, 5))
                        # The 1M case intentionally stays in buffers. Full
                        # Python polygon lists are expensive in runner memory.
                        if n != 100000:
                            continue
                        for output in ('list', 'array', 'full_array'):
                            array = output != 'list'
                            def adapter(par):
                                return inset_center_packed(
                                    verts, faces, rates, distances, np.zeros(n, dtype=bool),
                                    inners, normals, 'FAN' if mode == 'FAN' else 'SKIP',
                                    True, True, True, True,
                                    sides_mode=mode.startswith('SIDES'),
                                    proportional=mode == 'SIDES_PROP', matrices=matrices,
                                    output_numpy_vertices=array, parallel=par,
                                    output_numpy_polygons=output == 'full_array')
                            expected = adapter(False)
                            numba.set_num_threads(threads[-1])
                            actual = adapter(True)
                            check_equal(expected, actual)
                            del actual, expected
                            calls = {'serial': (lambda: adapter(False), None)}
                            calls.update({f'parallel_{t}': (lambda: adapter(True), t)
                                          for t in threads})
                            emit(writer, stream, 'adapter', n, mixed, mode,
                                 output, measure(calls, 3))
    finally:
        numba.set_num_threads(previous)


if __name__ == '__main__':
    main()
