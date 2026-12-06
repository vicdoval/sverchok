# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired NumPy revision benchmark and exact differential geometry checks.

Run with a previous version of the core and an output CSV path.
Timings include default Sverchok list output, but not input generation.
"""
import csv
import importlib.util
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from test_mesh_bisect_batch_fastpath import cube_grid
from test_mesh_bisect_fill_fast import prisms
from mesh_bisect_numpy import bisect_mesh


def load_baseline(path):
    spec = importlib.util.spec_from_file_location('bisect_baseline', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.bisect_mesh


def cases():
    for n in (1, 2, 4, 8, 21, 40):
        v, quads = cube_grid(n)
        triangles = [[a, b, c] for a, b, c, d in quads] + [
            [a, c, d] for a, b, c, d in quads]
        for kind, faces in (('quads', quads), ('triangles', triangles)):
            yield f'{kind}_{n}', v, faces
    for n in (1, 4, 16, 128, 1024):
        for width in (4, 8):
            v, f = prisms(n, (width,))
            yield f'prisms_{width}_{n}', np.asarray(v), f


MODES = {
    'both': {},
    'positive': {'clear_inner': True},
    'negative': {'clear_outer': True},
    'fill': {'clear_inner': True, 'fill': True},
    'section': {'clear_inner': True, 'clear_outer': True},
    'miss_both': {},
    'miss_keep': {'clear_outer': True},
    'miss_keep_fill': {'clear_outer': True, 'fill': True},
    'miss_remove': {'clear_inner': True},
}


def equal(a, b):
    np.testing.assert_array_equal(a.vertices, b.vertices)
    np.testing.assert_array_equal(a.edges, b.edges)
    assert a.faces == b.faces


def timed(call, loops):
    start = time.perf_counter_ns()
    for _ in range(loops):
        r = call()
        r.vertices.tolist(), r.edges.tolist(), r.faces
    return (time.perf_counter_ns() - start) / loops / 1e6


def edge_cases(old):
    # Repeated-index rings, loose edges, isolated vertices, grazing planes,
    # section-only and on-plane caps (including Fill's wider tolerance).
    for z in (0., 0.000015, 1.):
        v = [[0, 0, z], [1, 0, z], [0, 1, z], [2, 2, z]]
        for f in ([[0, 0, 1, 2]], [[0, 1, 2]] * 128,
                  [[0, 0], [1, 2]], [], [[0, 1, 2]]):
            for ci, co in ((False, False), (True, False),
                           (False, True), (True, True)):
                for fill in (False, True):
                    args = (v, f, (0, 0, 0), (0, 0, 1))
                    kw = dict(clear_inner=ci, clear_outer=co, fill=fill)
                    equal(old(*args, **kw), bisect_mesh(*args, **kw))


def main():
    old = load_baseline(sys.argv[1])
    edge_cases(old)
    rows = []
    for shape, v, f in cases():
        for mode, kw in MODES.items():
            point = (0, 0, 10) if mode.startswith('miss') else (0, 0, .13)
            normal = (0, 0, 1) if shape.startswith('prisms') or mode.startswith('miss') else (.3, .4, 1.)
            args = (v, f, point, normal)
            a = lambda: old(*args, **kw)
            b = lambda: bisect_mesh(*args, **kw)
            equal(a(), b())
            # Batch timings for small meshes; alternate execution order.
            loops = 20 if len(f) < 64 else 3 if len(f) < 512 else 1
            prev, curr = [], []
            for i in range(9):
                if i % 2:
                    curr.append(timed(b, loops))
                    prev.append(timed(a, loops))
                else:
                    prev.append(timed(a, loops))
                    curr.append(timed(b, loops))
            p, c = statistics.median(prev), statistics.median(curr)
            group = 'miss' if mode.startswith('miss') else 'small' if len(f) < 64 else 'large'
            rows.append(dict(shape=shape, vertices=len(v), faces=len(f), mode=mode,
                             group=group, baseline_ms=p, current_ms=c, ratio=c/p))
            print(f'{shape:20s} {mode:15s} {p:9.3f} {c:9.3f} {c/p:7.3f}', flush=True)
    with open(sys.argv[2], 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Exact differential comparisons: {len(rows)}/{len(rows)} plus edge cases')
    for group in ('small', 'large', 'miss'):
        ratios = [r['ratio'] for r in rows if r['group'] == group]
        print(f'{group}: median current/baseline {statistics.median(ratios):.3f}; faster {sum(r < 1 for r in ratios)}/{len(ratios)}')


if __name__ == '__main__':
    main()
