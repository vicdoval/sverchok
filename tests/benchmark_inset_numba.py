# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end Inset Special utility benchmark; run inside Blender or bpy Python."""
import csv
import gc
import argparse
import faulthandler
import os
import traceback
import statistics
import sys
import time
import unittest
from pathlib import Path

faulthandler.enable()
faulthandler.dump_traceback_later(60, repeat=True)
print('Importing NumPy', flush=True)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
print('Importing Sverchok and dependencies', flush=True)
from sverchok.dependencies import numba
from sverchok.utils.mesh.inset_faces import inset_special_np


def mesh(n, mixed):
    # Independent translated faces, with non-planar quads and mixed arities.
    template = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., .1],
                         [.4, 1.2, 0.], [0., 1., 0.]])
    points = np.tile(template, (n, 1))
    points[:, 0] += np.repeat(np.arange(n) % 512 * 2., 5)
    points[:, 1] += np.repeat(np.arange(n) // 512 * 2., 5)
    faces = [list(range(i*5, i*5 + (3+i%3 if mixed else 4))) for i in range(n)]
    return points, faces


def main():
    print('Imports finished; running regression tests', flush=True)
    if numba is None:
        raise RuntimeError("Numba must be available for this benchmark")
    print(f"Numba benchmark threads: {numba.get_num_threads()}", flush=True)
    import importlib.util
    spec = importlib.util.spec_from_file_location("inset_regressions", ROOT / "tests/inset_faces_tests.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(mod))
    if not result.wasSuccessful() or result.skipped:
        raise RuntimeError("Regression tests failed or skipped")
    argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", default="inset-results.csv")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--bpy-worker", action="store_true",
                        help="Exit the isolated CI worker without bpy interpreter teardown")
    opts = parser.parse_args(argv)
    path = Path(opts.csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['faces', 'mixed', 'mode', 'metadata', 'numpy_ms', 'numba_ms',
              'grouped_ms', 'speedup', 'packed_over_grouped', 'numba_array_ms', 'array_speedup', 'parallel_ms', 'parallel_array_ms',
              'parallel_speedup', 'parallel_array_speedup', 'numpy_full_array_ms', 'numpy_full_array_speedup', 'numba_full_array_ms', 'numba_full_array_speedup']
    with path.open('w', newline='') as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
    for n in ((1000, 10000, 100000) if opts.full else (1000, 10000)):
        for mixed in (False, True):
            vertices, faces = mesh(n, mixed)
            for mode in ('CENTER', 'FAN', 'SIDES', 'SIDES_PROP', 'MATRIX'):
                rates = np.full(n, .6 if mode in ('CENTER', 'FAN') else .1)
                if mode == 'FAN':
                    rates[::3] = 0.
                for metadata in (False, True):
                    matrices = [np.diag([.8, .7, 1., 1.])] if mode == 'MATRIX' else []
                    args = (vertices, faces, rates, [.3], [False], [True], [], matrices)
                    kw = dict(zero_mode="FAN" if mode == 'FAN' else "SKIP",
                              offset_mode='CENTER' if mode == 'FAN' else
                              'SIDES' if mode == 'SIDES_PROP' else mode,
                              proportional=mode == 'SIDES_PROP',
                              output_old_face_id=metadata, output_old_v_id=metadata,
                              output_pols_groups=metadata, output_new_verts_mask=metadata)
                    print(f'Case: {n} faces, mixed={mixed}, mode={mode}, metadata={metadata}', flush=True)
                    expected = inset_special_np(*args, **kw)
                    backends = [False, True]
                    if mode in ('CENTER', 'FAN'):
                        backends.append('grouped')
                    for backend in backends[1:]:
                        actual = inset_special_np(*args, use_numba=backend, **kw)
                        np.testing.assert_allclose(actual[0], expected[0], atol=1e-10)
                        assert actual[1:] == expected[1:]
                        del actual
                    array_result = inset_special_np(*args, use_numba=True,
                                                    output_numpy_vertices=True, **kw)
                    assert isinstance(array_result[0], np.ndarray)
                    np.testing.assert_allclose(array_result[0], expected[0], atol=1e-10)
                    assert array_result[1:] == expected[1:]
                    for backend in (False, True):
                        dense = inset_special_np(*args, use_numba=backend,
                                                 output_numpy_vertices=True,
                                                 output_numpy_polygons=True, **kw)
                        np.testing.assert_allclose(dense[0], expected[0], atol=1e-10)
                        for i in (1, 2, 3):
                            value = dense[i]
                            assert (value.tolist() if isinstance(value, np.ndarray) else value) == expected[i]
                        assert dense[4:] == expected[4:]
                        del dense
                    del expected, array_result
                    backends.extend(('numpy_full_array', 'numba_full_array'))
                    backends.extend(('array', 'parallel', 'parallel_array'))
                    for backend in ('parallel', 'parallel_array'):
                        actual = inset_special_np(*args, use_numba='parallel',
                                                  output_numpy_vertices=backend == 'parallel_array', **kw)
                        serial = inset_special_np(*args, use_numba=True,
                                                  output_numpy_vertices=backend == 'parallel_array', **kw)
                        np.testing.assert_array_equal(actual[0], serial[0])
                        assert actual[1:] == serial[1:]
                        del actual, serial
                    times = {key: [] for key in backends}
                    # Disable cyclic GC only during timings. The outputs are
                    # acyclic lists, and are released after each measurement.
                    gc.collect()
                    enabled = gc.isenabled()
                    gc.disable()
                    try:
                        for i in range(7 if opts.full else 5):
                            for backend in backends[i%len(backends):]+backends[:i%len(backends)]:
                                start = time.perf_counter()
                                out = inset_special_np(*args, use_numba=(True if backend in ('array', 'numba_full_array') else
                                                                  False if backend == 'numpy_full_array' else
                                                                  'parallel' if backend == 'parallel_array' else backend),
                                                       output_numpy_vertices=backend in ('array', 'parallel_array', 'numpy_full_array', 'numba_full_array'),
                                                       output_numpy_polygons=backend in ('numpy_full_array', 'numba_full_array'), **kw)
                                times[backend].append((time.perf_counter()-start)*1000)
                                del out
                    finally:
                        if enabled:
                            gc.enable()
                    a, b = (statistics.median(times[k]) for k in (False, True))
                    g = statistics.median(times['grouped']) if 'grouped' in times else None
                    arr = statistics.median(times['array'])
                    par = statistics.median(times['parallel'])
                    par_arr = statistics.median(times['parallel_array'])
                    np_full = statistics.median(times['numpy_full_array'])
                    nb_full = statistics.median(times['numba_full_array'])
                    row = dict(faces=n, mixed=mixed, mode=mode, metadata=metadata,
                               numpy_ms=round(a, 3), numba_ms=round(b, 3),
                               grouped_ms=round(g, 3) if g else '',
                               speedup=round(a/b, 3),
                               packed_over_grouped=round(b/g, 3) if g else '',
                               numba_array_ms=round(arr, 3), array_speedup=round(b/arr, 3),
                               parallel_ms=round(par, 3), parallel_array_ms=round(par_arr, 3),
                               parallel_speedup=round(b/par, 3),
                               parallel_array_speedup=round(arr/par_arr, 3),
                               numpy_full_array_ms=round(np_full, 3), numpy_full_array_speedup=round(a/np_full, 3),
                               numba_full_array_ms=round(nb_full, 3), numba_full_array_speedup=round(np_full/nb_full, 3))
                    with path.open('a', newline='') as f:
                        csv.DictWriter(f, fieldnames=fields).writerow(row)
                    print(row, flush=True)
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    if "--bpy-worker" in sys.argv:
        # bpy 4.5 as a Python wheel hangs during native interpreter teardown
        # after all tests and CSV writes have completed. This is a disposable
        # benchmark process, not the addon runtime. Preserve failure status.
        try:
            main()
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    else:
        main()
