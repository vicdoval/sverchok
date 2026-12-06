# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end Inset Special utility benchmark; run inside Blender or bpy Python."""
import csv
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
    fields = ['faces', 'mixed', 'fan', 'metadata', 'numpy_ms', 'numba_ms', 'speedup']
    with path.open('w', newline='') as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
    for n in ((1000, 10000, 100000) if opts.full else (1000, 10000)):
        for mixed in (False, True):
            vertices, faces = mesh(n, mixed)
            for fan in (False, True):
                rates = np.full(n, .6)
                if fan:
                    rates[::3] = 0.
                for metadata in (False, True):
                    args = (vertices, faces, rates, [.3], [False], [True], [], [])
                    kw = dict(zero_mode="FAN" if fan else "SKIP",
                              output_old_face_id=metadata, output_old_v_id=metadata,
                              output_pols_groups=metadata, output_new_verts_mask=metadata)
                    print(f'Case: {n} faces, mixed={mixed}, fan={fan}, metadata={metadata}', flush=True)
                    expected = inset_special_np(*args, **kw)
                    actual = inset_special_np(*args, use_numba=True, **kw)
                    np.testing.assert_allclose(actual[0], expected[0], atol=1e-10)
                    assert actual[1:] == expected[1:]
                    del expected, actual
                    times = {False: [], True: []}
                    for i in range(5 if opts.full else 3):
                        for backend in (bool(i%2), not bool(i%2)):
                            start = time.perf_counter()
                            out = inset_special_np(*args, use_numba=backend, **kw)
                            times[backend].append((time.perf_counter()-start)*1000)
                            del out
                    a, b = (statistics.median(times[k]) for k in (False, True))
                    row = dict(faces=n, mixed=mixed, fan=fan, metadata=metadata,
                               numpy_ms=round(a, 3), numba_ms=round(b, 3),
                               speedup=round(a/b, 3))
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
