# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone benchmark. PYTHONPATH=utils/modules python tests/benchmark_area_numpy.py"""
import argparse
from statistics import median
from time import perf_counter

import numpy as np
import area_kernel as ak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-faces', type=int, default=5_000_000)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--backend', choices=['all','auto','numpy','numba','numba_parallel'], default='all')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    available = ak.numba_available()
    if available:
        from numba import set_num_threads, get_num_threads, config
        set_num_threads(min(args.threads, config.NUMBA_NUM_THREADS))
        print('THREADS', get_num_threads(), flush=True)
    backends = ['numpy'] + (['numba','numba_parallel'] if available else []) + ['auto']
    if args.backend != 'all':
        if args.backend not in backends:
            raise RuntimeError('requested backend unavailable')
        backends = [args.backend]

    # Separate first invocation (including compilation/cache load).
    v = np.eye(3, dtype=np.float32)
    f = np.tile([[0,1,2]], (64,1)).astype(np.intp)
    for backend in backends:
        start = perf_counter()
        ak.dense_areas(v, f, backend, True)
        print('AREA_FIRST_CALL', backend, round((perf_counter()-start)*1000, 3), flush=True)

    for sides in (3,4):
        for size in (32,1024,4096,16384,65536,100000,1000000,5000000):
            if size > args.max_faces:
                continue
            # Reuse a moderately sized vertex pool and random face indices.
            rng = np.random.default_rng(45)
            v = rng.uniform(-1,1,size=(max(4,min(size*2,500000)),3)).astype(np.float32)
            f = rng.integers(0,len(v),size=(size,sides),dtype=np.intp)
            layouts = [('arrays',v,f)]
            if size <= 65536:
                vl, fl = v.tolist(), f.tolist()
                layouts += [('lists',vl,fl), ('array_vertices',v,fl), ('array_faces',vl,f)]
            for layout, verts, faces in layouts:
                expected = ak.dense_areas(verts, faces, 'numpy', True)
                for backend in backends:
                    for array_output in (True,False):
                        times = []
                        for iteration in range(args.repeat+1):
                            start = perf_counter()
                            result = ak.dense_areas(verts, faces, backend, array_output)
                            elapsed = (perf_counter()-start)*1000
                            if iteration:
                                times.append(elapsed)
                            np.testing.assert_allclose(result, expected, rtol=2e-6, atol=1e-7)
                            del result
                        print('AREA_BENCHMARK', sides, size, layout, backend,
                              'array' if array_output else 'list', round(median(times),4),
                              flush=True)


if __name__ == '__main__':
    main()
