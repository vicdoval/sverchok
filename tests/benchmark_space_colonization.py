# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone benchmark, not a CI test.

PYTHONPATH=utils/modules python tests/benchmark_space_colonization.py
Optionally pass --original /path/to/elfnor/snl_tree_generator.py to compare.
"""
import argparse
import ast
import statistics
import time
from pathlib import Path
import numpy as np
from space_colonization import SpaceColonization, numba_available, _scipy_tree


def original_class(path):
    # The original SNL imports Blender for materializing output matrices only.
    # Load the unchanged numerical functions/class without the SNL execution.
    tree = ast.parse(Path(path).read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.Import))]
    env = {}
    exec(compile(tree, path, 'exec'), env)
    return env['SCA']


def measure(make, repeats):
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        forest = make()
        forest.iterate()
        elapsed.append(time.perf_counter()-start)
    return forest, statistics.median(elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--sizes', nargs='+', type=int, default=[100, 500, 2000, 5000])
    args = parser.parse_args()
    old = original_class(args.original) if args.original else None
    modes = ['NUMPY']
    if _scipy_tree() is not None:
        modes.append('SCIPY')
    if numba_available():
        # First use includes JIT compilation or cache load; report separately.
        t = time.perf_counter()
        SpaceColonization([[1.,0.,0.]], backend='NUMBA', max_iterations=1).iterate()
        print(f"Numba first use: {(time.perf_counter()-t)*1000:.1f} ms")
        modes.append('NUMBA')
        if _scipy_tree() is not None:
            modes.append('NUMBA_SCIPY')
    print("attractors, vertices, backend, median_ms, equal_to_reference")
    for n in args.sizes:
        pts = np.random.default_rng(42).uniform([-1,-1,.3], [1,1,1.8], (n,3))
        opts = dict(max_iterations=60, branch_length=.08, kill_distance=.05,
                    influence_radius=.6, tropism=[0,0,.15])
        reference = None
        if old is not None:
            obj, elapsed = measure(lambda: old(endpoints=pts, NBP=60, d=.08,
                                   KILLDIST=.05, INFLUENCE=.6,
                                   TROPISM=[0,0,.15], max_time=1e6), args.repeats)
            reference = (obj.bpalln, [-1 if p is None else int(p) for p in obj.bpp])
            print(f"{n}, {len(reference[0])}, ORIGINAL, {elapsed*1000:.1f}, True", flush=True)
        for mode in modes:
            obj, elapsed = measure(lambda: SpaceColonization(pts, backend=mode, **opts), args.repeats)
            if reference is None:
                reference = obj.vertices(), obj.parents
            equal = (obj.parents == reference[1] and np.allclose(obj.vertices(), reference[0],
                                                                 rtol=0, atol=1e-10))
            print(f"{n}, {len(obj.parents)}, {obj.backend}, {elapsed*1000:.1f}, {equal}", flush=True)


if __name__ == '__main__':
    main()
