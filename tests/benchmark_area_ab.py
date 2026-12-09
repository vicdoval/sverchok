# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare the candidate and a checked-out baseline within the same process.

Run with NUMBA_DISABLE_JIT=1 and --baseline pointing to baseline utils/modules.
This measures cold-policy NumPy/scalar paths without JIT or runner variance.
"""
import argparse
import importlib
import importlib.util
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import area_kernel as current


def load_baseline(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(
        'area_baseline', path / '__init__.py',
        submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return importlib.import_module('area_baseline.area_kernel')


def compare(label, v, f, old, new, repeats=7):
    results = [old(v, f), new(v, f)]
    np.testing.assert_allclose(results[0], results[1], rtol=3e-6, atol=2e-6)
    times = [[], []]
    for i in range(repeats+1):
        for j in ((0,1) if i%2 == 0 else (1,0)):
            start = perf_counter()
            result = (old,new)[j](v,f)
            elapsed = (perf_counter()-start)*1000
            if i:
                times[j].append(elapsed)
            del result
    a,b = map(median,times)
    print('AREA_AB',label,round(a,5),round(b,5),round(a/b,3),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',required=True)
    args = parser.parse_args()
    baseline = load_baseline(args.baseline)
    old, new = baseline.areas_from_polygons, current.areas_from_polygons
    rng = np.random.default_rng(42)
    for count in (1,8,16,32,64,128,1024,16384,65536):
        for reuse in ('shared','sparse'):
            nv = max(4,count//2) if reuse=='shared' else max(4,count*2)
            v = rng.random((nv,3),dtype=np.float32)
            tri = rng.integers(0,nv,(count,3),dtype=np.intp)
            quad = rng.integers(0,nv,(count,4),dtype=np.intp)
            for kind,f in (('tri',tri),('quad',quad),
                           ('mixed',[tri[i] if i%2 else quad[i] for i in range(count)])):
                fl = [p.tolist() for p in f]
                for layout,verts,faces in (('lists',v.tolist(),fl),('arrays',v,f),
                                          ('array_vertices',v,fl)):
                    compare(f'{kind} {count} {reuse} {layout}',verts,faces,old,new)
    # Different warped faces, rather than repeating the same polygon.
    for sides in (5,8,24):
        theta = np.arange(sides)*2*np.pi/sides
        for kind in ('planar','warped'):
            count = 1000
            radius = np.where(np.arange(sides)%2,.45,1.)
            points = np.empty((count,sides,3),dtype=np.float32)
            points[:,:,0] = radius*np.cos(theta)
            points[:,:,1] = radius*np.sin(theta)
            points[:,:,2] = 0 if kind=='planar' else rng.uniform(-.2,.2,(count,sides))
            v = points.reshape(-1,3)
            f = np.arange(count*sides).reshape(count,sides)
            compare(f'ngon_{kind} {count} {sides} arrays',v,f,old,new,3)


if __name__ == '__main__':
    main()
