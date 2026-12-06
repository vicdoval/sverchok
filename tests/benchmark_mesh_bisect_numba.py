# SPDX-License-Identifier: GPL-3.0-or-later
"""Cold and warm timings for the isolated JIT experiment.

Run in a fresh process, before any JIT call. Compare complete Bisect calls
including input preparation and list conversion on the same runner.
"""
import csv
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np
from test_mesh_bisect_batch_fastpath import cube_grid, equal_result
from test_mesh_bisect_fill_fast import prisms
import mesh_bisect_numpy as core

IMPORT_START = time.perf_counter()
import bisect_numba_experiment as jit
IMPORT_MS = (time.perf_counter() - IMPORT_START) * 1000


def main():
    v,f = prisms(128,(4,))
    args = (v,f,(0,0,.13),(0,0,1))
    start = time.perf_counter()
    with patch.object(core,'_batch_clip_faces',jit.numba_batch_clip):
        result = core.bisect_mesh(*args)
    cold = (time.perf_counter()-start)*1000
    equal_result(unittest_proxy(),core.bisect_mesh(*args),result)
    print(f'Numba import: {IMPORT_MS:.1f} ms; first full cut including JIT: {cold:.1f} ms',flush=True)
    rows = []
    cases = []
    for n in (4,20,40,80):
        v,f = cube_grid(n)
        cases.append(('quads',n,v,f,(.3,.4,1)))
        tri = [[a,b,c] for a,b,c,d in f] + [[a,c,d] for a,b,c,d in f]
        cases.append(('triangles',n,v,tri,(.3,.4,1)))
    for n in (16,64,256,1024):
        for width in (4,8):
            v,f = prisms(n,(width,))
            cases.append((f'prisms{width}',n,v,f,(0,0,1)))
    for shape,size,v,f,normal in cases:
        args = (v,f,(0,0,.137),normal)
        for mode,kw in [('both',{}),('positive',{'clear_inner':True}),
                        ('fill',{'clear_inner':True,'fill':True})]:
            def run():
                r = core.bisect_mesh(*args,**kw)
                r.vertices.tolist(),r.edges.tolist(),r.faces
            def time_one(backend):
                with patch.object(core,'_batch_clip_faces',backend):
                    start = time.perf_counter_ns()
                    run()
                    return (time.perf_counter_ns()-start)/1e6
            expected=core.bisect_mesh(*args,**kw)
            with patch.object(core,'_batch_clip_faces',jit.numba_batch_clip):
                with patch.object(jit,'clip_strict_rings',wraps=jit.clip_strict_rings) as call:
                    actual=core.bisect_mesh(*args,**kw)
                    compiled=bool(call.call_count)
            equal_result(unittest_proxy(),expected,actual)
            old,new=[],[]
            for i in range(7):
                if i%2:
                    new.append(time_one(jit.numba_batch_clip))
                    old.append(time_one(jit.NUMPY_BATCH_CLIP))
                else:
                    old.append(time_one(jit.NUMPY_BATCH_CLIP))
                    new.append(time_one(jit.numba_batch_clip))
            a,b=statistics.median(old),statistics.median(new)
            rows.append(dict(shape=shape,size=size,faces=len(f),mode=mode,
                             jit_called=compiled,numpy_ms=a,numba_ms=b,ratio=b/a,
                             cold_ms=cold,import_ms=IMPORT_MS))
            print(f'{shape:12s} {size:4d} {mode:8s} NumPy={a:.3f} Numba={b:.3f} ratio={b/a:.3f} JIT={compiled}',flush=True)
    path=Path(sys.argv[1])
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    print(f'Exact comparisons: {len(rows)}/{len(rows)}')
    for label,group in [('all',rows),('JIT called',[r for r in rows if r['jit_called']]),
                        ('mixed n-gons',[r for r in rows if r['shape']=='prisms8'])]:
        if group:
            ratios=[r['ratio'] for r in group]
            print(f'{label}: median Numba/NumPy {statistics.median(ratios):.3f}; faster {sum(x<1 for x in ratios)}/{len(ratios)}')
    print(f'Compiled signatures: {len(jit.clip_strict_rings.nopython_signatures)}')


def unittest_proxy():
    import unittest
    return unittest.TestCase()


if __name__ == '__main__':
    main()
