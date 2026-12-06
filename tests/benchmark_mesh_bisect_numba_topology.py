# SPDX-License-Identifier: GPL-3.0-or-later
"""Same-runner full Bisect timings: isolate topology, remap and their combination."""
import csv
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch
import numpy as np
from test_mesh_bisect_batch_fastpath import cube_grid
from test_mesh_bisect_fill_fast import prisms
from benchmark_mesh_bisect_revision import equal
import mesh_bisect_numpy as core

start=time.perf_counter()
import bisect_numba_topology_experiment as jit
IMPORT_MS=(time.perf_counter()-start)*1000

BACKENDS = {
    'numpy': (jit.ORIGINAL_EDGES,jit.ORIGINAL_REMAP),
    'topology_jit': (jit.numba_face_edges,jit.ORIGINAL_REMAP),
    'remap_jit': (jit.ORIGINAL_EDGES,jit.numba_flat_remap),
    'remap_numpy': (jit.ORIGINAL_EDGES,jit.numpy_flat_remap),
    'combined_jit': (jit.numba_face_edges,jit.numba_flat_remap),
    'topology_jit_remap_numpy': (jit.numba_face_edges,jit.numpy_flat_remap),
}


def call(args,kw,backend):
    e,r=BACKENDS[backend]
    with patch.object(core,'_face_edges',e),patch.object(core,'_remap_face_indices',r):
        return core.bisect_mesh(*args,**kw)


def timed(args,kw,backend,loops):
    e,r=BACKENDS[backend]
    with patch.object(core,'_face_edges',e),patch.object(core,'_remap_face_indices',r):
        start=time.perf_counter_ns()
        for _ in range(loops):
            result=core.bisect_mesh(*args,**kw)
            result.vertices.tolist(),result.edges.tolist(),result.faces
        return (time.perf_counter_ns()-start)/loops/1e6


def main():
    v,f=prisms(128,(4,))
    args=(v,f,(0,0,.137),(0,0,1))
    kw={'clear_inner':True}
    expected=call(args,kw,'numpy')
    cold={}
    for backend in ('topology_jit','remap_jit'):
        start=time.perf_counter()
        actual=call(args,kw,backend)
        cold[backend]=(time.perf_counter()-start)*1000
        equal(expected,actual)
    print(f'Numba import: {IMPORT_MS:.1f} ms; first topology cut: {cold["topology_jit"]:.1f} ms; first remap cut: {cold["remap_jit"]:.1f} ms',flush=True)
    cases=[]
    for n in (4,20,40,80):
        v,f=cube_grid(n)
        cases.append(('quads',n,v,f,(.3,.4,1)))
        tri=[[a,b,c] for a,b,c,d in f]+[[a,c,d] for a,b,c,d in f]
        cases.append(('triangles',n,v,tri,(.3,.4,1)))
    for n in (16,128,1024):
        for width in (4,8):
            v,f=prisms(n,(width,))
            cases.append((f'prisms{width}',n,v,f,(0,0,1)))
    rows=[]
    for shape,size,v,f,normal in cases:
        for mode,point,kw in (
            ('both',(0,0,.137),{}),
            ('positive',(0,0,.137),{'clear_inner':True}),
            ('fill',(0,0,.137),{'clear_inner':True,'fill':True}),
            ('miss',(0,0,10),{})):
            args=(v,f,point,normal if mode!='miss' else (0,0,1))
            expected=call(args,kw,'numpy')
            for backend in BACKENDS:
                equal(expected,call(args,kw,backend))
            times={name:[] for name in BACKENDS}
            names=list(BACKENDS)
            loops=3 if len(f)<512 else 1
            for i in range(6):
                for name in names[i:]+names[:i]:
                    times[name].append(timed(args,kw,name,loops))
            medians={name:statistics.median(values) for name,values in times.items()}
            row=dict(shape=shape,size=size,faces=len(f),mode=mode)
            for name,value in medians.items():
                row[name+'_ms']=value
                row[name+'_ratio']=value/medians['numpy']
            rows.append(row)
            ratios=' '.join(f'{name}={row[name+"_ratio"]:.3f}' for name in names[1:])
            print(f'{shape:12s} {size:4d} {mode:8s} {ratios}',flush=True)
    path=Path(sys.argv[1]);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(f'Topology/remap exact comparisons: {len(rows)} groups x {len(BACKENDS)-1} candidates')
    for name in list(BACKENDS)[1:]:
        for label,group in [('all',rows),('large',[r for r in rows if r['faces']>=1000]),
                            ('removal',[r for r in rows if r['mode'] in ('positive','fill')]),
                            ('miss',[r for r in rows if r['mode']=='miss'])]:
            ratios=[r[name+'_ratio'] for r in group]
            print(f'{name} {label}: median candidate/NumPy {statistics.median(ratios):.3f}; faster {sum(x<1 for x in ratios)}/{len(ratios)}')
    print(f'Compiled topology/remap signatures: {len(jit.packed_edge_keys.nopython_signatures)}/{len(jit.gather_remap.nopython_signatures)}')


if __name__=='__main__':
    main()
