# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure classification, contour extraction and all JIT experiments together."""
import csv
from pathlib import Path
import statistics
import sys
import time
from contextlib import ExitStack
from unittest.mock import patch

from test_mesh_bisect_batch_fastpath import cube_grid
from test_mesh_bisect_fill_fast import prisms
from benchmark_mesh_bisect_revision import equal
import mesh_bisect_numpy as core

start=time.perf_counter()
import bisect_numba_fill_experiment as jit
import bisect_numba_experiment as clip
import bisect_numba_topology_experiment as topo
IMPORT_MS=(time.perf_counter()-start)*1000

BASE=dict(_dense_face_flags=jit.ORIGINAL_FLAGS,
          _boundary_loops=jit.ORIGINAL_LOOPS,
          _batch_clip_faces=clip.NUMPY_BATCH_CLIP,
          _face_edges=topo.ORIGINAL_EDGES,
          _remap_face_indices=topo.ORIGINAL_REMAP)
BACKENDS={
    'numpy': BASE,
    'classification': dict(BASE,_dense_face_flags=jit.numba_face_flags),
    'contours': dict(BASE,_boundary_loops=jit.numba_boundary_loops),
    'combined': dict(BASE,_dense_face_flags=jit.numba_face_flags,
                     _boundary_loops=jit.numba_boundary_loops),
    'all_jit': dict(BASE,_dense_face_flags=jit.numba_face_flags,
                    _boundary_loops=jit.numba_boundary_loops,
                    _batch_clip_faces=clip.numba_batch_clip,
                    _face_edges=topo.numba_face_edges,
                    _remap_face_indices=topo.numpy_flat_remap),
}


def call(args,kw,name,loops=0):
    with ExitStack() as stack:
        for key,value in BACKENDS[name].items():
            stack.enter_context(patch.object(core,key,value))
        if not loops:
            return core.bisect_mesh(*args,**kw)
        start=time.perf_counter_ns()
        for _ in range(loops):
            r=core.bisect_mesh(*args,**kw)
            r.vertices.tolist(),r.edges.tolist(),r.faces
        return (time.perf_counter_ns()-start)/loops/1e6


def main():
    v,f=prisms(128,(4,8))
    args=(v,f,(0,0,.137),(0,0,1))
    kw=dict(clear_inner=True,fill=True)
    expected=call(args,kw,'numpy')
    for name in ('classification','contours','all_jit'):
        start=time.perf_counter()
        actual=call(args,kw,name)
        cold=(time.perf_counter()-start)*1000
        equal(expected,actual)
        print(f'First {name} full cut: {cold:.1f} ms',flush=True)
    print(f'Numba imports: {IMPORT_MS:.1f} ms',flush=True)
    cases=[]
    for n in (4,20,40):
        v,f=cube_grid(n)
        cases.append(('quads',n,v,f,(.3,.4,1)))
        tri=[[a,b,c] for a,b,c,d in f]+[[a,c,d] for a,b,c,d in f]
        cases.append(('triangles',n,v,tri,(.3,.4,1)))
    for n in (16,128,1024):
        for widths in ((4,),(8,),(4,8)):
            v,f=prisms(n,widths)
            cases.append(('prisms'+'_'.join(map(str,widths)),n,v,f,(0,0,1)))
    rows=[]
    names=list(BACKENDS)
    for shape,size,v,f,normal in cases:
        for mode,kw in (('both',{}),('positive',dict(clear_inner=True)),
                        ('fill',dict(clear_inner=True,fill=True)),
                        ('negative-fill',dict(clear_outer=True,fill=True))):
            args=(v,f,(0,0,.137),normal)
            expected=call(args,kw,'numpy')
            for name in names[1:]:
                equal(expected,call(args,kw,name))
            times={name:[] for name in names}
            loops=3 if len(f)<512 else 1
            for i in range(5):
                for name in names[i:]+names[:i]:
                    times[name].append(call(args,kw,name,loops))
            med={name:statistics.median(values) for name,values in times.items()}
            row=dict(shape=shape,size=size,faces=len(f),mode=mode)
            for name,value in med.items():
                row[name+'_ms']=value
                row[name+'_ratio']=value/med['numpy']
            rows.append(row)
            ratios=' '.join(f'{name}={row[name+"_ratio"]:.3f}' for name in names[1:])
            print(f'{shape:16s} {size:4d} {mode:13s} {ratios}',flush=True)
    path=Path(sys.argv[1]);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(f'Classification/Fill exact comparisons: {len(rows)} groups x {len(names)-1} candidates')
    for name in names[1:]:
        for label,group in [('all',rows),('fill',[r for r in rows if 'fill' in r['mode']]),
                            ('many_caps',[r for r in rows if 'fill' in r['mode'] and
                                          r['shape'].startswith('prisms') and r['size']>=128]),
                            ('large',[r for r in rows if r['faces']>=1000])]:
            ratios=[r[name+'_ratio'] for r in group]
            print(f'{name} {label}: median candidate/NumPy {statistics.median(ratios):.3f}; faster {sum(x<1 for x in ratios)}/{len(ratios)}')
    print(f'Compiled classification/contours signatures: {len(jit.classify_faces.nopython_signatures)}/{len(jit.walk_closed_loops.nopython_signatures)}')


if __name__=='__main__':
    main()
