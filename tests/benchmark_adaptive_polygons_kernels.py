# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable Adaptive Polygons benchmark, without Blender.

Usage from a checkout:
  python tests/benchmark_adaptive_polygons_kernels.py --root . --threads 4
Measures interpolation, bounded group dispatch and vertex output conversion.
It does NOT measure BMesh, donor preparation, topology, sockets or Merge Doubles.
"""
import argparse
import gc
import json
import os
import platform
from pathlib import Path
import statistics
import sys
import time

import numpy as np

CASES = [(100,4), (10000,4), (10000,25), (10000,100), (1000,1024)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--json', type=Path)
    p.add_argument('--label', default='')
    p.add_argument('--quick', action='store_true')
    args = p.parse_args()
    if args.repeats < 1 or args.threads < 1:
        p.error('Positive repeats and threads required')
    sys.path.insert(0, str(args.root.resolve() / 'utils' / 'mesh'))
    from adaptive_polygons import map_patch, triangle_weights, quad_weights
    from adaptive_polygons_batch import map_patch_batch
    import numba
    from adaptive_polygons_numba import map_patch_batch_numba
    numba.set_num_threads(min(args.threads, numba.config.NUMBA_NUM_THREADS))
    rng = np.random.default_rng(42)
    rows = []
    compilation = []

    def timed(fn):
        samples = []
        for _ in range(args.repeats):
            gc.collect()
            t = time.perf_counter()
            result = fn()
            samples.append(time.perf_counter()-t)
            del result
        return statistics.median(samples)

    def case(count, donor_count, sides, normal_mode, group_count, output_numpy):
        donor = rng.uniform(-.5,.5,(donor_count,3))
        src = [[-.5,-.5,0],[.5,-.5,0],[0,.5,0]]
        weights = [triangle_weights(donor,src,width=.8+.05*i) if sides==3 else
                   quad_weights(donor,width=.8+.05*i) for i in range(group_count)]
        heights = donor[:,2].copy()
        corners = rng.normal(size=(count,sides,3))
        normals = rng.normal(size=corners.shape) if normal_mode != 'FACE' else None
        if normals is not None:
            normals[0] = 0
        face_normals = rng.normal(size=(count,3))
        scales = rng.uniform(.8,1.2,count)
        offsets = rng.uniform(-.1,.1,count)
        unit = normal_mode == 'SMOOTH'
        chunk = max(1,min(2048,262144//donor_count))
        # Mimic compatible groups in each bounded queue. Group indices are
        # precomputed: this is not a measurement of queue construction.
        groups = []
        for start in range(0,count,chunk):
            indices = np.arange(start,min(start+chunk,count))
            for i,w in enumerate(weights):
                ids = indices[indices%group_count==i]
                if len(ids):
                    groups.append((w,ids))

        def single():
            out=[]
            for i in range(count):
                a=map_patch(weights[i%group_count],corners[i],heights*scales[i]+offsets[i],
                            None if normals is None else normals[i],face_normals[i],unit)
                out.append(a if output_numpy else a.tolist())
            return out

        def batch(backend):
            out=[None]*count
            for w,ids in groups:
                n = None if normals is None else normals[ids]
                if len(ids)==1 and backend=='numpy_batch':
                    a=map_patch(w,corners[ids[0]],heights*scales[ids[0]]+offsets[ids[0]],
                                None if n is None else n[0],face_normals[ids[0]],unit)[None,:,:]
                elif backend=='numpy_batch':
                    a=map_patch_batch(w,corners[ids],heights,scales[ids],offsets[ids],n,face_normals[ids],unit)
                else:
                    a=map_patch_batch_numba(w,corners[ids],heights,scales[ids],offsets[ids],n,face_normals[ids],unit,
                                            parallel=backend=='numba_parallel' and len(ids)>1)
                for i,v in zip(ids,a):
                    out[i]=v if output_numpy else v.tolist()
            return out

        # Full geometry parity, outside timing, checked on every case.
        expected = np.asarray(single(), dtype=np.float64)
        if not np.isfinite(expected).all():
            raise AssertionError('Non-finite reference geometry')
        timings={'numpy_single':timed(single)}
        for backend in ('numpy_batch','numba_serial','numba_parallel'):
            t=time.perf_counter()
            actual=np.asarray(batch(backend),dtype=np.float64)
            first=time.perf_counter()-t
            np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
            del actual
            if not any(x['backend']==backend and x['normal_mode']==normal_mode for x in compilation):
                compilation.append({'backend':backend,'normal_mode':normal_mode,
                                    'first_call_with_output_array_conversion_seconds':first})
            timings[backend]=timed(lambda:batch(backend))
        row={'patches':count,'donor_vertices':donor_count,'generated_vertices':count*donor_count,
             'sides':sides,'normal_mode':normal_mode,'weight_groups':group_count,
             'output':'numpy' if output_numpy else 'lists','queue_flushes':(count+chunk-1)//chunk,
             'dispatch_groups':len(groups),'median_seconds':timings,'parity':True}
        rows.append(row)
        print(json.dumps(row),flush=True)

    for count,donor_count in (CASES[:3] if args.quick else CASES):
        case(count,donor_count,4,'SMOOTH',1,True)
    for count,donor_count in [(100,4),(10000,4),(10000,25)]:
        case(count,donor_count,3,'FACE',1,True)
        case(count,donor_count,4,'SMOOTH',8,True)
        case(count,donor_count,4,'SMOOTH',1,False)
    result={'label':args.label,'python':platform.python_version(),'numpy':np.__version__,
            'numba':numba.__version__,'threads':numba.get_num_threads(),
            'cpu_count':os.cpu_count(),'platform':platform.platform(),
            'repeats':args.repeats,'first_calls':compilation,'cases':rows,
            'scope':'Portable vertex geometry and output conversion, not full Blender node.'}
    if args.json:
        args.json.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
