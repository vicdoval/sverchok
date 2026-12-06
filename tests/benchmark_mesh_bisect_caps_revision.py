# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact same-runner comparison of the nested-cap triangulation revisions."""
import csv
import importlib.util
import statistics
import sys
import time
from unittest.mock import patch
import numpy as np
from test_mesh_bisect_nested_caps import torus
from test_mesh_bisect_numpy import V,F
from benchmark_mesh_bisect_revision import equal
import mesh_bisect_numpy as core
import mesh_bisect_caps as caps


def main():
    spec=importlib.util.spec_from_file_location('caps_baseline',sys.argv[1])
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    current=caps.triangulate_nested_loops
    shapes=[('hollow_cube',np.vstack((V,V*.4)),F+[[i+8 for i in reversed(r)] for r in F])]
    for n in (16,32,64,128):
        v,f=torus(n,max(8,n//2))
        shapes.append((f'torus_{n}',v,f))
    rows=[]
    for shape,v,f in shapes:
        for z in (0.,.137):
            for positive in (False,True):
                args=(v,f,(0,0,z),(0,0,1))
                kw=dict(clear_inner=positive,clear_outer=not positive,fill=True)
                def run(fn):
                    with patch.object(caps,'triangulate_nested_loops',fn):
                        return core.bisect_mesh(*args,**kw)
                equal(run(old.triangulate_nested_loops),run(current))
                def timed(fn):
                    start=time.perf_counter_ns()
                    r=run(fn);r.vertices.tolist(),r.edges.tolist(),r.faces
                    return (time.perf_counter_ns()-start)/1e6
                times=[[],[]]
                funcs=[old.triangulate_nested_loops,current]
                for i in range(5):
                    for j in (0,1) if i%2==0 else (1,0):
                        times[j].append(timed(funcs[j]))
                a,b=map(statistics.median,times)
                rows.append(dict(shape=shape,plane=z,positive=positive,previous_ms=a,current_ms=b,ratio=b/a))
                print(f'{shape} {z} {positive}: previous={a:.3f} current={b:.3f} ratio={b/a:.3f}',flush=True)
    with open(sys.argv[2],'w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    ratios=[r['ratio'] for r in rows]
    print(f'Nested caps revision: {len(rows)}/{len(rows)} exact; median current/previous {statistics.median(ratios):.3f}; faster {sum(x<1 for x in ratios)}/{len(ratios)}')


if __name__=='__main__':
    main()
