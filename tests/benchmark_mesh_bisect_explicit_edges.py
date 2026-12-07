# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare explicit topology preparation and full cuts against a revision."""
import csv
import statistics
import sys
import numpy as np
from benchmark_mesh_bisect_revision import load_baseline,cases,equal,timed
from test_mesh_bisect_split_topology import boundary
from mesh_bisect_numpy import bisect_mesh


def main():
    old=load_baseline(sys.argv[1])
    rows=[]
    for shape,v,f in cases():
        e=boundary(f)
        # Mix boundary, reversed duplicate and genuinely loose edges.
        v=np.vstack((v,[[5000,0,-1],[5000,0,1],[5000,1,1]]))
        n=len(v)-3
        e=e+[(b,a) for a,b in e[:5]]+[(n,n+1),(n+1,n+2)]
        for label,z,fill in (('cross',.13,False),('fill',.13,True),('miss',10.,True)):
            args=(v,f,(0,0,z),(0,0,1))
            kw=dict(edges=e,clear_outer=True,fill=fill)
            a=lambda: old(*args,**kw)
            b=lambda: bisect_mesh(*args,**kw)
            equal(a(),b())
            loops=10 if len(f)<64 else 2 if len(f)<512 else 1
            prev,curr=[],[]
            for i in range(6):
                if i%2:
                    curr.append(timed(b,loops));prev.append(timed(a,loops))
                else:
                    prev.append(timed(a,loops));curr.append(timed(b,loops))
            x,y=statistics.median(prev),statistics.median(curr)
            group='dense_large' if len(f)>=128 and len(set(map(len,f)))==1 else 'fallback'
            rows.append(dict(shape=shape,mode=label,group=group,old_ms=x,new_ms=y,ratio=y/x))
            print(f'{shape} {label} {group}: {x:.3f} {y:.3f} {y/x:.3f}',flush=True)
    with open(sys.argv[2],'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(f'Explicit topology exact: {len(rows)}/{len(rows)}')
    for group in ('dense_large','fallback'):
        ratios=[r['ratio'] for r in rows if r['group']==group]
        print(f'{group}: median current/previous {statistics.median(ratios):.3f}; faster {sum(r<1 for r in ratios)}/{len(ratios)}')


if __name__=='__main__':
    main()
