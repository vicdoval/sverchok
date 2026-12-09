# SPDX-License-Identifier: GPL-3.0-or-later
"""Benchmark the full independent area API, not just dense kernels."""
from statistics import median
from time import perf_counter
import numpy as np
import area_kernel as ak


def main():
    rng = np.random.default_rng(42)
    for count in (1,8,16,32,64,128,1024,16384,65536):
        v = rng.random((count*2,3)).astype(np.float32)
        tri = rng.integers(0,len(v),size=(count,3),dtype=np.intp)
        quad = rng.integers(0,len(v),size=(count,4),dtype=np.intp)
        for kind,faces in (('tri',tri),('quad',quad),
                           ('mixed',[tri[i] if i%2 else quad[i] for i in range(count)])):
            fl = [f.tolist() for f in faces]
            for layout,verts,fs in (('lists',v.tolist(),fl),('arrays',v,faces),
                                   ('array_vertices',v,fl)):
                expected = ak.scalar_areas(verts,fs)
                for name,fn in (('scalar',ak.scalar_areas),('auto',ak.areas_from_polygons)):
                    times=[]
                    for i in range(4):
                        start=perf_counter()
                        result=fn(verts,fs)
                        elapsed=(perf_counter()-start)*1000
                        if i:
                            times.append(elapsed)
                        np.testing.assert_allclose(result,expected,rtol=3e-6,atol=2e-6)
                    print('AREA_GENERAL',kind,count,layout,name,round(median(times),4),flush=True)
    for sides in (5,8,32,128):
        angles=np.arange(sides)*2*np.pi/sides
        radii=np.where(np.arange(sides)%2,0.5,1.0)
        v=np.column_stack((radii*np.cos(angles),radii*np.sin(angles),np.zeros(sides)))
        faces=[list(range(sides))]*1000
        expected = ak.scalar_areas(v,faces)
        for layout,fs in (('lists',faces),('arrays',np.asarray(faces))):
            for name,fn in (('scalar',ak.scalar_areas),('auto',ak.areas_from_polygons)):
                times=[]
                for i in range(4):
                    start=perf_counter()
                    values=fn(v,fs)
                    elapsed=(perf_counter()-start)*1000
                    if i:
                        times.append(elapsed)
                    np.testing.assert_allclose(values,expected,rtol=2e-6,atol=1e-7)
                print('AREA_NGON',sides,len(faces),layout,name,round(median(times),4),flush=True)


if __name__ == '__main__':
    main()
