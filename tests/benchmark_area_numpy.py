# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional standalone benchmark: blender -b --addons sverchok --python tests/benchmark_area_numpy.py."""
from statistics import median
from time import perf_counter
import numpy as np
from sverchok.utils.modules.polygon_utils import areas_from_polygons, areas_from_polygons_numpy


def main():
    for n in (1024, 16384, 65536):
        v = np.tile([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.5],[0.,1.,0.]],(n,1))
        f = np.arange(n*4,dtype=np.intp).reshape(-1,4)
        for layout,vertices,faces in (('lists',v.tolist(),f.tolist()),('numpy',v,f)):
            times = [[],[]]
            for i in range(7):
                for j in (range(2) if i%2 else reversed(range(2))):
                    fn = (areas_from_polygons,areas_from_polygons_numpy)[j]
                    start = perf_counter()
                    result = fn(vertices,faces)
                    elapsed = (perf_counter()-start)*1000
                    if i:
                        times[j].append(elapsed)
                    np.testing.assert_allclose(result,areas_from_polygons(v[:4].tolist(),[[0,1,2,3]])*n,rtol=2e-6)
            old,new = map(median,times)
            print('AREA_BENCHMARK',n,layout,round(old,3),round(new,3),round(old/new,2),flush=True)


if __name__ == '__main__':
    main()
