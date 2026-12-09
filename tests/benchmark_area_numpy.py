# SPDX-License-Identifier: GPL-3.0-or-later
"""Run in Blender: blender -b --addons sverchok --python tests/benchmark_area_numpy.py."""
from statistics import median
from time import perf_counter

import numpy as np
from sverchok.utils.modules import polygon_utils as pu


def main():
    kernels = (pu._areas_from_polygons_legacy, pu.areas_from_polygons,
               pu.areas_from_polygons_numpy)
    for sides in (3, 4):
        for n in (1, 16, 32, 64, 1024, 16384, 65536):
            v = np.tile([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.5],
                         [0., 1., 0.]], (n, 1))
            f = np.arange(n * 4, dtype=np.intp).reshape(-1, 4)[:, :sides]
            vl, fl = v.tolist(), f.tolist()
            for layout, verts, faces in (
                    ('lists', vl, fl), ('arrays', v, f),
                    ('array_vertices', v, fl), ('array_faces', vl, f)):
                reference = kernels[0](verts, faces)
                times = [[], [], []]
                for i in range(7):
                    for j in ((0, 1, 2) if i % 2 else (2, 1, 0)):
                        start = perf_counter()
                        result = kernels[j](verts, faces)
                        elapsed = (perf_counter() - start) * 1000
                        if i:
                            times[j].append(elapsed)
                        np.testing.assert_allclose(result, reference,
                                                   rtol=2e-6, atol=1e-7)
                old, auto, forced = map(median, times)
                print('AREA_BENCHMARK', sides, n, layout,
                      round(old, 4), round(auto, 4), round(forced, 4),
                      round(old / auto, 2), round(old / forced, 2), flush=True)


if __name__ == '__main__':
    main()
