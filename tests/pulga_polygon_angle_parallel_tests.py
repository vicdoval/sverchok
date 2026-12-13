# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.tests.pulga_springs_core_tests import system


@unittest.skipIf(core._polygon_angles_parallel is None,'Numba unavailable')
class PolygonAngleParallelTests(unittest.TestCase):
    def test_grid_parity_and_benchmark(self):
        numba=core.numba
        original=numba.get_num_threads()
        if original<2:
            self.skipTest('Multiple threads unavailable')
        try:
            numba.set_num_threads(min(4,original))
            for side in (32,100,224):
                verts=np.array([(float(x),float(y),.1*np.sin(x+y))
                                for y in range(side+1) for x in range(side+1)])
                polys=np.array([(y*(side+1)+x,y*(side+1)+x+1,
                                 (y+1)*(side+1)+x+1,(y+1)*(side+1)+x)
                                for y in range(side) for x in range(side)])
                force=core.SvPolygonsAngleForce(polys,[.01],[1.],True)
                ps=system(verts,[force],use_numba=True)
                edges=force.valid_edges
                first,second=edges.T
                t=perf_counter()
                offsets,incidences=core._spring_vertex_adjacency(first,second,len(verts))
                setup=perf_counter()-t
                serial=np.full_like(verts,.125)
                parallel=serial.copy()
                args=(ps.verts,force.polygons,force.np_adjecent_faces)
                def run_serial():
                    core._polygon_angles_numba(*args,edges,*force._angle_parameters,serial)
                def run_parallel():
                    core._polygon_angles_parallel(*args,*force._angle_parameters,
                                                  offsets,incidences,parallel)
                run_serial();run_parallel()
                np.testing.assert_array_equal(serial,parallel)
                timings=[]
                for run,out in ((run_serial,serial),(run_parallel,parallel)):
                    samples=[]
                    for _ in range(7):
                        out.fill(.125)
                        t=perf_counter();run();samples.append(perf_counter()-t)
                    timings.append(float(np.median(samples)))
                print(f'PULGA polygon angle parallel faces={len(polys)} edges={len(edges)} setup={setup:.6f}s serial={timings[0]:.6f}s parallel={timings[1]:.6f}s speedup={timings[0]/timings[1]:.3f}x')
        finally:
            numba.set_num_threads(original)


    def test_force_dispatch_and_reuse(self):
        numba=core.numba
        original=numba.get_num_threads()
        if original<2:
            self.skipTest('Multiple threads unavailable')
        try:
            numba.set_num_threads(min(4,original))
            side=48
            verts=np.array([(float(x),float(y),.1*np.sin(x+y))
                            for y in range(side+1) for x in range(side+1)])
            polys=np.array([(y*(side+1)+x,y*(side+1)+x+1,
                             (y+1)*(side+1)+x+1,(y+1)*(side+1)+x)
                            for y in range(side) for x in range(side)])
            force=core.SvPolygonsAngleForce(polys,[.01],[1.],True,use_numba=True)
            ps=system(verts,[force],use_numba=True)
            expected=np.full_like(verts,.125)
            core._polygon_angles_numba(ps.verts,force.polygons,force.np_adjecent_faces,
                                      force.valid_edges,*force._angle_parameters,expected)
            for step in range(10):
                ps.force_resultant.fill(.125)
                force.add(ps)
                np.testing.assert_array_equal(ps.force_resultant,expected)
                if step<7:
                    self.assertIsNone(force._polygon_adjacency)
                elif step==7:
                    self.assertTrue(force._polygon_parallel_ready)
                    adjacency=force._polygon_adjacency
                else:
                    self.assertIs(force._polygon_adjacency,adjacency)
            numba.set_num_threads(1)
            ps.force_resultant.fill(.125)
            force.add(ps)
            np.testing.assert_array_equal(ps.force_resultant,expected)
        finally:
            numba.set_num_threads(original)
