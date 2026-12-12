# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_modular_core as core


@unittest.skipIf(core._edge_angles_parallel is None,'Numba unavailable')
class EdgeAngleParallelTests(unittest.TestCase):
    def test_order_and_benchmark(self):
        numba=core.numba
        original=numba.get_num_threads()
        if original<2:
            self.skipTest('Multiple threads unavailable')
        try:
            numba.set_num_threads(min(4,original))
            rng=np.random.default_rng(42)
            for n in (1024,10000,50000):
                verts=rng.normal(size=(n,3))
                verts[1]=verts[0]
                targets=rng.integers(0,n,size=4*n,dtype=np.intp)
                pairs=rng.integers(0,n,size=(len(targets),2),dtype=np.intp)
                targets[:5]=[0,0,1,1,0]
                pairs[:5]=[[1,2],[0,2],[0,2],[2,2],[1,1]]
                rest=rng.uniform(0,np.pi,len(targets))
                stiffness=rng.uniform(.01,.1,len(targets))
                start=perf_counter()
                offsets,order=core._edge_angle_adjacency(targets,n)
                setup=perf_counter()-start
                serial=np.full_like(verts,.125)
                parallel=serial.copy()
                def run_serial():
                    core._edge_angles_numba(verts,targets,pairs,rest,stiffness,serial)
                def run_parallel():
                    core._edge_angles_parallel(verts,pairs,rest,stiffness,offsets,order,parallel)
                run_serial();run_parallel()
                np.testing.assert_array_equal(serial,parallel)
                timings=[]
                for run,out in ((run_serial,serial),(run_parallel,parallel)):
                    samples=[]
                    for _ in range(7):
                        out.fill(.125)
                        t=perf_counter();run();samples.append(perf_counter()-t)
                    timings.append(float(np.median(samples)))
                print(f'PULGA edge angle parallel n={n} angles={len(targets)} threads={numba.get_num_threads()} setup={setup:.6f}s serial={timings[0]:.6f}s parallel={timings[1]:.6f}s speedup={timings[0]/timings[1]:.3f}x')
        finally:
            numba.set_num_threads(original)


    def test_force_dispatch_and_reuse(self):
        from sverchok.tests.pulga_springs_core_tests import system
        numba=core.numba
        original=numba.get_num_threads()
        if original<2:
            self.skipTest('Multiple threads unavailable')
        try:
            numba.set_num_threads(min(4,original))
            n=2048
            rng=np.random.default_rng(44)
            verts=rng.normal(size=(n,3))
            edges=np.asarray([(i,(i+d)%n) for i in range(n) for d in (1,2)])
            force=core.SvEdgesAngleForce(edges,[.001],[1.],True,use_numba=True)
            ps=system(verts,[force],use_numba=True)
            expected=np.full_like(verts,.125)
            core._edge_angles_numba(ps.verts,force.target_v,force.rel_idx,
                                   *force._angle_parameters,expected)
            for step in range(10):
                ps.force_resultant.fill(.125)
                force.add(ps)
                np.testing.assert_array_equal(ps.force_resultant,expected)
                if step<7:
                    self.assertIsNone(force._edge_adjacency)
                elif step==7:
                    self.assertTrue(force._edge_parallel_ready)
                    adjacency=force._edge_adjacency
                else:
                    self.assertIs(force._edge_adjacency,adjacency)
            numba.set_num_threads(1)
            ps.force_resultant.fill(.125)
            force.add(ps)
            np.testing.assert_array_equal(ps.force_resultant,expected)
        finally:
            numba.set_num_threads(original)
