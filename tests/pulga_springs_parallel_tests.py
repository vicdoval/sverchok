# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_modular_core as core


@unittest.skipIf(core._springs_parallel is None,'Numba unavailable')
class SpringsParallelTests(unittest.TestCase):
    def test_exact_parity_and_benchmark(self):
        rng=np.random.default_rng(42)
        numba=core.numba
        original=numba.get_num_threads()
        try:
            numba.set_num_threads(min(4,original))
            for n in (1024,10000,50000):
                verts=rng.normal(size=(n,3))
                verts[1]=verts[0]
                edges=rng.integers(0,n,size=(4*n,2))
                edges[:5]=[[0,1],[0,2],[0,2],[0,0],[-1,0]]
                first,second=edges.T
                rest=rng.uniform(.5,2.,len(edges))
                stiffness=rng.uniform(.01,.1,len(edges))
                limits=rest*.25
                start=perf_counter()
                offsets,incidences=core._spring_vertex_adjacency(first,second,n)
                setup=perf_counter()-start
                contributions=np.empty((len(edges),3))
                serial=np.full_like(verts,.125);parallel=serial.copy()
                for tension_only in (False,True):
                    for clamp in (False,True):
                        args=(verts,first,second,rest,stiffness,limits,clamp)
                        def run_serial():
                            core._accumulate_spring_forces_numba(*args,serial,contributions,tension_only)
                        def run_parallel():
                            core._springs_parallel(*args,tension_only,offsets,incidences,parallel,contributions)
                        serial.fill(.125);parallel.fill(.125)
                        run_serial();run_parallel()
                        np.testing.assert_array_equal(serial,parallel)
                        if not clamp:
                            continue
                        times=[]
                        for run,out in ((run_serial,serial),(run_parallel,parallel)):
                            samples=[]
                            for _ in range(5):
                                out.fill(.125)
                                t=perf_counter();run();samples.append(perf_counter()-t)
                            times.append(float(np.median(samples)))
                        print(f'PULGA springs parallel n={n} edges={len(edges)} tension_only={tension_only} threads={numba.get_num_threads()} setup={setup:.6f}s serial={times[0]:.6f}s parallel={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
        finally:
            numba.set_num_threads(original)


    def test_auto_parallel_after_reuse(self):
        from sverchok.tests.pulga_springs_core_tests import system
        numba=core.numba
        original=numba.get_num_threads()
        if original<2:
            self.skipTest('Multiple threads unavailable')
        try:
            numba.set_num_threads(min(4,original))
            rng=np.random.default_rng(43)
            verts=rng.normal(size=(1024,3))
            edges=rng.integers(0,len(verts),size=(4096,2))
            force=core.SvSpringsForce(edges,[.2],[1.],[.25],True,tension_only=True)
            ps=system(verts,[force])
            rest,stiffness,limits=force._numba_parameters
            reference=np.zeros_like(verts)
            contributions=np.empty((len(edges),3))
            for step in range(34):
                reference.fill(.125)
                ps.force_resultant.fill(.125)
                core._accumulate_spring_forces_numba(ps.verts,force._id0,force._id1,
                    rest,stiffness,limits,force.use_clamp,reference,contributions,True)
                force.add(ps)
                np.testing.assert_array_equal(ps.force_resultant,reference)
                if step<31:
                    self.assertIsNone(force._spring_adjacency)
                else:
                    self.assertTrue(force._parallel_ready)
                    if step==31:
                        adjacency=force._spring_adjacency
                    else:
                        self.assertIs(force._spring_adjacency,adjacency)
            numba.set_num_threads(1)
            ps.force_resultant.fill(.125)
            force.add(ps)
            np.testing.assert_array_equal(ps.force_resultant,reference)
        finally:
            numba.set_num_threads(original)
