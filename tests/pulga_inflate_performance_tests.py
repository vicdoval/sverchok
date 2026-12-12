# SPDX-License-Identifier: GPL-3.0-or-later
import os
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.tests.pulga_springs_core_tests import system


class InflatePerformanceTests(unittest.TestCase):
    def compare(self,vertices,polygons,magnitude):
        results=[]
        for jit in (False,True):
            force=core.SvInflateForce(polygons,magnitude,use_numba=jit)
            ps=system(vertices.copy(),[force])
            ps.force_resultant.fill(.25)
            for _ in range(3):
                force.add(ps)
            if jit and os.environ.get('PULGA_REQUIRE_NUMBA')=='1':
                self.assertTrue(force._numba_ready)
                self.assertIsNone(force.pols)
            results.append(ps.force_resultant.copy())
        np.testing.assert_allclose(*results,atol=2e-7,rtol=2e-7,equal_nan=True)

    def test_inflate_mixed_and_regular(self):
        vertices=np.array([[0.,0.,0.],[1.,0.,.1],[2.,1.,.2],
                           [1.,2.,.1],[0.,1.,0.],[2.,2.,.3]])
        for polygons in ([[0,1,2],[2,3,4]], [[0,1,2,4],[1,2,5,3]],
                         [[0,1,2],[0,2,3,4],[0,1,2,5,3,4]]):
            for magnitude in ([1.],[-2.],[0.],[.2,.7,1.3],
                              np.arange(1,len(polygons)+1)[:,None]*.2):
                self.compare(vertices,polygons,magnitude)

    def test_legacy_magnitude_convention(self):
        vertices=np.array([[0.,0.,0.],[2.,0.,0.],[0.,1.,0.]])
        for magnitude in (-2.,0.,1.,2.):
            for jit in (False,True):
                force=core.SvInflateForce([[0,1,2]],[magnitude],use_numba=jit)
                ps=system(vertices.copy(),[force])
                force.add(ps)
                np.testing.assert_allclose(ps.force_resultant,
                    np.tile([0.,0.,magnitude*abs(magnitude)],(3,1)),atol=1e-14)

    def test_empty_topology(self):
        force=core.SvInflateForce([],[1.])
        ps=system([[0.,0.,0.]],[force])
        force.add(ps)
        np.testing.assert_array_equal(ps.force_resultant,0.)

    @unittest.skipUnless(core.HAS_NUMBA_INFLATE,'Numba unavailable')
    def test_benchmark(self):
        rng=np.random.default_rng(42)
        for n in (16,64,128):
            verts=np.array([[x,y,.1*rng.normal()] for y in range(n+1) for x in range(n+1)])
            polys=[[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
                   for y in range(n) for x in range(n)]
            times=[]
            for jit in (False,True):
                force=core.SvInflateForce(polys,[.2],use_numba=jit)
                ps=system(verts.copy(),[force])
                force.add(ps)
                if jit: self.assertTrue(force._numba_ready)
                samples=[]
                for _ in range(5):
                    ps.force_resultant.fill(0.)
                    t=perf_counter();force.add(ps);samples.append(perf_counter()-t)
                times.append(float(np.median(samples)))
            print(f'PULGA inflate faces={len(polys)} numpy={times[0]:.6f}s numba={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')


    @unittest.skipUnless(core.HAS_NUMBA_INFLATE,'Numba unavailable')
    def test_parallel_inflate_order_and_benchmark(self):
        rng=np.random.default_rng(44)
        numba=core.numba
        original=numba.get_num_threads()
        try:
            numba.set_num_threads(min(4,original))
            for n in (16,64,128,256):
                vertices=np.array([[x,y,.1*rng.normal()] for y in range(n+1) for x in range(n+1)])
                polys=[[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
                       for y in range(n) for x in range(n)]
                # Exercise mixed polygon sizes and repeated vertices.
                polys[0]=polys[0][:3]
                polys[1]=polys[1]+[polys[1][0]]
                polys[2][-1]=-1
                force=core.SvInflateForce(polys,[.2],use_numba=True)
                ps=system(vertices,[force])
                offsets,faces=core._inflate_vertex_adjacency(force.targets,force.face_ids,len(vertices))
                args=(vertices,force.corners,force.offsets,force._magnitude)
                reference=np.full_like(vertices,.25)
                result=reference.copy()
                def serial():
                    core._inflate_numba(*args,force.targets,force.face_ids,reference)
                def parallel():
                    core._inflate_parallel(*args,offsets,faces,result)
                serial();parallel()
                np.testing.assert_array_equal(result,reference)
                times=[]
                for run,out in ((serial,reference),(parallel,result)):
                    samples=[]
                    for _ in range(7):
                        out.fill(.25)
                        t=perf_counter();run();samples.append(perf_counter()-t)
                    times.append(float(np.median(samples)))
                print(f'PULGA inflate parallel faces={len(polys)} threads={numba.get_num_threads()} serial={times[0]:.6f}s parallel={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
            self.assertTrue(core._inflate_parallel.nopython_signatures)
        finally:
            numba.set_num_threads(original)


    @unittest.skipUnless(core.HAS_NUMBA_INFLATE,'Numba unavailable')
    def test_inflate_automatic_parallel_selection(self):
        numba=core.numba
        original=numba.get_num_threads()
        if original<2:
            self.skipTest('Multiple threads unavailable')
        try:
            numba.set_num_threads(min(4,original))
            n=64
            vertices=np.array([[float(x),float(y),.1*np.sin(x+y)]
                               for y in range(n+1) for x in range(n+1)])
            polys=[[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
                   for y in range(n) for x in range(n)]
            force=core.SvInflateForce(polys,[.2],use_numba=True)
            ps=system(vertices,[force])
            ps.force_resultant.fill(.25)
            reference=ps.force_resultant.copy()
            args=(ps.verts,force.corners,force.offsets,force._magnitude,
                  force.targets,force.face_ids,reference)
            core._inflate_numba(*args)
            force.add(ps)
            self.assertTrue(force._parallel_ready)
            np.testing.assert_array_equal(ps.force_resultant,reference)
            adjacency=force._vertex_adjacency
            core._inflate_numba(*args)
            force.add(ps)
            self.assertIs(force._vertex_adjacency,adjacency)
            np.testing.assert_array_equal(ps.force_resultant,reference)
            numba.set_num_threads(1)
            core._inflate_numba(*args)
            force.add(ps)
            self.assertTrue(force._serial_ready)
            np.testing.assert_array_equal(ps.force_resultant,reference)
        finally:
            numba.set_num_threads(original)
