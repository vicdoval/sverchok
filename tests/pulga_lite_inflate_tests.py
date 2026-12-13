# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_core as lite
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.tests.pulga_lite_local_forces_tests import prepare


def setup(ps,polygons,magnitude):
    chain=[[],[]]
    lite.inflate_setup(ps,(lite.inflate_force,True,(polygons,magnitude)),chain)
    return chain


class LiteInflateTests(unittest.TestCase):
    def test_regular_matches_legacy_and_benchmark(self):
        for side in (16,64,128):
            verts=np.array([[float(x),float(y),.03*np.sin(x+y)]
                             for y in range(side+1) for x in range(side+1)])
            polys=np.array([[y*(side+1)+x,y*(side+1)+x+1,
                             (y+1)*(side+1)+x+1,(y+1)*(side+1)+x]
                            for y in range(side) for x in range(side)])
            magnitude=[.2]
            reference=prepare(verts,np.zeros_like(verts),False)
            reference.r.fill(.125)
            legacy=[reference,polys,4,np.array(len(polys)),magnitude,True]
            lite.inflate_force(legacy)
            for jit in (False,True):
                ps=prepare(verts,np.zeros_like(verts),jit)
                chain=setup(ps,polys,magnitude)
                args=chain[1][0]
                ps.r.fill(.125)
                lite.inflate_force(args)
                np.testing.assert_allclose(ps.r,reference.r,rtol=2e-7,atol=2e-7)
                if jit and core.HAS_NUMBA_INFLATE:
                    self.assertTrue(args[1]._numba_ready)
                    timings=[]
                    for run,state in ((lambda:lite.inflate_force(legacy),reference),
                                      (lambda:lite.inflate_force(args),ps)):
                        samples=[]
                        for _ in range(7):
                            state.r.fill(.125)
                            t=perf_counter();run();samples.append(perf_counter()-t)
                        timings.append(float(np.median(samples)))
                    print(f'PULGA Lite inflate faces={len(polys)} legacy={timings[0]:.6f}s shared={timings[1]:.6f}s speedup={timings[0]/timings[1]:.3f}x')

    def test_ragged_empty_and_repeated_integration(self):
        verts=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,.1],[0.,1.,0.],[2.,1.,0.]])
        polys=[[0,1,2],[0,2,3,1],[0,1,4,2,3]]
        states=[]
        for jit in (False,True):
            ps=prepare(verts,np.zeros_like(verts),jit)
            self.assertEqual(setup(ps,[],[.2]),[[],[]])
            chain=setup(ps,polys,[.002])
            for _ in range(30):
                for fn,args in zip(*chain):
                    fn(args)
                ps.apply_forces()
            states.append(ps)
        np.testing.assert_allclose(states[0].verts,states[1].verts,rtol=2e-10,atol=2e-10)
        np.testing.assert_allclose(states[0].vel,states[1].vel,rtol=2e-10,atol=2e-10)

    def test_reject_noninteger_topology(self):
        verts=np.zeros((4,3))
        ps=prepare(verts,verts,False)
        with self.assertRaises(IndexError):
            setup(ps,[[0.,1.,2.]],[.2])
