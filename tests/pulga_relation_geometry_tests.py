# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from sverchok.dependencies import scipy
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.tests.pulga_springs_core_tests import system


@unittest.skipIf(core._relation_geometry_numba is None,'Numba unavailable')
class RelationGeometryTests(unittest.TestCase):
    def test_exact_geometry_and_benchmark(self):
        rng=np.random.default_rng(42)
        verts=rng.normal(size=(1024,3))
        verts[1]=verts[0]
        all_pairs=core.cross_indices3(len(verts))
        for count in (2048,20000,len(all_pairs)):
            pairs=all_pairs[:count].copy()
            pairs[:3]=[[0,1],[0,2],[0,2]]
            for dtype in (np.int16,np.int64):
                pairs=pairs.astype(dtype)
                pairs.setflags(write=False)
                states=[SimpleNamespace(verts=verts,use_numba_integration=jit) for jit in (False,True)]
                expected=core._relation_geometry(states[0],pairs)
                actual=core._relation_geometry(states[1],pairs)
                for x,y in zip(expected,actual):
                    np.testing.assert_array_equal(x,y)
                if dtype==np.int16:
                    continue
                times=[]
                for state in states:
                    samples=[]
                    for _ in range(5):
                        t=perf_counter();core._relation_geometry(state,pairs);samples.append(perf_counter()-t)
                    times.append(float(np.median(samples)))
                print(f'PULGA relation geometry pairs={count} numpy={times[0]:.6f}s fused={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
        self.assertTrue(core._relation_geometry_numba.nopython_signatures)

    def test_solver_routes_with_mixed_forces(self):
        rng=np.random.default_rng(43)
        n=512
        verts=rng.uniform(0,4,size=(n,3))
        vel=rng.normal(0,.001,size=(n,3))
        radii=rng.uniform(.25,.5,n)
        for engine in ('BRUTE','SPATIAL','KD') if scipy is not None else ('BRUTE','SPATIAL'):
            states=[]
            for jit in (False,True):
                kw=dict(use_kdtree=engine=='KD',use_spatial=engine=='SPATIAL')
                forces=[core.SvCollisionForce([.001,.002],**kw),
                    core.SvFitForceMk2([.0001],[.05],[.6],'Absolute',**kw),
                    core.SvPinForce([0],['XYZ'],[verts[0]+.01],True),
                    core.SvAlignForce([.001,.002],[.5],[1.],**kw),
                    core.SvAttractionForce([.0001,.0002],[1.],[1.],True,**kw)]
                ps=system(verts.copy(),forces,use_numba=jit,velocity=vel.copy(),
                          radii=radii.copy(),limit=[.005])
                for _ in range(20):
                    ps.iterate()
                self.assertFalse(getattr(ps,'_relation_jit_failed',False))
                states.append(ps)
            for attr in ('verts','vel','rads','mass'):
                np.testing.assert_allclose(getattr(states[0],attr),getattr(states[1],attr),
                                           rtol=2e-10,atol=2e-10)
