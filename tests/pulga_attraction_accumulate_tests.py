# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.dependencies import scipy
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.tests.pulga_springs_core_tests import system


@unittest.skipIf(core._attraction_accumulate_numba is None,'Numba unavailable')
class SvAttractionForceAccumulationTests(unittest.TestCase):
    def test_scatter_parity_and_benchmark(self):
        rng=np.random.default_rng(42)
        for n in (256,1024):
            verts=rng.uniform(0,3,size=(n,3))
            verts[1]=verts[0]
            vel=rng.normal(size=(n,3))*.001
            radii=rng.uniform(.15,.35,n)
            for engine in ('BRUTE','SPATIAL','KD') if scipy is not None else ('BRUTE','SPATIAL'):
                kw=dict(use_kdtree=engine=='KD',use_spatial=engine=='SPATIAL')
                for magnitude in ([.001],np.linspace(.001,.002,n)):
                    for decay in (0.,.5,2.):
                        for stop in (False,True):
                            states=[]
                            times=[]
                            for jit in (False,True):
                                force=core.SvAttractionForce(magnitude,[decay],[1.],stop_on_collide=stop,**kw)
                                ps=system(verts.copy(),[force],use_numba=jit,
                                    velocity=vel.copy(),radii=radii.copy())
                                ps.relations_update()
                                ps.force_resultant.fill(.125)
                                force.add(ps)
                                states.append(ps.force_resultant.copy())
                                self.assertFalse(force._attraction_jit_failed)
                                if decay==.5 and not stop:
                                    samples=[]
                                    for _ in range(5):
                                        ps.force_resultant.fill(.125)
                                        t=perf_counter();force.add(ps);samples.append(perf_counter()-t)
                                    times.append(float(np.median(samples)))
                            np.testing.assert_array_equal(*states)
                            if times:
                                print(f'PULGA attraction accumulate n={n} engine={engine} variable={len(magnitude)>1} numpy={times[0]:.6f}s fused={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
        self.assertTrue(core._attraction_accumulate_numba.nopython_signatures)

    def test_mixed_force_trajectories(self):
        rng=np.random.default_rng(43)
        n=512
        verts=rng.uniform(0,3,size=(n,3))
        vel=rng.normal(size=(n,3))*.001
        radii=rng.uniform(.15,.35,n)
        magnitude=np.linspace(.0001,.0002,n)
        decay=.5
        stop=True
        for spatial in (False,True):
            states=[]
            for jit in (False,True):
                kw=dict(use_spatial=spatial)
                forces=[core.SvFitForceMk2([.0001],[.05],[.6],'Absolute',**kw),
                    core.SvCollisionForce([.001,.002],**kw),
                    core.SvAttractionForce(magnitude,[decay],[1.],stop_on_collide=stop,**kw)]
                ps=system(verts.copy(),forces,use_numba=jit,
                    velocity=vel.copy(),radii=radii.copy(),limit=[.005])
                for _ in range(20):
                    ps.iterate()
                states.append(ps)
            for attr in ('verts','vel','rads','mass'):
                np.testing.assert_allclose(getattr(states[0],attr),getattr(states[1],attr),
                                           rtol=2e-10,atol=2e-10)
