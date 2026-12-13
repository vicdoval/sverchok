# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.dependencies import scipy
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.tests.pulga_springs_core_tests import system


@unittest.skipIf(core._collision_accumulate_numba is None,'Numba unavailable')
class CollisionAccumulateTests(unittest.TestCase):
    def test_solver_parity_and_benchmark(self):
        rng=np.random.default_rng(42)
        for n in (256,1024):
            verts=rng.uniform(0,3,size=(n,3))
            verts[1]=verts[0]
            radii=rng.uniform(.25,.65,n)
            for engine in ('BRUTE','SPATIAL','KD') if scipy is not None else ('BRUTE','SPATIAL'):
                for magnitude in ([.001],np.linspace(.001,.002,n)):
                    states=[]
                    times=[]
                    for jit in (False,True):
                        force=core.SvCollisionForce(magnitude,use_kdtree=engine=='KD',
                                                    use_spatial=engine=='SPATIAL')
                        ps=system(verts.copy(),[force],use_numba=jit,radii=radii.copy())
                        ps.relations_update()
                        ps.force_resultant.fill(.125)
                        force.add(ps)
                        states.append(ps.force_resultant.copy())
                        samples=[]
                        for _ in range(7):
                            ps.force_resultant.fill(.125)
                            t=perf_counter();force.add(ps);samples.append(perf_counter()-t)
                        times.append(float(np.median(samples)))
                        self.assertFalse(force._collision_jit_failed)
                    np.testing.assert_array_equal(*states)
                    print(f'PULGA collision accumulate n={n} engine={engine} variable={len(magnitude)>1} numpy={times[0]:.6f}s fused={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
        self.assertTrue(core._collision_accumulate_numba.nopython_signatures)

    def test_live_radii_keep_collision_snapshot_semantics(self):
        rng=np.random.default_rng(43)
        n=512
        verts=rng.uniform(0,3,size=(n,3))
        radii=rng.uniform(.25,.65,n)
        for spatial in (False,True):
            states=[]
            for jit in (False,True):
                kw=dict(use_spatial=spatial)
                forces=[core.SvFitForceMk2([.001],[.1],[.8],'Absolute',**kw),
                        core.SvCollisionForce([.001,.002],**kw)]
                ps=system(verts.copy(),forces,use_numba=jit,radii=radii.copy(),limit=[.005])
                for _ in range(20):
                    ps.iterate()
                states.append(ps)
            for attr in ('verts','vel','rads','mass'):
                np.testing.assert_allclose(getattr(states[0],attr),getattr(states[1],attr),
                                           rtol=2e-10,atol=2e-10)
