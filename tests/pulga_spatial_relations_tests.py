# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
import os
from time import perf_counter
import numpy as np
from sverchok.utils.pulga_spatial_relations import spatial_pairs, HAS_NUMBA, _cell_pairs_numba
from sverchok.dependencies import scipy


class SpatialRelationsTests(unittest.TestCase):
    def test_exact_pairs(self):
        rng=np.random.default_rng(42)
        for points in (rng.normal(size=(200,3)), np.zeros((300,3)),
                       np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],[1.,0.,0.]]),
                       np.array([[-1e20,0.,0.],[1e20,0.,0.],[1e20,0.,0.]])):
            for radius in (0.,.1,1.,2.,np.inf):
                a,b=np.triu_indices(len(points),1)
                mask=np.linalg.norm(points[a]-points[b],axis=1)<=radius
                expected=np.column_stack((a[mask],b[mask]))
                for jit in (False,True):
                    np.testing.assert_array_equal(spatial_pairs(points,radius,use_numba=jit),expected)
        if os.environ.get('PULGA_REQUIRE_NUMBA') == '1':
            self.assertTrue(HAS_NUMBA)
            self.assertTrue(_cell_pairs_numba.nopython_signatures)

    def test_empty(self):
        self.assertEqual(spatial_pairs(np.empty((0,3)),1.).shape,(0,2))

    def test_benchmark(self):
        rng=np.random.default_rng(83)
        for n in (1000,10000):
            points=rng.uniform(0,n**(1/3),size=(n,3))
            pairs=spatial_pairs(points,.5)
            engines=[('NUMPY',lambda:spatial_pairs(points,.5))]
            if HAS_NUMBA:
                engines.append(('NUMBA',lambda:spatial_pairs(points,.5,use_numba=True)))
            if scipy is not None:
                def query():
                    ref=scipy.spatial.cKDTree(points).query_pairs(.5,output_type='ndarray')
                    return ref[np.lexsort((ref[:,1],ref[:,0]))]
                engines.append(('SCIPY',query))
            for name,run in engines:
                np.testing.assert_array_equal(run(),pairs)
                samples=[]
                for _ in range(5):
                    t=perf_counter()
                    run()
                    samples.append(perf_counter()-t)
                print(f'PULGA spatial n={n} pairs={len(pairs)} engine={name} median={np.median(samples):.6f}s')


    def test_solver_backend_parity(self):
        from sverchok.utils import pulga_physics_modular_core as core
        from sverchok.tests.pulga_springs_core_tests import system
        rng = np.random.default_rng(2026)
        vertices = rng.normal(size=(64,3))
        velocities = rng.normal(size=(64,3)) * .001
        radius = rng.uniform(.1,.4,size=64)
        states = []
        for engine in ('BRUTE','SPATIAL','KD') if scipy is not None else ('BRUTE','SPATIAL'):
            kw = dict(use_kdtree=engine == 'KD', use_spatial=engine == 'SPATIAL')
            forces = [
                core.SvCollisionForce([.001,.002], **kw),
                core.SvFitForceMk2([.0001],[.05],[.6],'Absolute', **kw),
                core.SvAlignForce([.001,.002],[.5],[1.], **kw),
                core.SvAttractionForce([.0001,.0002],[1.],[1.],True, **kw),
            ]
            ps = system(vertices.copy(),forces,velocity=velocities.copy(),
                        radii=radius.copy(),limit=[.005])
            if engine == 'SPATIAL':
                self.assertNotIn('indexes',ps.relations.needed)
                self.assertNotIn('kd_tree',ps.relations.needed)
            for _ in range(20):
                ps.iterate()
            states.append((ps.verts.copy(),ps.vel.copy(),ps.rads.copy(),ps.mass.copy()))
        for candidate in states[1:]:
            for a,b in zip(states[0],candidate):
                np.testing.assert_allclose(a,b,rtol=2e-10,atol=2e-10)

    def test_query_snapshot_and_shared_candidates(self):
        from sverchok.utils.pulga_spatial_relations import SpatialPairQuery
        points=np.array([[0.,0.,0.],[.5,0.,0.],[2.,0.,0.]])
        query=SpatialPairQuery(points)
        first=query.query_pairs(.6)
        self.assertIs(first,query.query_pairs(.6))
        self.assertFalse(first.flags.writeable)
        points[1,0]=10.
        np.testing.assert_array_equal(query.query_pairs(.7),[[0,1]])


    def test_verlet_reuse_motion_and_growing_radius(self):
        from sverchok.utils.pulga_spatial_relations import VerletPairCache
        rng=np.random.default_rng(42)
        points=rng.uniform(-2,2,size=(200,3))
        cache=VerletPairCache()
        for step in range(20):
            radius=.4 + step*.002
            moved=points+rng.normal(size=points.shape)*.001*step
            if step==10:
                moved[0]=moved[1]
            np.testing.assert_array_equal(cache.query(moved,radius),
                spatial_pairs(moved,radius,use_numba=True))
        self.assertGreater(cache.hits,0)
        self.assertGreater(cache.rebuilds,1)
        self.assertLessEqual(len(cache.entries),4)

    def test_verlet_new_neighbors_and_cache_isolation(self):
        from sverchok.utils.pulga_spatial_relations import VerletPairCache
        a=VerletPairCache()
        b=VerletPairCache()
        p=np.array([[0.,0.,0.],[1.3,0.,0.],[2.5,0.,0.]])
        self.assertEqual(len(a.query(p,1.)),0)
        p[1,0]=.9
        np.testing.assert_array_equal(a.query(p,1.),[[0,1]])
        self.assertEqual(a.rebuilds,2)
        np.testing.assert_array_equal(b.query(p,1.),[[0,1]])
        self.assertEqual(b.rebuilds,1)
        self.assertFalse(np.shares_memory(a.entries[-1][0],b.entries[-1][0]))
        np.testing.assert_array_equal(a.query(p,1.7),spatial_pairs(p,1.7))
        np.testing.assert_array_equal(a.query(p,0.),spatial_pairs(p,0.))

    @unittest.skipUnless(HAS_NUMBA,'Numba unavailable')
    def test_verlet_benchmark(self):
        from sverchok.utils.pulga_spatial_relations import VerletPairCache
        rng=np.random.default_rng(28)
        for n in (1000,10000):
            points=rng.uniform(0,n**(1/3),size=(n,3))
            snapshots=[points+rng.normal(size=points.shape)*.001*i for i in range(12)]
            cache=VerletPairCache()
            cache.query(points,.5)
            times=[]
            for run in (lambda p:spatial_pairs(p,.5,use_numba=True),
                        lambda p:cache.query(p,.5)):
                samples=[]
                for p in snapshots:
                    t=perf_counter()
                    run(p)
                    samples.append(perf_counter()-t)
                times.append(float(np.median(samples)))
            for p in snapshots:
                np.testing.assert_array_equal(cache.query(p,.5),spatial_pairs(p,.5,use_numba=True))
            print(f'PULGA Verlet n={n} spatial={times[0]:.6f}s verlet={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x hits={cache.hits} rebuilds={cache.rebuilds}')
