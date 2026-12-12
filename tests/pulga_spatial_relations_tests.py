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


    def test_fit_contact_mask_matches_set_operations(self):
        from sverchok.utils import pulga_physics_modular_core as core
        from sverchok.tests.pulga_springs_core_tests import system
        rng=np.random.default_rng(42)
        n=200
        initial=rng.uniform(.1,.8,n)
        pairs=rng.integers(0,n//2,size=(600,2),dtype=np.intp)
        for cls in (core.SvFitForce,core.SvFitForceMk2):
            for mode in ('Absolute','Percent'):
                for magnitude in ([.1],np.linspace(.01,.1,n)):
                    for kw in ({},{'use_kdtree':True},{'use_spatial':True}):
                        force=cls(magnitude,[.08],[.9],mode,**kw)
                        # Avoid constructing the solver's KDTree; inject contacts.
                        ps=system(np.zeros((n,3)),[force],radii=initial.copy())
                        for contacts in (pairs,np.empty((0,2),dtype=np.intp),pairs[:30]):
                            touch=np.unique(contacts)
                            free=np.setdiff1d(np.arange(n),touch)
                            expected=ps.rads.copy()
                            grow=force.f_magnitude
                            gu,gt=(grow,grow) if force.uniform_magnitude else (grow[free],grow[touch])
                            if mode=='Absolute':
                                expected[free]+=gu
                                expected[touch]-=gt
                            else:
                                expected[free]+=gu*expected[free]
                                expected[touch]-=gt*expected[touch]
                            expected=np.clip(expected,.08,.9)
                            if kw:
                                rel=ps.relations
                                if kw.get('use_spatial'):
                                    from types import SimpleNamespace
                                    rel=SimpleNamespace()
                                    ps.relations.spatial=rel
                                rel.kd_indexes=contacts
                                rel.kd_mask=np.ones(len(contacts),dtype=bool)
                            else:
                                ps.relations.index_inter=contacts
                            force.add(ps)
                            np.testing.assert_array_equal(ps.rads,expected)
                            if cls is core.SvFitForceMk2:
                                np.testing.assert_allclose(ps.mass,ps.density*expected**3)

    def test_fit_mask_benchmark(self):
        rng=np.random.default_rng(43)
        n=10000
        for count in (3000,100000):
            pairs=rng.integers(0,n,size=(count,2),dtype=np.intp)
            mask=np.zeros(n,dtype=bool)
            times=[]
            for use_mask in (False,True):
                samples=[]
                for _ in range(7):
                    t=perf_counter()
                    if use_mask:
                        mask.fill(False)
                        mask[pairs.reshape(-1)]=True
                        free=~mask
                    else:
                        touch=np.unique(pairs)
                        free_ids=np.setdiff1d(np.arange(n),touch)
                    samples.append(perf_counter()-t)
                times.append(float(np.median(samples)))
            np.testing.assert_array_equal(np.flatnonzero(free),free_ids)
            print(f'PULGA Fit mask n={n} contacts={count} sets={times[0]:.6f}s mask={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')


    def test_pair_budget_is_not_truncation(self):
        points=np.zeros((100,3))
        expected=spatial_pairs(points,1.)
        self.assertEqual(len(expected),4950)
        for jit in (False,True):
            for radius in (0.,1.,np.inf):
                self.assertIsNone(spatial_pairs(points,radius,use_numba=jit,max_pairs=4949))
                np.testing.assert_array_equal(
                    spatial_pairs(points,radius,use_numba=jit,max_pairs=4950),expected)
            self.assertIsNone(spatial_pairs(points,1.,use_numba=jit,max_pairs=0))
            self.assertEqual(len(spatial_pairs(np.array([[0.,0.,0.],[2.,0.,0.]]),
                                               1.,use_numba=jit,max_pairs=0)),0)

    def test_dense_verlet_budget_and_recovery(self):
        from sverchok.utils.pulga_spatial_relations import VerletPairCache
        rng=np.random.default_rng(42)
        points=rng.uniform(0,1,size=(200,3))
        cache=VerletPairCache()
        expected=spatial_pairs(points,2.,use_numba=True)
        for _ in range(5):
            np.testing.assert_array_equal(cache.query(points,2.),expected)
        self.assertEqual(cache.budget_rejections,1)
        self.assertEqual(cache.rebuilds,1)
        self.assertEqual(len(cache.entries),0)
        sparse=points*100.
        expected=spatial_pairs(sparse,2.,use_numba=True)
        for _ in range(10):
            np.testing.assert_array_equal(cache.query(sparse,2.),expected)
        self.assertGreater(cache.hits,0)
        self.assertEqual(len(cache.entries),1)

    @unittest.skipUnless(HAS_NUMBA,'Numba unavailable')
    def test_dense_verlet_budget_benchmark(self):
        from sverchok.utils.pulga_spatial_relations import VerletPairCache
        rng=np.random.default_rng(43)
        points=rng.uniform(0,1,size=(1800,3))
        radius=.5
        coverage=radius*1.25
        expected=spatial_pairs(points,radius,use_numba=True)
        expanded=spatial_pairs(points,coverage,use_numba=True)
        self.assertGreater(len(expanded),32*len(points))
        def old():
            pairs=spatial_pairs(points,coverage,use_numba=True)
            return VerletPairCache._filter(points,pairs,radius)
        cache=VerletPairCache()
        np.testing.assert_array_equal(cache.query(points,radius),expected)
        np.testing.assert_array_equal(old(),expected)
        timings=[]
        for run in (old,lambda:cache.query(points,radius)):
            samples=[]
            for _ in range(5):
                t=perf_counter();run();samples.append(perf_counter()-t)
            timings.append(float(np.median(samples)))
        print(f'PULGA Verlet dense n={len(points)} exact={len(expected)} expanded={len(expanded)} old={timings[0]:.6f}s budgeted={timings[1]:.6f}s speedup={timings[0]/timings[1]:.3f}x')


    @unittest.skipUnless(HAS_NUMBA,'Numba unavailable')
    def test_fused_verlet_filter_exact_and_benchmark(self):
        from sverchok.utils.pulga_spatial_relations import VerletPairCache,_filter_verlet_numba
        rng=np.random.default_rng(42)
        cache=VerletPairCache()
        # Axis-aligned exact cutoff and neighboring representable distances.
        points=np.array([[0.,0.,0.],[1.,0.,0.],[np.nextafter(1.,0.),0.,0.],
                         [np.nextafter(1.,2.),0.,0.],[0.,0.,0.]])
        pairs=np.column_stack(np.triu_indices(len(points),1))
        for radius in (0.,1.,np.nextafter(1.,2.)):
            np.testing.assert_array_equal(_filter_verlet_numba(points,pairs,radius),
                cache._filter(points,pairs,radius))
        for n in (1000,10000,50000):
            points=rng.uniform(0,n**(1/3),size=(n,3))
            pairs=spatial_pairs(points,1.25,use_numba=True)
            original=pairs.copy()
            for radius in (.5,1.,1.25):
                np.testing.assert_array_equal(cache._filter_cached(points,pairs,radius),
                                              cache._filter(points,pairs,radius))
            np.testing.assert_array_equal(pairs,original)
            timings=[]
            for run in (lambda:cache._filter(points,pairs,1.),
                        lambda:cache._filter_cached(points,pairs,1.)):
                samples=[]
                for _ in range(7):
                    t=perf_counter();run();samples.append(perf_counter()-t)
                timings.append(float(np.median(samples)))
            print(f'PULGA Verlet filter n={n} candidates={len(pairs)} numpy={timings[0]:.6f}s fused={timings[1]:.6f}s speedup={timings[0]/timings[1]:.3f}x')
        self.assertFalse(cache._filter_jit_failed)
        self.assertTrue(_filter_verlet_numba.nopython_signatures)
