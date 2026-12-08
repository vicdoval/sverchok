# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression coverage for moving geometry and collision broad-phase timings."""
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_collision_domains as faces
from sverchok.utils import pulga_self_edge_collision as edges


class SelfCollisionPerformanceTests(unittest.TestCase):
    def test_bounds_follow_deformation(self):
        for domain in ('edges', 'faces'):
            mod = edges if domain == 'edges' else faces
            for engine in ('NUMPY', 'NUMBA') if mod.HAS_NUMBA else ('NUMPY',):
                pos = np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[.5,.1,.1]])
                vel = np.zeros_like(pos)
                radii = [0.,0.,0.,.5]
                if domain == 'faces':
                    tri, exc = faces.triangulate_faces(pos, [[0,1,2]])
                    grouping = faces.group_polygon_faces(tri,exc)
                    def evaluate():
                        return faces.polygon_contact_forces(pos,vel,radii,tri,exc,
                            [1.],[0.],[0.],engine,grouping)
                else:
                    def evaluate():
                        return edges.contact_forces(pos,vel,radii,[[0,1]],
                            [1.],[0.],[0.],engine)
                before = evaluate()
                self.assertGreater(np.linalg.norm(before[3]),0)
                np.testing.assert_allclose(before.sum(axis=0),0,atol=1e-12)
                pos[:3] += [10.,10.,10.]
                np.testing.assert_array_equal(evaluate(),0)
                pos[:3] -= [10.,10.,10.]
                np.testing.assert_allclose(evaluate(),before,atol=1e-12)

    def test_bvh_candidate_order_and_bounds(self):
        from sverchok.utils.pulga_contact_bvh import _build_contact_bvh, _query_contact_bvh
        rng = np.random.default_rng(42)
        lo = rng.normal(size=(173,3))
        hi = lo + rng.uniform(0,2,size=lo.shape)
        bounds = np.column_stack((lo,hi))
        tree,order,base = _build_contact_bvh(bounds,True)
        self.assertGreater(base,0)
        stack=np.empty(64,dtype=np.int64)
        candidates=np.empty(len(bounds),dtype=np.int64)
        for point in np.vstack((rng.normal(size=(60,3)),lo[:5],hi[:5])):
            for radius in (0.,.1,1.,10.):
                count=_query_contact_bvh(tree,order,base,*point,radius,stack,candidates)
                expected=np.flatnonzero(np.all((point>=lo-radius)&(point<=hi+radius),axis=1))
                np.testing.assert_array_equal(candidates[:count],expected)

    def test_bvh_contact_parity(self):
        rng=np.random.default_rng(2026)
        n=8
        pos=np.array([[x,y,0.] for y in range(n+1) for x in range(n+1)])
        pols=[[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
              for y in range(n) for x in range(n)]
        eds=[[y*(n+1)+x,y*(n+1)+x+1] for y in range(n+1) for x in range(n)]
        pos=np.vstack((pos,rng.uniform([0,0,-.2],[n,n,.2],size=(25,3))))
        vel=rng.normal(size=pos.shape)*.1
        radius=rng.uniform(.05,.4,len(pos))
        tri,exc=faces.triangulate_faces(pos,pols)
        grouping=faces.group_polygon_faces(tri,exc)
        for engine in ('NUMPY','NUMBA') if edges.HAS_NUMBA and faces.HAS_NUMBA else ('NUMPY',):
            for _ in range(2):
                for run in (
                    lambda flag:edges.contact_forces(pos,vel,radius,eds,[1.],[.05],[.3],engine,flag),
                    lambda flag:faces.polygon_contact_forces(pos,vel,radius,tri,exc,
                        [1.],[.05],[.3],engine,grouping,flag)):
                    ref=run(False)
                    result=run(True)
                    self.assertGreater(np.linalg.norm(ref),0)
                    np.testing.assert_array_equal(result,ref)
                    np.testing.assert_allclose(result.sum(axis=0),0,atol=1e-10)
                pos += rng.normal(size=pos.shape)*.03

    @unittest.skipUnless(edges.HAS_NUMBA and faces.HAS_NUMBA,'Numba unavailable')
    def test_sparse_contacts_benchmark(self):
        for n in (16,32,64):
            pos = np.array([[x,y,0.] for y in range(n+1) for x in range(n+1)])
            pols = [[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
                    for y in range(n) for x in range(n)]
            eds = [[y*(n+1)+x,y*(n+1)+x+1] for y in range(n+1) for x in range(n)]
            tri, exc = faces.triangulate_faces(pos,pols)
            grouping = faces.group_polygon_faces(tri,exc)
            vel = np.zeros_like(pos)
            for name, run in (
                ('edges',lambda flag:edges.contact_forces(pos,vel,[.1],eds,[1.],[0.],[0.],'NUMBA',flag)),
                ('faces',lambda flag:faces.polygon_contact_forces(pos,vel,[.1],tri,exc,
                    [1.],[0.],[0.],'NUMBA',grouping,flag))):
                times=[]
                for flag in (False,True):
                    np.testing.assert_array_equal(run(flag),0)
                    samples=[]
                    for _ in range(5):
                        t=perf_counter()
                        run(flag)
                        samples.append(perf_counter()-t)
                    times.append(float(np.median(samples)))
                print(f'PULGA self-{name} vertices={len(pos)} exhaustive={times[0]:.6f}s bvh={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')


    def test_refit_cache_rebuild_and_solver_isolation(self):
        from sverchok.utils.pulga_contact_bvh import ContactBVHCache
        rng=np.random.default_rng(42)
        n=8
        pos=np.array([[x,y,0.] for y in range(n+1) for x in range(n+1)])
        pos=np.vstack((pos,rng.uniform([0,0,-.2],[n,n,.2],size=(20,3))))
        vel=rng.normal(size=pos.shape)*.1
        radius=rng.uniform(.1,.4,len(pos))
        pols=[[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
              for y in range(n) for x in range(n)]
        eds=[[y*(n+1)+x,y*(n+1)+x+1] for y in range(n+1) for x in range(n)]
        tri,exc=faces.triangulate_faces(pos,pols)
        grouping=faces.group_polygon_faces(tri,exc)
        for engine in ('NUMPY','NUMBA') if edges.HAS_NUMBA and faces.HAS_NUMBA else ('NUMPY',):
            for run in (
                lambda p,c,flag:edges.contact_forces(p,vel,radius,eds,[1.],[.05],[.3],engine,flag,c),
                lambda p,c,flag:faces.polygon_contact_forces(p,vel,radius,tri,exc,
                    [1.],[.05],[.3],engine,grouping,flag,c)):
                cache=ContactBVHCache(rebuild_interval=3)
                original=pos.copy()
                for step in range(7):
                    moved=original+rng.normal(size=pos.shape)*.15*step
                    old_tree=cache.tree
                    result=run(moved,cache,True)
                    np.testing.assert_array_equal(result,run(moved,None,False))
                    self.assertGreater(cache.base,0)
                    if step%3:
                        self.assertTrue(np.shares_memory(cache.tree,old_tree))
                    else:
                        self.assertFalse(np.shares_memory(cache.tree,old_tree))
                other=ContactBVHCache()
                run(original,other,True)
                self.assertFalse(np.shares_memory(cache.tree,other.tree))

    @unittest.skipUnless(edges.HAS_NUMBA and faces.HAS_NUMBA,'Numba unavailable')
    def test_refit_benchmark(self):
        from sverchok.utils.pulga_contact_bvh import ContactBVHCache
        n=64
        pos=np.array([[x,y,0.] for y in range(n+1) for x in range(n+1)])
        vel=np.zeros_like(pos)
        pols=[[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
              for y in range(n) for x in range(n)]
        eds=[[y*(n+1)+x,y*(n+1)+x+1] for y in range(n+1) for x in range(n)]
        tri,exc=faces.triangulate_faces(pos,pols)
        grouping=faces.group_polygon_faces(tri,exc)
        for name,run in (
            ('edges',lambda cache:edges.contact_forces(pos,vel,[.1],eds,[1.],[0.],[0.],'NUMBA',True,cache)),
            ('faces',lambda cache:faces.polygon_contact_forces(pos,vel,[.1],tri,exc,
                [1.],[0.],[0.],'NUMBA',grouping,True,cache))):
            times=[]
            for cache in (None,ContactBVHCache()):
                run(cache)
                samples=[]
                for step in range(12):
                    pos[:,2]=.02*np.sin(pos[:,0]+step*.1)
                    t=perf_counter()
                    run(cache)
                    samples.append(perf_counter()-t)
                times.append(float(np.median(samples)))
            print(f'PULGA self-{name} refit vertices={len(pos)} rebuild={times[0]:.6f}s refit={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
