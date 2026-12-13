# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from sverchok.utils import pulga_collision_domains as core


class StaticPointBVHTests(unittest.TestCase):
    def test_point_contact_parity(self):
        rng=np.random.default_rng(42)
        obstacles=rng.uniform(-4,4,size=(300,3))
        obstacles[:3]=[[1,0,0],[-1,0,0],[1,0,0]]
        points=np.vstack((rng.uniform(-5,5,size=(200,3)),[[0,0,0],[1,0,0],[30,30,30]]))
        radii=rng.uniform(.1,.8,len(points))
        radii[-3:]=[1.1,.4,.1]
        velocity=rng.normal(size=points.shape)*.1
        velocity[-3:]=0.
        for engine in ('NUMPY','NUMBA') if core.HAS_NUMBA else ('NUMPY',):
            states=[]
            for indexed in (False,True):
                force=core.SvStaticPointEdgeObstacleForce(obstacles,[],[.2],[0.],'VERTS',engine)
                self.assertGreater(force.point_base,0)
                if not indexed:
                    force.point_base=0
                state=SimpleNamespace(verts=points.copy(),vel=velocity.copy(),
                    rads=radii.copy(),v_len=len(points),force_resultant=np.ones_like(points))
                force.setup(state)
                nearest,d2=force.nearest(points)
                force.add(state)
                states.append(state)
            for attr in ('verts','vel','force_resultant'):
                np.testing.assert_array_equal(getattr(states[0],attr),getattr(states[1],attr))
            q,d=force.nearest(points)
            np.testing.assert_array_equal(q,nearest)
            np.testing.assert_array_equal(d,d2)

    @unittest.skipUnless(core.HAS_NUMBA,'Numba unavailable')
    def test_benchmark(self):
        rng=np.random.default_rng(43)
        for n in (1024,4096,16384):
            obstacles=rng.uniform(0,n**(1/3),size=(n,3))
            points=rng.uniform(0,n**(1/3),size=(n,3))
            radii=rng.uniform(.1,.3,n)
            force=core.SvStaticPointEdgeObstacleForce(obstacles,[],[.2],[0.],'VERTS','NUMBA')
            def old():
                return core._nearest_points_jit(points,obstacles)
            def new():
                return core._point_contacts_bvh_jit(points,radii,force.verts,force.point_tree,
                                                    force.point_order,force.point_base)
            oq,od=old()
            nq,nd=new()
            mask=od<radii*radii
            np.testing.assert_array_equal(nd<radii*radii,mask)
            np.testing.assert_array_equal(nq[mask],oq[mask])
            times=[]
            for run in (old,new):
                samples=[]
                for _ in range(3):
                    t=perf_counter();run();samples.append(perf_counter()-t)
                times.append(float(np.median(samples)))
            print(f'PULGA static points n={n} exhaustive={times[0]:.6f}s bvh={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
