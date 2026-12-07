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

    @unittest.skipUnless(edges.HAS_NUMBA and faces.HAS_NUMBA,'Numba unavailable')
    def test_sparse_contacts_benchmark(self):
        for n in (16,32):
            pos = np.array([[x,y,0.] for y in range(n+1) for x in range(n+1)])
            pols = [[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
                    for y in range(n) for x in range(n)]
            eds = [[y*(n+1)+x,y*(n+1)+x+1] for y in range(n+1) for x in range(n)]
            tri, exc = faces.triangulate_faces(pos,pols)
            grouping = faces.group_polygon_faces(tri,exc)
            vel = np.zeros_like(pos)
            for name, run in (
                ('edges',lambda:edges.contact_forces(pos,vel,[.1],eds,[1.],[0.],[0.],'NUMBA')),
                ('faces',lambda:faces.polygon_contact_forces(pos,vel,[.1],tri,exc,
                    [1.],[0.],[0.],'NUMBA',grouping))):
                np.testing.assert_array_equal(run(),0)
                samples=[]
                for _ in range(5):
                    t=perf_counter()
                    run()
                    samples.append(perf_counter()-t)
                print(f'PULGA self-{name} vertices={len(pos)} median={np.median(samples):.6f}s')
