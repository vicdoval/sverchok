# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
import os
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.tests.pulga_springs_core_tests import system

class AnglePerformanceTests(unittest.TestCase):
    def test_polygon_adjacency_order(self):
        for polygons in ([[0,1,2],[2,1,3],[1,2,4]], [[0,1,2],[2,3,4]]):
            force = core.SvPolygonsAngleForce(polygons,[1.],[0.],False)
            edges = [sorted(e) for e in force.edges]
            old = [[] for _ in edges]
            for i, face in enumerate(polygons):
                for a,b in zip(face,face[1:]+face[:1]):
                    edge=sorted([a,b])
                    if edge in edges:
                        old[edges.index(edge)].append(i)
            self.assertEqual(force.adjacent_faces,old)
            np.testing.assert_array_equal(force.np_adjecent_faces,
                np.asarray([x[:2] for x in old if len(x)>1], dtype=np.intp).reshape(-1,2))

    def test_single_polygon_has_no_angle_force(self):
        force = core.SvPolygonsAngleForce([[0,1,2]],[1.],[0.],False)
        ps = system([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],[force])
        self.assertEqual(force.valid_edges.shape,(0,2))
        force.add(ps)
        np.testing.assert_array_equal(ps.force_resultant,0.)

    def test_edge_rest_angles_and_order(self):
        vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,0.,0.]])
        edges=[[0,1],[0,2],[0,3],[0,4],[1,2]]
        force=core.SvEdgesAngleForce(edges,[.2],[0.],False)
        ps=system(vertices,[force])
        neighbors=[[] for _ in vertices]
        for a,b in edges:
            neighbors[a].append(b)
            neighbors[b].append(a)
        targets=[]; pairs=[]; angles=[]
        for i,row in enumerate(neighbors):
            if len(row)<2: continue
            for a,b in ([row] if len(row)==2 else zip(row,row[1:]+row[:1])):
                targets.append(i); pairs.append([a,b])
                angles.append(core.angle_between([vertices[a]-vertices[i]],
                                                 [vertices[b]-vertices[i]])[0])
        np.testing.assert_array_equal(force.target_v,targets)
        np.testing.assert_array_equal(force.rel_idx,pairs)
        np.testing.assert_allclose(force.rest_ang,angles,atol=1e-14)
        force.add(ps)
        np.testing.assert_allclose(ps.force_resultant,0.,atol=1e-14)

    def test_setup_benchmark(self):
        for n in (12,32):
            faces=[[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
                   for y in range(n) for x in range(n)]
            t=perf_counter()
            force=core.SvPolygonsAngleForce(faces,[1.],[0.],False)
            new=perf_counter()-t
            t=perf_counter()
            edges=[sorted(e) for e in core.polygons_to_edges_np([faces],True,False)[0]]
            old=[[] for _ in edges]
            for i,face in enumerate(faces):
                for a,b in zip(face,face[1:]+face[:1]):
                    e=sorted([a,b])
                    if e in edges: old[edges.index(e)].append(i)
            valid_faces=[]; valid_edges=[]
            for idx,row in enumerate(old):
                if len(row)>1:
                    valid_faces.append(row[:2])
                    valid_edges.append(edges[idx])
                # Original constructor rebuilt both arrays on every edge.
                old_faces=np.array(valid_faces)
                old_edges=np.array(valid_edges)
            elapsed=perf_counter()-t
            self.assertEqual(old,force.adjacent_faces)
            np.testing.assert_array_equal(old_faces,force.np_adjecent_faces)
            np.testing.assert_array_equal(old_edges,force.valid_edges)
            print(f"PULGA angle setup faces={len(faces)} old={elapsed:.6f}s new={new:.6f}s speedup={elapsed/new:.3f}x")


    def test_numba_angle_parity(self):
        rng=np.random.default_rng(42)
        verts=np.array([[x,y,.15*rng.normal()] for y in range(5) for x in range(5)])
        polys=[[y*5+x,y*5+x+1,(y+1)*5+x+1,(y+1)*5+x]
               for y in range(4) for x in range(4)]
        edges=core.polygons_to_edges_np([polys],True,False)[0]
        for cls,topology in ((core.SvEdgesAngleForce,edges),(core.SvPolygonsAngleForce,polys)):
            for fixed in (False,True):
                for varying in (False,True):
                    results=[]
                    displacement=rng.normal(size=verts.shape)*.02
                    for jit in (False,True):
                        force=cls(topology,[.1],[.7 if fixed else 0.],fixed,use_numba=jit)
                        ps=system(verts.copy(),[force])
                        if varying:
                            count=len(force.target_v) if cls is core.SvEdgesAngleForce else len(force.valid_edges)
                            force.spring_k=np.linspace(.1,.3,count)
                            force.setup(ps)
                        ps.verts+=displacement
                        ps.force_resultant[:]=.3
                        for _ in range(3):
                            force.add(ps)
                        if jit and os.environ.get('PULGA_REQUIRE_NUMBA')=='1':
                            self.assertTrue(force._numba_ready)
                        results.append(ps.force_resultant.copy())
                    np.testing.assert_allclose(*results,atol=2e-10,rtol=2e-10)

    @unittest.skipUnless(core.HAS_NUMBA_ANGLES,'Numba unavailable')
    def test_iteration_benchmark(self):
        rng=np.random.default_rng(84)
        for n in (16,64):
            verts=np.array([[x,y,.2*rng.normal()] for y in range(n+1) for x in range(n+1)])
            polys=[[y*(n+1)+x,y*(n+1)+x+1,(y+1)*(n+1)+x+1,(y+1)*(n+1)+x]
                   for y in range(n) for x in range(n)]
            edges=core.polygons_to_edges_np([polys],True,False)[0]
            displacement=rng.normal(size=verts.shape)*.02
            for cls,topology in ((core.SvEdgesAngleForce,edges),(core.SvPolygonsAngleForce,polys)):
                times=[]
                for jit in (False,True):
                    force=cls(topology,[.1],[0.],False,use_numba=jit)
                    ps=system(verts.copy(),[force])
                    ps.verts+=displacement
                    force.add(ps)
                    if jit: self.assertTrue(force._numba_ready)
                    samples=[]
                    for _ in range(7):
                        ps.force_resultant.fill(0.)
                        t=perf_counter()
                        force.add(ps)
                        samples.append(perf_counter()-t)
                    times.append(float(np.median(samples)))
                print(f'PULGA angle iteration {cls.__name__} vertices={len(verts)} numpy={times[0]:.6f}s numba={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
