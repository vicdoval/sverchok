# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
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
