# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepared cuts must match independent cuts and own all output data."""
import unittest
from unittest.mock import patch
import numpy as np

from test_mesh_bisect_batch_fastpath import cube_grid, equal_result
from test_mesh_bisect_fill_fast import prisms
import mesh_bisect_numpy as core


class TestPreparedBisect(unittest.TestCase):
    def test_multiple_planes_and_modes(self):
        for v, f in (cube_grid(2), cube_grid(21), prisms(128, (4, 8))):
            prepared = core.PreparedBisectMesh(v, f)
            for point, normal in (((0, 0, .13), (0, 0, 1)),
                                  ((0, 0, .23), (.01, .02, 1)),
                                  ((0, 0, 10), (0, 0, 1)),
                                  ((0, 0, -10), (0, 0, 1))):
                for ci, co in ((False, False), (True, False),
                               (False, True), (True, True)):
                    for fill in (False, True):
                        kw = dict(clear_inner=ci, clear_outer=co, fill=fill)
                        with self.subTest(point=point, ci=ci, co=co, fill=fill):
                            equal_result(self, core.bisect_mesh(v, f, point, normal, **kw),
                                         prepared.bisect(point, normal, **kw))

    def test_snapshot_and_output_isolation(self):
        v, f = cube_grid(4)
        vertices, faces = v.copy(), np.asarray(f)
        prepared = core.PreparedBisectMesh(vertices, faces)
        vertices[:] = 99
        faces[:] = 0
        for z in (10, .13, -10, 10):
            args = ((0, 0, z), (0, 0, 1))
            expected = core.bisect_mesh(v, f, *args)
            first = prepared.bisect(*args)
            second = prepared.bisect(*args)
            equal_result(self, expected, first)
            first.vertices[:] = 99
            first.edges[:] = 0
            first.faces[0][:] = [0]
            equal_result(self, expected, second)
            equal_result(self, expected, prepared.bisect(*args))

    def test_cached_no_cut_edges_and_self_edges(self):
        v = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        f = [[0, 0, 1, 2]] * 128
        prepared = core.PreparedBisectMesh(v, f)
        args = ((0, 0, 10), (0, 0, 1))
        expected = [core.bisect_mesh(v, f, *args, **kw)
                    for kw in ({}, {'clear_outer': True})]
        with patch.object(core, '_face_edges', wraps=core._face_edges) as called:
            for _ in range(3):
                for i, kw in enumerate(({}, {'clear_outer': True})):
                    equal_result(self, expected[i], prepared.bisect(*args, **kw))
            self.assertEqual(called.call_count, 2)

    def test_reuse_polygon_groups_and_concavity(self):
        for v, f in (prisms(32, (4, 8)), prisms(32, (4,))):
            prepared = core.PreparedBisectMesh(v, f)
            dense = len(set(map(len, f))) == 1
            cases = [((0,0,z), (0,0,1), eps)
                     for z,eps in ((.1,1e-5),(.2,1e-5),(-.1,1e-5),
                                   (.3,1e-3),(-.3,1e-3),(.4,1e-5))]
            expected = [core.bisect_mesh(v,f,p,n,threshold=eps)
                        for p,n,eps in cases]
            with patch.object(core, '_polygon_groups', wraps=core._polygon_groups) as groups, \
                 patch.object(core, '_quad_concavity', wraps=core._quad_concavity) as concavity:
                # A nonintersecting plane must not allocate classification caches.
                prepared.bisect((0,0,10),(0,0,1))
                self.assertEqual(groups.call_count,0)
                self.assertEqual(concavity.call_count,0)
                for (p,n,eps), result in zip(cases,expected):
                    equal_result(self,result,prepared.bisect(p,n,threshold=eps))
                self.assertEqual(groups.call_count,0 if dense else 1)
                self.assertEqual(concavity.call_count,3)

    def test_concavity_cache_handles_different_crossing_sets(self):
        v,f = cube_grid(10)
        prepared = core.PreparedBisectMesh(v,f)
        for z in (-.81,-.41,.03,.43,.83,-.81):
            for threshold in (1e-5,.01):
                args = ((0,0,z),(.03,.07,1))
                kw = dict(clear_inner=True,threshold=threshold)
                equal_result(self,core.bisect_mesh(v,f,*args,**kw),
                             prepared.bisect(*args,**kw))

    def test_parallel_extrema_reused_and_axis_changes(self):
        for v,f in (cube_grid(10), prisms(32,(4,8))):
            prepared = core.PreparedBisectMesh(v,f)
            # Reverse normals reuse extrema. A new axis is built lazily.
            cases = [((0,0,.1),(0,0,1)), ((0,0,.2),(0,0,1)),
                     ((0,0,-.2),(0,0,-1)), ((0,0,.1),(.1,.2,1)),
                     ((0,.1,0),(0,1,0)), ((0,.2,0),(0,1,0)),
                     ((0,-.2,0),(0,-1,0))]
            expected = [core.bisect_mesh(v,f,p,n) for p,n in cases]
            with patch.object(core,'_axis_extreme_vertices',
                              wraps=core._axis_extreme_vertices) as extrema:
                for (p,n), result in zip(cases,expected):
                    equal_result(self,result,prepared.bisect(p,n))
                self.assertEqual(extrema.call_count,2)

    def test_parallel_tolerance_and_section(self):
        for v,f in (cube_grid(8), prisms(32,(4,8))):
            v = np.asarray(v) + (10000,-20000,30000)
            prepared = core.PreparedBisectMesh(v,f)
            for threshold in (0.,1e-5,.01):
                for offset in (-threshold,0.,threshold,.25):
                    for direction in (-1,1):
                        args = ((10000,-20000,30000+offset),(0,0,direction))
                        for ci,co,fill in ((False,False,False),(True,False,False),
                                           (False,True,True),(True,True,False)):
                            kw = dict(clear_inner=ci,clear_outer=co,fill=fill,
                                      threshold=threshold)
                            equal_result(self,core.bisect_mesh(v,f,*args,**kw),
                                         prepared.bisect(*args,**kw))

    def test_parallel_flags_match_direct_classification(self):
        rng = np.random.default_rng(42)
        xyz = rng.normal(size=(500,3))
        polys = [rng.choice(len(xyz), int(k), replace=False).tolist()
                 for k in rng.choice([3,4,8,17], 300)]
        for axis in range(3):
            cache = {}
            for offset, direction, threshold in ((0.,1,0.),(.25,1,.01),
                                                   (-.25,-1,1e-5)):
                normal = np.eye(3)[axis] * direction
                point = np.eye(3)[axis] * offset
                signed = (xyz-point) @ normal
                sides = np.where(signed>threshold,1,np.where(signed<-threshold,-1,0))
                flags = core._parallel_face_flags(
                    xyz,sides,signed,polys,None,normal,cache)
                if flags is not None:
                    for side, actual in zip((1,-1),flags):
                        expected = [any(sides[i]==side for i in face) for face in polys]
                        np.testing.assert_array_equal(actual,expected)

    def test_wire_and_empty(self):
        for v, f in (([[-1,0,0],[1,0,0],[0,1,0]], [[0,1],[1,2]]), ([], [])):
            prepared = core.PreparedBisectMesh(v, iter(f))
            for ci, co in ((False,False),(True,False),(False,True),(True,True)):
                kw = dict(clear_inner=ci, clear_outer=co)
                equal_result(self, core.bisect_mesh(v,f,(0,0,0),(1,0,0),**kw),
                             prepared.bisect((0,0,0),(1,0,0),**kw))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            core.PreparedBisectMesh([[0,0,0]], [[0,1,2]])
        with self.assertRaises(ValueError):
            core.PreparedBisectMesh([[float('nan'),0,0]], [])
        p = core.PreparedBisectMesh([[0,0,0]], [])
        with self.assertRaises(ValueError):
            p.bisect((0,0,0),(0,0,0))


if __name__ == '__main__':
    unittest.main()
