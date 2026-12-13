# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
import numpy as np
from sverchok.utils.mesh.adaptive_polygons_recipient import prepare_dense_faces, prepare_vertex_normals, prepare_recipient_faces
from sverchok.utils.sv_bmesh_utils import bmesh_from_pydata


class AdaptivePolygonsRecipientTests(unittest.TestCase):
    def test_triangle_and_nonplanar_quad_parity(self):
        vertices = [(0,0,0),(2,0,0),(2,1,.5),(0,1,-.2),(3,2,1)]
        for faces in ([[0,1,2],[0,2,3]], [[0,1,2,3],[1,4,2,0]]):
            corners, normals, centers = prepare_dense_faces(vertices, faces)
            bm = bmesh_from_pydata(vertices, [], faces, normal_update=True)
            try:
                np.testing.assert_allclose(normals, [f.normal for f in bm.faces], atol=2e-6)
                np.testing.assert_allclose(centers, [f.calc_center_median() for f in bm.faces], atol=2e-6)
                np.testing.assert_allclose(corners, np.asarray(vertices)[faces], atol=2e-6)
            finally:
                bm.free()

    def test_fallbacks(self):
        vertices = [(0,0,0),(1,0,0),(0,1,0),(2,0,0)]
        for faces in ([], [[0,1,2],[0,1,2,3]], [[0,1,1]],
                      [[0,1,2],[2,1,0]], [[0,1,9]], [[0,1,3]], [[0,-1,1]]):
            with self.subTest(faces=faces):
                self.assertIsNone(prepare_dense_faces(vertices, faces))

    def test_angle_weighted_normals_match_bmesh(self):
        vertices = [(0,0,0),(2,0,0),(2,1,.4),(0,1,-.2),
                    (3,0,.7),(3,2,-.1),(5,5,5)]
        for faces in ([[0,1,2],[0,2,3],[1,4,2],[4,5,2]],
                      [[0,1,2,3],[1,4,5,2]]):
            corners, normals, _ = prepare_dense_faces(vertices, faces)
            actual = prepare_vertex_normals(len(vertices), faces, corners, normals)
            self.assertIsNotNone(actual)
            bm = bmesh_from_pydata(vertices, [], faces, normal_update=True)
            try:
                bm.verts.ensure_lookup_table()
                used = sorted(set(i for f in faces for i in f))
                np.testing.assert_allclose(actual[used], [bm.verts[i].normal for i in used],
                                           atol=1e-5, rtol=0)
                # Blender uses single precision and approximate corner angles;
                # compare directions as well as components, not bit patterns.
                expected = np.asarray([bm.verts[i].normal for i in used], dtype=np.float64)
                result = actual[used].astype(np.float64)
                np.testing.assert_array_less(np.linalg.norm(result-expected, axis=1), 2e-5)
            finally:
                bm.free()

    def test_angle_weighted_normals_cancel_fallback(self):
        faces = [[0,1,2],[0,3,4]]
        vertices = [(0,0,0),(1,0,0),(0,1,0),(0,1,0),(1,0,0)]
        corners, normals, _ = prepare_dense_faces(vertices, faces)
        self.assertIsNone(prepare_vertex_normals(len(vertices), faces, corners, normals))

    def test_mixed_arity_shared_vertex_normals(self):
        vertices = [(0,0,0),(2,0,.2),(2,1,.4),(0,1,-.2),
                    (3,0,.7),(3,2,-.1)]
        faces = [[1,4,2],[0,1,2,3],[4,5,2]]
        corners, normals, centers = prepare_recipient_faces(vertices, faces)
        self.assertEqual([len(c) for c in corners], [3,4,3])
        actual = prepare_vertex_normals(len(vertices), faces, corners, normals)
        self.assertIsNotNone(actual)
        bm = bmesh_from_pydata(vertices, [], faces, normal_update=True)
        try:
            bm.verts.ensure_lookup_table()
            np.testing.assert_allclose(normals, [f.normal for f in bm.faces], atol=2e-6)
            np.testing.assert_allclose(centers, [f.calc_center_median() for f in bm.faces], atol=2e-6)
            np.testing.assert_allclose(actual, [v.normal for v in bm.verts], atol=1e-5, rtol=0)
            for i, face in enumerate(faces):
                np.testing.assert_allclose(corners[i], np.asarray(vertices)[face], atol=2e-6)
        finally:
            bm.free()

    def test_mixed_group_rejects_bad_face(self):
        vertices = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        for bad in ([0,1,1], [0,1,9], [0,1,2,3,1]):
            self.assertIsNone(prepare_recipient_faces(vertices, [[0,1,2,3], bad]))
        self.assertIsNone(prepare_recipient_faces(vertices, [[0,1,2],[0,1,2,3],[2,1,0]]))

    def test_convex_ngon_with_shared_triangle(self):
        vertices = [(0,0,0),(2,0,0),(3,1,0),(1,2,0),(0,1,0),(1,-1,.4)]
        faces = [[0,1,2,3,4],[1,0,5]]
        corners, normals, centers = prepare_recipient_faces(vertices, faces)
        actual = prepare_vertex_normals(len(vertices), faces, corners, normals)
        self.assertIsNotNone(actual)
        bm = bmesh_from_pydata(vertices, [], faces, normal_update=True)
        try:
            bm.verts.ensure_lookup_table()
            np.testing.assert_allclose(normals, [f.normal for f in bm.faces], atol=2e-6)
            np.testing.assert_allclose(centers, [f.calc_center_median() for f in bm.faces], atol=2e-6)
            np.testing.assert_allclose(actual, [v.normal for v in bm.verts], atol=1e-5, rtol=0)
        finally:
            bm.free()

    def test_ngon_rejects_nonplanar_concave_and_star_faces(self):
        vertices = [(0,0,0),(2,0,0),(3,1,0),(1,2,0),(0,1,0)]
        face = [[0,1,2,3,4]]
        self.assertIsNotNone(prepare_recipient_faces(vertices, face))
        nonplanar = vertices.copy()
        nonplanar[2] = (3,1,.1)
        self.assertIsNone(prepare_recipient_faces(nonplanar, face))
        concave = vertices.copy()
        concave[2] = (1,.5,0)
        self.assertIsNone(prepare_recipient_faces(concave, face))
        self.assertIsNone(prepare_recipient_faces(vertices, [[0,2,4,1,3]]))
