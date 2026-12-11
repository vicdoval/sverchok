# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
import numpy as np
from sverchok.utils.mesh.adaptive_polygons_recipient import prepare_dense_faces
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
