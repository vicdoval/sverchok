# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression coverage for recipient normal preparation."""
import unittest
from unittest.mock import Mock
import numpy as np
from mathutils import Vector

from sverchok.nodes.modifier_make.adaptive_polygons_mk3 import RecipientNormalCache
from sverchok.utils.sv_bmesh_utils import bmesh_from_pydata


class RecipientNormalCacheTests(unittest.TestCase):
    def test_shared_vertices_evaluated_once(self):
        verts = [Mock(normal=Vector((0,0,1))) for _ in range(4)]
        for i, v in enumerate(verts):
            v.calc_shell_factor.return_value = i + 1
        cache = RecipientNormalCache(verts, True)
        np.testing.assert_allclose(cache.for_face([0,1,2]), [[0,0,1],[0,0,2],[0,0,3]])
        np.testing.assert_allclose(cache.for_face([2,1,3]), [[0,0,3],[0,0,2],[0,0,4]])
        for v in verts:
            v.calc_shell_factor.assert_called_once_with()

    def test_no_shell_factor_and_no_mutation(self):
        v = Mock(normal=Vector((1,2,3)))
        cache = RecipientNormalCache([v], False)
        result = cache.for_face([0])[0]
        self.assertIsNot(result, v.normal)
        np.testing.assert_allclose(result, v.normal)
        v.calc_shell_factor.assert_not_called()

    def test_real_bmesh_after_custom_normals(self):
        vertices = [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
        faces = [[0,1,2],[0,3,1]]
        bm = bmesh_from_pydata(vertices, [], faces, normal_update=True)
        try:
            bm.verts.ensure_lookup_table()
            bm.verts[0].normal = Vector((0,1,0))
            for shell in (False, True):
                cache = RecipientNormalCache(bm.verts, shell)
                for face in faces:
                    expected = [bm.verts[i].normal * (bm.verts[i].calc_shell_factor() if shell else 1)
                                for i in face]
                    np.testing.assert_allclose(cache.for_face(face), expected, atol=1e-7)
        finally:
            bm.free()
