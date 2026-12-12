# SPDX-License-Identifier: GPL-3.0-or-later
"""Adaptive Polygons output regressions."""
import unittest
import numpy as np

from sverchok.nodes.modifier_make.adaptive_polygons_mk3 import join


class AdaptivePolygonsOutputTests(unittest.TestCase):
    def test_join_numpy_edges_and_ragged_faces(self):
        v = [np.zeros((4,3)), [[1,0,0],[1,1,0],[1,1,1]]]
        e = [np.array([[0,1],[1,2]]), [(0,2)]]
        f = [[[0,1,2],[0,1,2,3]], np.array([[0,1,2]])]
        for output_numpy in (False, True):
            vertices, edges, faces = join(v,e,f,output_numpy)
            self.assertEqual(len(vertices[0]), 7)
            self.assertEqual([list(x) for x in edges[0]], [[0,1],[1,2],[4,6]])
            self.assertEqual(faces[0], [[0,1,2],[0,1,2,3],[4,5,6]])
            self.assertEqual(isinstance(vertices[0], np.ndarray), output_numpy)

    def test_unlinked_topology(self):
        vertices, edges, faces = join([np.zeros((1,3)),np.ones((2,3))],[],[],True)
        np.testing.assert_array_equal(vertices[0], [[0,0,0],[1,1,1],[1,1,1]])
        self.assertEqual(edges, [])
        self.assertEqual(faces, [])

    def test_join_preserves_legacy_edge_row_types(self):
        v = [np.zeros((3,3)), np.zeros((3,3))]
        e = [np.array([[0,1],[1,2]]), [[0,2]]]
        _, edges, _ = join(v,e,[],False)
        self.assertEqual(edges[0], [[0,1],[1,2],(3,5)])
        _, edges, _ = join(v,e,[],True,True)
        np.testing.assert_array_equal(edges[0], [[0,1],[1,2],[3,5]])
