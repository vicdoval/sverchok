# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the shared BMesh remove_doubles helper."""
import unittest

from sverchok.utils.sv_bmesh_utils import remove_doubles


class RemoveDoublesEdgeDataTests(unittest.TestCase):
    def test_edge_only_data(self):
        verts = [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
        edges = [(0, 1), (1, 2)]
        v, e, f, data = remove_doubles(verts, edges, [], 0.001,
                                       edge_data=['first', 'second'])
        self.assertEqual(len(e), 2)
        self.assertEqual(data['edges'],
                         [['first', 'second'][i] for i in data['edge_init_index']])

    def test_vertex_and_edge_data_use_separate_domains(self):
        verts = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0, 0)]
        edges = [(0, 1), (1, 2)]
        v, e, f, data = remove_doubles(verts, edges, [], 0.001,
                                       vert_data=[10, 11, 12, 13],
                                       edge_data=[20, 21])
        self.assertEqual(len(v), 3)
        self.assertEqual(len(e), 2)
        self.assertEqual(data['edges'],
                         [[20, 21][i] for i in data['edge_init_index']])
        self.assertEqual(data['verts'],
                         [[10, 11, 12, 13][i] for i in data['vert_init_index']])
