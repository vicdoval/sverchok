# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact ordering and metadata regressions for batched GRID topology."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'utils' / 'mesh'))
from sv_mesh_core import merge


def normalized(out):
    return tuple(x.to_list() if hasattr(x, 'to_list') else
                 x.tolist() if isinstance(x, np.ndarray) else x for x in out)


def scalar_edge_union(existing, explicit, count, output_numpy):
    rows = merge.mesh_edges([], list(existing) + explicit.tolist())
    return np.asarray(rows, dtype=np.intp).reshape(-1, 2) if output_numpy else rows


class MergeGridTopologyBatchesTests(unittest.TestCase):
    def test_edge_union_matches_scalar_order(self):
        rng = np.random.default_rng(42)
        for size in (0, 1, 500):
            a = rng.integers(0, 30, size=(size, 2))
            b = rng.integers(0, 30, size=(size, 2))
            for arrays in (False, True):
                actual = merge._merge_edge_pairs(a, b, 30, arrays)
                expected = scalar_edge_union(a, b, 30, arrays)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(isinstance(actual, np.ndarray), arrays)

    def test_full_weld_matches_scalar_edge_union(self):
        vertices = np.array([(0,0,0),(1,0,0),(1,1,0),(0,1,0),
                             (0,0,0),(1,0,0),(2,0,0)], dtype=np.float32)
        edges = [[4,5],[1,0],[0,4],[-1,5],[2,3],[3,2]]
        for faces in ([[0,1,2,3],[4,5,2,3],[3,2,1,0]],
                      [[0,1,2],[4,5,2,3],[0,1,2,0,3]],
                      [[0,1],[4,5],[2,3]], []):
            for arrays in (False, True):
                kwargs = dict(edges=edges, face_data=list(range(len(faces))),
                              vert_data=list(range(len(vertices))),
                              edge_data=list(range(len(edges))),
                              output_numpy=arrays, output_mesh_data=True,
                              backend='GRID_PY')
                with patch.object(merge, '_merge_edge_pairs', scalar_edge_union):
                    expected = normalized(merge.merge_by_distance(vertices, faces, .001, **kwargs))
                actual = normalized(merge.merge_by_distance(vertices, faces, .001, **kwargs))
                self.assertEqual(actual, expected)
                self.assertEqual(len(actual[1]), len(actual[9]))
                self.assertEqual(len(actual[2]), len(actual[10]))

    def test_dense_face_origins_with_duplicates_and_collapsed_faces(self):
        v = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,0)]
        p = np.array([[0,1,2,3],[3,2,1,4],[0,4,1,2]])
        result = normalized(merge.merge_by_distance(
            v, p, .001, edges=[[0,1],[4,1],[-1,4],[2,3]],
            face_data=['first','duplicate','collapsed'],
            edge_data=['a','b','c','d'], backend='GRID_PY',
            output_mesh_data=True, output_numpy=True))
        self.assertEqual(result[10], [[0,1],[2]])
        self.assertEqual(result[3], ['first','collapsed'])
        self.assertEqual(result[9][0], [0,1])
        self.assertEqual(result[7][0], 'a')
        self.assertEqual(p.tolist(), [[0,1,2,3],[3,2,1,4],[0,4,1,2]])

    def test_explicit_edge_validation(self):
        remap = np.arange(4, dtype=np.intp)
        for malformed in ([[0,1,2]], [[0,1],[2]], [0,1]):
            with self.assertRaises(ValueError):
                merge._remap_explicit_edges(malformed, remap, 4)
        for invalid in ([[0,4]], [[-5,0]]):
            with self.assertRaises(IndexError):
                merge._remap_explicit_edges(invalid, remap, 4)
        np.testing.assert_array_equal(merge._remap_explicit_edges([[-1,-4]],remap,4),
                                      [[3,0]])


    def test_first_source_matches_full_origin_groups(self):
        vertices = np.array([(0,0,0),(1,0,0),(1,1,0),(0,1,0),
                             (0,0,0),(1,0,0),(2,0,0)], dtype=np.float32)
        edges = [[4,5],[1,0],[0,4],[-1,5],[2,3],[3,2]]
        for faces in ([[0,1,2,3],[4,5,2,3],[3,2,1,0]],
                      [[0,1,2],[4,5,2,3],[0,1,2,0,3]],
                      [[0,1],[4,5],[2,3]], []):
            for arrays in (False, True):
                for explicit in (edges, []):
                    kwargs = dict(edges=explicit, face_data=list(range(len(faces))),
                                  output_numpy=arrays, backend='GRID_PY')
                    full = normalized(merge.merge_by_distance(
                        vertices, faces, .001, output_mesh_data=True, **kwargs))
                    first = normalized(merge.merge_by_distance(
                        vertices, faces, .001,
                        first_source_domains=('vertices','edges','faces'), **kwargs))
                    self.assertEqual(full[:6], first[:6])
                    self.assertEqual(first[6:], tuple(
                        [g[0] if g else -1 for g in groups] for groups in full[8:11]))

    def test_first_source_domain_selection_and_validation(self):
        v = [(0,0,0),(1,0,0),(0,1,0),(0,0,0)]
        p = [[0,1,2],[3,1,2]]
        kw = dict(backend='GRID_PY', output_edges=False, output_polygons=False,
                  output_face_data=False, output_doubles=False, output_mask=False)
        out = normalized(merge.merge_by_distance(
            v,p,.001,first_source_domains=('vertices',),**kw))
        self.assertEqual(out[1:3], ([],[]))
        self.assertEqual(out[6:], ([0,1,2],[],[]))
        out = normalized(merge.merge_by_distance(
            v,p,.001,first_source_domains=('faces',),**kw))
        self.assertEqual(out[1],[])
        self.assertEqual(out[2],[[0,1,2]])
        self.assertEqual(out[6:], ([],[],[0]))
        with self.assertRaises(ValueError):
            merge.merge_by_distance(v,p,.001,first_source_domains=('bad',),**kw)
        with self.assertRaises(ValueError):
            merge.merge_by_distance(v,p,.001,first_source_domains=('faces',),
                                    output_mesh_data=True,**kw)

    def test_first_source_polyedge_wire_and_mask(self):
        v = [(0,0,0),(1,0,0),(0,0,0),(1,0,0)]
        e = [[0,1],[2,3],[2,0]]
        kw = dict(backend='GRID_PY', edge_data_from_poly=True, mask=[1,1,0,1])
        full = normalized(merge.merge_by_distance(v,e,.001,output_mesh_data=True,**kw))
        first = normalized(merge.merge_by_distance(
            v,e,.001,first_source_domains=('vertices','edges','faces'),**kw))
        self.assertEqual(first[:6], full[:6])
        self.assertEqual(first[6:], tuple(
            [g[0] if g else -1 for g in groups] for groups in full[8:11]))
