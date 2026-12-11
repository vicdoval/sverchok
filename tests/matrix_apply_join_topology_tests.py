# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the existing matrix application kernel."""
import unittest
import numpy as np
from mathutils import Matrix
from sverchok.nodes.matrix.apply_and_join import join_meshes, apply_matrices


class MatrixApplyJoinTopologyTests(unittest.TestCase):
    def test_offsets_include_meshes_without_topology(self):
        for numpy in (False, True):
            vertices = [[(0.,0.,0.)], [(1.,0.,0.),(2.,0.,0.)],
                        [(3.,0.,0.),(3.,1.,0.),(3.,0.,1.)], [(4.,0.,0.),(4.,1.,0.)]]
            edges = [[], [[0,1]], [], [[0,1]]]
            faces = [[], [], [[0,1,2]], []]
            if numpy:
                vertices = [np.asarray(v) for v in vertices]
                edges = [np.asarray(e,dtype=int).reshape(-1,2) for e in edges]
                faces = [np.asarray(f,dtype=int).reshape(-1,3) for f in faces]
            v,e,f = join_meshes(vertices=vertices,edges=edges,polygons=faces)
            self.assertEqual(len(v),8)
            self.assertEqual([list(row) for row in e],[[1,2],[6,7]])
            self.assertEqual([list(row) for row in f],[[3,4,5]])

    def test_apply_matrix_groups_numpy_topology(self):
        v = [(0.,0.,0.),(1.,0.,0.),(0.,1.,0.)]
        e = np.array([[0,1],[1,2],[2,0]])
        f = np.array([[0,1,2]])
        for implementation in ('Python','NumPy'):
            verts,edges,faces = apply_matrices(
                vertices=v,edges=e,polygons=f,
                matrices=[Matrix.Identity(4),Matrix.Translation((0,0,1))],
                implementation=implementation)
            np.testing.assert_allclose(verts,[*v,*[(a,b,c+1) for a,b,c in v]])
            self.assertEqual([list(row) for row in edges],[[0,1],[1,2],[2,0],[3,4],[4,5],[5,3]])
            self.assertEqual([list(row) for row in faces],[[0,1,2],[3,4,5]])
