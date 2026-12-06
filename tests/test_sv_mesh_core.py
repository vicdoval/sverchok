# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable mesh prototype tests: python3 tests/test_sv_mesh_core.py."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'utils' / 'mesh'))
from sv_mesh_core.mesh import SvMesh, compose_meshes, mesh_component


class MeshCoreTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        self.e = [[0, 1], [1, 2]]
        self.f = [[0, 1, 2], [0, 1, 2, 3]]
        self.mesh = SvMesh(self.v, self.e, self.f)

    def test_roundtrip(self):
        self.assertEqual(self.mesh.to_pydata(), (self.v.tolist(), self.e, self.f))
        self.assertEqual(self.mesh.faces.offsets.tolist(), [0, 3, 7])

    def test_immutable(self):
        self.v[0, 0] = 9
        self.e[0][0] = 3
        self.f[0][0] = 3
        self.assertEqual(self.mesh.vertices[0, 0], 0)
        self.assertEqual(self.mesh.edges[0, 0], 0)
        self.assertEqual(self.mesh.faces.indices[0], 0)
        for array in (self.mesh.vertices, self.mesh.edges, self.mesh.faces.indices,
                      self.mesh.faces.offsets):
            with self.assertRaises(ValueError):
                array.setflags(write=True)

    def test_copy_on_transform(self):
        other = self.mesh.with_vertices(self.mesh.vertices + 2)
        self.assertIs(other.edges, self.mesh.edges)
        self.assertIs(other.faces, self.mesh.faces)
        self.assertEqual(other.vertices[0, 0], 2)
        self.assertEqual(self.mesh.vertices[0, 0], 0)
        with self.assertRaises(ValueError):
            self.mesh.with_vertices([])

    def test_empty_and_wire(self):
        self.assertEqual(SvMesh([]).to_pydata(), ([], [], []))
        self.assertEqual(mesh_component([SvMesh(self.v, self.e)], 'FACES_OR_EDGES'), [self.e])
        self.assertEqual(mesh_component([self.mesh], 'FACES_OR_EDGES'), [self.f])
        self.assertEqual(mesh_component([SvMesh(self.v, faces=self.f)], 'EDGES'), [[]])

    def test_bad_topology(self):
        for e, f in (([[0, 5]], []), ([[0, -1]], []), ([[0.2, 1]], []),
                     ([], [[0, 1]]), ([], [[0, 1, 8]]), ([], [[0, 1, 2.5]])):
            with self.subTest(e=e, f=f), self.assertRaises(ValueError):
                SvMesh(self.v, e, f)

    def test_nested_and_isolated(self):
        meshes = compose_meshes([[self.v], [self.v, self.v]], [[self.e], [self.e, self.e]],
                                [[self.f], [self.f, self.f]])
        self.assertEqual([len(x) for x in meshes], [1, 2])
        result = mesh_component(meshes, 'FACES')
        result[0][0][0][0] = 99
        self.assertEqual(mesh_component(meshes, 'FACES')[0][0], self.f)
        self.assertEqual(mesh_component([[], [self.mesh]], 'EDGES'), [[], [self.e]])

    def test_compose_strict_matching(self):
        with self.assertRaises(ValueError):
            compose_meshes([self.v, self.v], [self.e])
        self.assertEqual(len(compose_meshes([[]])), 1)
        self.assertEqual(compose_meshes([]), [])


if __name__ == '__main__':
    unittest.main()
