# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable mesh prototype tests: python3 tests/test_sv_mesh_core.py."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'utils' / 'mesh'))
from sv_mesh_core.mesh import SvMesh, compose_meshes, mesh_component
from sv_mesh_core.adapters import mesh_components, pack_components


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
        self.assertTrue(other.shares_topology(self.mesh))
        self.assertIsNot(other.edges, self.mesh.edges)
        self.assertIsNot(other.faces, self.mesh.faces)
        self.assertTrue(np.shares_memory(other.edges, self.mesh.edges))
        self.assertTrue(np.shares_memory(other.faces.indices, self.mesh.faces.indices))
        self.assertTrue(np.shares_memory(other.faces.offsets, self.mesh.faces.offsets))
        self.assertEqual(other.vertices[0, 0], 2)
        self.assertEqual(self.mesh.vertices[0, 0], 0)
        with self.assertRaises(ValueError):
            self.mesh.with_vertices([])

    def test_metadata_isolation(self):
        expected = self.mesh.to_pydata()
        other = self.mesh.with_vertices(self.mesh.vertices + 2)
        for getter in (lambda m: m.vertices, lambda m: m.edges,
                       lambda m: m.faces.indices, lambda m: m.faces.offsets):
            first = getter(self.mesh)
            original_shape = first.shape
            first.shape = (first.size, 1)
            first.dtype = np.uint8
            fresh = getter(self.mesh)
            self.assertEqual(fresh.shape, original_shape)
            if isinstance(first.base, np.ndarray):
                first.base.shape = (first.base.size, 1)
                self.assertEqual(fresh.shape, original_shape)
            with self.assertRaises(ValueError):
                fresh.setflags(write=True)
        self.assertEqual(self.mesh.to_pydata(), expected)
        self.assertEqual(other.to_pydata()[1:], expected[1:])
        self.assertTrue(other.shares_topology(self.mesh))

    def test_adapter_copy_policy_and_groups(self):
        data = [[self.mesh], [], [self.mesh]]
        expected = self.mesh.to_pydata()
        v, e, f = mesh_components(data)
        self.assertEqual(v[1], [])
        v[0][0][0][0] = 90
        e[0][0][0][0] = 3
        f[0][0][0][0] = 3
        self.assertEqual(self.mesh.to_pydata(), expected)
        self.assertEqual(v[2][0], expected[0])
        v, e, f = mesh_components(data, representation='NUMPY_COPY', flatten=True)
        v[0][0, 0] = 10
        e[0][0, 0] = 3
        f[0].indices[0] = 3
        self.assertEqual(self.mesh.to_pydata(), expected)
        self.assertEqual(v[1].tolist(), expected[0])
        v, e, f = mesh_components(data, representation='NUMPY_READONLY', flatten=True)
        self.assertTrue(np.shares_memory(v[0], self.mesh.vertices))
        self.assertTrue(np.shares_memory(f[0].indices, self.mesh.faces.indices))
        self.assertFalse(e[0].flags.writeable)
        with self.assertRaises(ValueError):
            f[0].indices[0] = 3
        self.assertEqual(pack_components([expected[0]], [], [], omitted_empty=True)[0].to_pydata(),
                         (expected[0], [], []))
        with self.assertRaises(ValueError):
            pack_components([expected[0]], [], [])
        with self.assertRaises(ValueError):
            mesh_components(data, representation='UNKNOWN')

    def test_dense_face_view_and_fallback(self):
        mesh = SvMesh(self.v, self.e, [[0, 1, 2], [0, 2, 3]])
        changed = mesh.with_vertices(self.v + 2)
        dense = changed.uniform_face_indices()
        self.assertEqual(dense.tolist(), [[0, 1, 2], [0, 2, 3]])
        self.assertTrue(np.shares_memory(dense, mesh.faces.indices))
        self.assertFalse(dense.flags.writeable)
        with self.assertRaises(ValueError):
            dense.setflags(write=True)
        dense.shape = (6,)
        self.assertEqual(changed.uniform_face_indices().shape, (2, 3))
        self.assertIsNone(self.mesh.uniform_face_indices())
        self.assertIsNone(SvMesh(self.v).uniform_face_indices())
        v, e, f = mesh_components([[mesh], [self.mesh], []],
                                  representation='NUMPY_DENSE_READONLY')
        self.assertTrue(np.shares_memory(v[0][0], mesh.vertices))
        self.assertTrue(np.shares_memory(f[0][0], mesh.faces.indices))
        self.assertEqual(f[1][0], self.f)
        self.assertEqual(f[2], [])

    def test_empty_and_wire(self):
        self.assertEqual(SvMesh([]).to_pydata(), ([], [], []))
        self.assertEqual(mesh_component([SvMesh(self.v, self.e)], 'FACES_OR_EDGES'), [self.e])
        self.assertEqual(mesh_component([self.mesh], 'FACES_OR_EDGES'), [self.f])
        self.assertEqual(mesh_component([SvMesh(self.v, faces=self.f)], 'EDGES'), [[]])

    def test_dense_list_face_packing(self):
        for rows in ([[0,1,2],[0,2,3]], [(0,1,2,3),(3,2,1,0)],
                     [np.array([0,1,2],dtype=np.int32), np.array([0,2,3])],
                     [[0,1,2],[0,1,2,3]]):
            mesh = SvMesh(self.v, faces=rows)
            self.assertEqual(mesh.faces.to_list(),[list(row) for row in rows])
            self.assertEqual(mesh.faces.indices.tolist(),[int(i) for row in rows for i in row])
        for rows in ([[0,1,2.0]], [[0,1,2],[0,1,2.0]],
                     [[0,1,2],[0,1,2,3.0]], [[0,1,2],[0,1,4]],
                     [[0,1],[1,2]], [[True,False,True],[0,1,2]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                SvMesh(self.v, faces=rows)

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
