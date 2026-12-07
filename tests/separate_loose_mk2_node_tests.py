# SPDX-License-Identifier: GPL-3.0-or-later
import os
import bpy
from sverchok import old_nodes
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.separate_loose_mesh_mk2 import resolve_backend


class SeparateLooseNodeTests(EmptyTreeTestCase):
    def test_legacy_registration_and_socket_names(self):
        old_nodes.register_old('SvSeparateMeshNode')
        node = self.tree.nodes.new('SvSeparateMeshNode')
        self.assertEqual([s.name for s in node.inputs], ['Vertices', 'Poly Egde'])
        self.assertEqual([s.name for s in node.outputs], ['Vertices', 'Poly Egde'])
        # Historical one-connected-component passthrough retains unused points.
        from sverchok.utils.mesh.separate_loose_mesh import separate_loose_mesh
        v = [(i, 0, 0) for i in range(4)]
        e = [[1, 2]]
        result = separate_loose_mesh(v, e)
        self.assertIs(result[0][0], v)
        self.assertIs(result[1][0], e)

    def test_linked_sockets_and_backends(self):
        if os.environ.get('SEPARATE_LOOSE_REQUIRE_NUMBA') == '1':
            self.assertEqual(resolve_backend('NUMBA'), 'NUMBA')
        if os.environ.get('SEPARATE_LOOSE_EXPECT_FALLBACK') == '1':
            self.assertEqual(resolve_backend('NUMBA'), 'PYTHON')
        source, node, sink, index_sink, mesh_sink = [
            self.tree.nodes.new('SvSeparateMeshNodeMk2') for _ in range(5)]
        for name in ('Vertices', 'Edges', 'Polygons'):
            self.tree.links.new(source.outputs[name], node.inputs[name])
            self.tree.links.new(node.outputs[name], sink.inputs[name])
        for name, dest in zip(('Vertex Indices', 'Edge Indices', 'Polygon Indices'),
                              ('Vertices', 'Edges', 'Polygons')):
            self.tree.links.new(node.outputs[name], index_sink.inputs[dest])
        self.tree.links.new(node.outputs['Mesh Index'], mesh_sink.inputs['Edges'])
        v = [(i, 0, 0) for i in range(6)]
        source.outputs['Vertices'].sv_set([v, v])
        source.outputs['Edges'].sv_set([[[0, 2], [4, 5]]])
        source.outputs['Polygons'].sv_set([[[2, 1, 0]], []])
        expected = [
            [[v[0], v[1], v[2]], [v[3]], v[4:],
             [v[0], v[2]], [v[1]], [v[3]], v[4:]],
            [[[0, 2]], [], [[0, 1]], [[0, 1]], [], [], [[0, 1]]],
            [[[2, 1, 0]], [], [], [], [], [], []],
            [[0, 1, 2], [3], [4, 5], [0, 2], [1], [3], [4, 5]],
            [[0], [], [1], [0], [], [], [1]],
            [[0], [], [], [], [], [], []],
            [[0], [0], [0], [1], [1], [1], [1]]]
        for backend in ('PYTHON', 'NUMPY', 'NUMBA'):
            node.backend = backend
            node.process()
            self.assertEqual([s.sv_get(deepcopy=False) for s in node.outputs], expected)
        source.outputs['Vertices'].sv_set([])
        node.process()
        self.assertEqual([s.sv_get(deepcopy=False) for s in node.outputs], [[]]*7)

    def test_unlinked_topology(self):
        source, node, sink = [
            self.tree.nodes.new('SvSeparateMeshNodeMk2') for _ in range(3)]
        self.tree.links.new(source.outputs['Vertices'], node.inputs['Vertices'])
        self.tree.links.new(node.outputs['Vertices'], sink.inputs['Vertices'])
        self.tree.links.new(node.outputs['Edges'], sink.inputs['Edges'])
        self.tree.links.new(node.outputs['Polygons'], sink.inputs['Polygons'])
        v = [(0, 0, 0), (1, 0, 0)]
        source.outputs['Vertices'].sv_set([v])
        node.process()
        self.assertEqual(node.outputs['Vertices'].sv_get(), [[v[0]], [v[1]]])
        self.assertEqual(node.outputs['Edges'].sv_get(), [[], []])
        self.assertEqual(node.outputs['Polygons'].sv_get(), [[], []])
