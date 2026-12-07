# SPDX-License-Identifier: GPL-3.0-or-later
import os
from sverchok.core.socket_data import sv_set_socket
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
            # The scheduler normally copies output data into the input cache.
            # Direct process() calls must seed that cache after property updates.
            sv_set_socket(node.inputs['Vertices'], [v, v])
            sv_set_socket(node.inputs['Edges'], [[[0, 2], [4, 5]]])
            sv_set_socket(node.inputs['Polygons'], [[[2, 1, 0]], []])
            node.process()
            self.assertEqual([s.sv_get(deepcopy=False) for s in node.outputs], expected)
        sv_set_socket(node.inputs['Vertices'], [])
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
        sv_set_socket(node.inputs['Vertices'], [v])
        node.process()
        self.assertEqual(node.outputs['Vertices'].sv_get(deepcopy=False), [[v[0]], [v[1]]])
        self.assertEqual(node.outputs['Edges'].sv_get(), [[], []])
        self.assertEqual(node.outputs['Polygons'].sv_get(), [[], []])

    def test_only_mesh_index_linked(self):
        source, node, sink = [
            self.tree.nodes.new('SvSeparateMeshNodeMk2') for _ in range(3)]
        self.tree.links.new(source.outputs['Vertices'], node.inputs['Vertices'])
        self.tree.links.new(source.outputs['Edges'], node.inputs['Edges'])
        self.tree.links.new(node.outputs['Mesh Index'], sink.inputs['Edges'])
        sv_set_socket(node.inputs['Vertices'], [[(0, 0, 0), (1, 0, 0), (2, 0, 0)],
                                               [(3, 0, 0)]])
        sv_set_socket(node.inputs['Edges'], [[[0, 2]], []])
        node.process()
        self.assertEqual(node.outputs['Mesh Index'].sv_get(), [[0], [0], [1]])
