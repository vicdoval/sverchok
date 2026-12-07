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
            self.assertEqual([s.sv_get(deepcopy=False) for s in list(node.outputs)[:7]], expected)
        sv_set_socket(node.inputs['Vertices'], [])
        node.process()
        self.assertEqual([s.sv_get(deepcopy=False) for s in list(node.outputs)[:7]], [[]]*7)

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

    def test_numpy_output_switch(self):
        import numpy as np
        source, node, sink = [
            self.tree.nodes.new('SvSeparateMeshNodeMk2') for _ in range(3)]
        self.assertEqual(node.backend, 'NUMPY')
        self.assertFalse(node.numpy_output)
        for name in ('Vertices', 'Edges', 'Polygons'):
            self.tree.links.new(source.outputs[name], node.inputs[name])
            self.tree.links.new(node.outputs[name], sink.inputs[name])
        v = np.arange(12, dtype=np.float64).reshape(4, 3)
        e = np.array([[0, 2]], dtype=np.intp)
        p = np.empty((0, 3), dtype=np.intp)
        for native in (True, False):
            node.numpy_output = native
            for name, value in zip(('Vertices', 'Edges', 'Polygons'), (v, e, p)):
                sv_set_socket(node.inputs[name], [value])
            node.process()
            parts = node.outputs['Vertices'].sv_get(deepcopy=False)
            self.assertEqual(len(parts), 3)
            self.assertEqual(isinstance(parts[0], np.ndarray), native)
            if native:
                np.testing.assert_array_equal(parts[0], v[[0, 2]])
                self.assertFalse(np.shares_memory(parts[0], v))
                self.assertEqual(node.outputs['Edges'].sv_get()[1].shape, (0, 2))
                self.assertEqual(node.outputs['Polygons'].sv_get()[0].shape, (0, 0))
            else:
                self.assertEqual(parts[0], v[[0, 2]].tolist())

    def test_group_by_mesh_and_isolated_options(self):
        source, node, sink, index_sink = [
            self.tree.nodes.new('SvSeparateMeshNodeMk2') for _ in range(4)]
        self.assertFalse(node.group_by_mesh)
        self.assertTrue(node.include_isolated)
        for name in ('Vertices', 'Edges', 'Polygons'):
            self.tree.links.new(source.outputs[name], node.inputs[name])
            self.tree.links.new(node.outputs[name], sink.inputs[name])
        self.tree.links.new(node.outputs['Vertex Indices'], index_sink.inputs['Edges'])
        self.tree.links.new(node.outputs['Mesh Index'], index_sink.inputs['Polygons'])
        v = [(i, 0, 0) for i in range(4)]
        for backend in ('PYTHON', 'NUMPY', 'NUMBA', 'AUTO'):
            node.backend = backend
            node.group_by_mesh = True
            node.include_isolated = False
            for name, value in zip(('Vertices', 'Edges', 'Polygons'),
                                   ([v, v, []], [[[1, 3]], [], []], [[], [], []])):
                sv_set_socket(node.inputs[name], value)
            node.process()
            self.assertEqual(node.outputs['Vertices'].sv_get(), [[[v[1], v[3]]], [], []])
            self.assertEqual(node.outputs['Edges'].sv_get(), [[[[0, 1]]], [], []])
            self.assertEqual(node.outputs['Polygons'].sv_get(), [[[]], [], []])
            self.assertEqual(node.outputs['Vertex Indices'].sv_get(), [[[1, 3]], [], []])
            self.assertEqual(node.outputs['Mesh Index'].sv_get(), [[[0]], [], []])
        node.group_by_mesh = False
        for name, value in zip(('Vertices', 'Edges', 'Polygons'),
                               ([v, v, []], [[[1, 3]], [], []], [[], [], []])):
            sv_set_socket(node.inputs[name], value)
        node.process()
        self.assertEqual(node.outputs['Vertex Indices'].sv_get(), [[1, 3]])
        self.assertEqual(node.outputs['Mesh Index'].sv_get(), [[0]])

    def test_analysis_sockets(self):
        import numpy as np
        source, node, sink = [
            self.tree.nodes.new('SvSeparateMeshNodeMk2') for _ in range(3)]
        self.tree.links.new(source.outputs['Vertices'], node.inputs['Vertices'])
        self.tree.links.new(source.outputs['Edges'], node.inputs['Edges'])
        self.tree.links.new(node.outputs['Vertex Component ID'], sink.inputs['Edges'])
        self.tree.links.new(node.outputs['Part Count'], sink.inputs['Polygons'])
        v = [(i, 0, 0) for i in range(4)]
        for backend in ('PYTHON', 'NUMPY', 'NUMBA', 'AUTO'):
            for native in (False, True):
                for grouped in (False, True):
                    node.backend = backend
                    node.numpy_output = native
                    node.group_by_mesh = grouped
                    node.include_isolated = False
                    sv_set_socket(node.inputs['Vertices'], [v, v, []])
                    sv_set_socket(node.inputs['Edges'], [[[1, 3]], [], []])
                    node.process()
                    ids = node.outputs['Vertex Component ID'].sv_get(deepcopy=False)
                    if native:
                        self.assertTrue(all(isinstance(x, np.ndarray) for x in ids))
                        ids = [x.tolist() for x in ids]
                    self.assertEqual(ids, [[-1, 0, -1, 0], [-1]*4, []])
                    self.assertEqual(node.outputs['Part Count'].sv_get(), [[1], [0], [0]])

    def test_edge_connectivity_sockets(self):
        source, node, sink, analysis = [
            self.tree.nodes.new('SvSeparateMeshNodeMk2') for _ in range(4)]
        self.assertEqual(node.connectivity, 'VERTEX')
        self.tree.links.new(source.outputs['Vertices'], node.inputs['Vertices'])
        self.tree.links.new(source.outputs['Polygons'], node.inputs['Polygons'])
        self.tree.links.new(node.outputs['Vertices'], sink.inputs['Vertices'])
        self.tree.links.new(node.outputs['Polygons'], sink.inputs['Polygons'])
        self.tree.links.new(node.outputs['Vertex Component ID'], analysis.inputs['Edges'])
        self.tree.links.new(node.outputs['Part Count'], analysis.inputs['Polygons'])
        v = [(i, 0, 0) for i in range(5)]
        for backend in ('PYTHON', 'NUMPY', 'NUMBA', 'AUTO'):
            node.backend = backend
            for mode, count, ids in (
                    ('VERTEX', 1, [0]*5), ('EDGE', 2, [-2, 0, 0, 1, 1])):
                node.connectivity = mode
                sv_set_socket(node.inputs['Vertices'], [v])
                sv_set_socket(node.inputs['Polygons'], [[[0, 1, 2], [0, 3, 4]]])
                node.process()
                self.assertEqual(node.outputs['Part Count'].sv_get(), [[count]])
                self.assertEqual(node.outputs['Vertex Component ID'].sv_get(), [ids])
                self.assertEqual(len(node.outputs['Vertices'].sv_get()), count)
