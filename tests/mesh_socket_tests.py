# SPDX-License-Identifier: GPL-3.0-or-later
from types import SimpleNamespace
from sverchok.core.update_system import prepare_input_data
from sverchok.core.mesh_socket_conversions import component_for_socket
from sverchok.core.sv_custom_exceptions import ImplicitConversionProhibited
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh, mesh_component


class MeshSocketTests(EmptyTreeTestCase):
    def create(self, type_name):
        return self.tree.nodes.new(type_name)

    def box(self):
        box = self.create('SvBoxNodeMk2')
        box.mesh_output_mode = 'MESH'
        return box

    def transfer(self, output, input_socket):
        if not input_socket.is_linked:
            self.tree.links.new(output, input_socket)
        prepare_input_data([output], [input_socket])
        return input_socket.sv_get(deepcopy=False)

    def test_box_legacy_viewer_and_modes(self):
        box = self.box()
        viewer = self.create('SvMeshViewer')
        mesh_socket = box.outputs['Mesh']
        self.assertFalse(mesh_socket.hide)
        self.assertTrue(box.outputs['Vers'].hide)
        for name in ('vertices', 'edges', 'faces'):
            self.tree.links.new(mesh_socket, viewer.inputs[name])
        box.process()
        mesh = mesh_socket.sv_get()[0]
        self.assertIsInstance(mesh, SvMesh)
        self.assertEqual((len(mesh.vertices), len(mesh.edges), len(mesh.faces)), (8, 12, 6))
        for name, component in (('vertices', 'VERTICES'), ('edges', 'EDGES'), ('faces', 'FACES')):
            self.assertEqual(self.transfer(mesh_socket, viewer.inputs[name]), mesh_component([mesh], component))
        box.mesh_output_mode = 'COMPONENTS'
        self.assertTrue(mesh_socket.is_linked)
        self.assertFalse(mesh_socket.hide)
        self.assertFalse(box.outputs['Vers'].hide)
        box.mesh_output_mode = 'BOTH'
        self.assertFalse(box.outputs['Edgs'].hide)

    def test_compose_decompose_and_nested(self):
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        compose = self.create('SvMeshComposeNode')
        decompose = self.create('SvMeshDecomposeNode')
        viewer = self.create('SvMeshViewer')
        for src, dst in (('Vers', 'Vertices'), ('Edgs', 'Edges'), ('Pols', 'Faces')):
            self.tree.links.new(box.outputs[src], compose.inputs[dst])
        self.tree.links.new(compose.outputs['Mesh'], decompose.inputs['Mesh'])
        self.tree.links.new(decompose.outputs['Faces'], viewer.inputs['faces'])
        for mode in ('FLAT', 'NONE', 'JOIN'):
            box.correct_output = mode
            box.process()
            for src, dst in (('Vers', 'Vertices'), ('Edgs', 'Edges'), ('Pols', 'Faces')):
                self.transfer(box.outputs[src], compose.inputs[dst])
            compose.process()
            meshes = self.transfer(compose.outputs['Mesh'], decompose.inputs['Mesh'])
            decompose.process()
            self.assertEqual(decompose.outputs['Faces'].sv_get(), mesh_component(meshes, 'FACES'))

    def test_reject_numeric_and_manual_override(self):
        box = self.box()
        viewer = self.create('SvMeshViewer')
        target = viewer.inputs['material_idx']
        self.tree.links.new(box.outputs['Mesh'], target)
        box.outputs['Mesh'].sv_set([SvMesh([[0, 0, 0]])])
        with self.assertRaises(ImplicitConversionProhibited):
            self.transfer(box.outputs['Mesh'], target)
        # Explicit semantic override also covers otherwise unrecognised sockets.
        target.mesh_component = 'FACES'
        self.assertEqual(self.transfer(box.outputs['Mesh'], target), [[]])

    def test_aliases_and_semantics(self):
        for kind, name, expected in (
                ('SvVerticesSocket', 'Verts A', 'VERTICES'),
                ('SvVerticesSocket', 'Vers', 'VERTICES'),
                ('SvStringsSocket', 'Polys A', 'FACES'),
                ('SvStringsSocket', 'Faces Cutter', 'FACES'),
                ('SvStringsSocket', 'EdgesA', 'EDGES'),
                ('SvStringsSocket', 'edges0', 'EDGES'),
                ('SvStringsSocket', 'edg_pol', 'FACES_OR_EDGES'),
                ('SvStringsSocket', 'EdgeMask', 'NONE'),
                ('SvStringsSocket', 'FaceData', 'NONE'),
                ('SvStringsSocket', 'Distance', 'NONE'),
                ('SvVerticesSocket', 'Direction', 'NONE')):
            with self.subTest(name=name):
                sock = SimpleNamespace(bl_idname=kind, name=name, mesh_component='AUTO',
                                       node=SimpleNamespace(bl_idname='TestNode'))
                self.assertEqual(component_for_socket(sock), expected)

    def test_list_join(self):
        a, b = self.box(), self.box()
        join = self.create('ListJoinNode')
        out = self.create('SvMeshDecomposeNode')
        self.tree.links.new(a.outputs['Mesh'], join.inputs[0])
        join.sv_update()
        self.tree.links.new(b.outputs['Mesh'], join.inputs[1])
        join.sv_update()
        self.tree.links.new(join.outputs[0], out.inputs[0])
        a.process()
        b.process()
        self.transfer(a.outputs['Mesh'], join.inputs[0])
        self.transfer(b.outputs['Mesh'], join.inputs[1])
        join.process()
        result = self.transfer(join.outputs[0], out.inputs[0])
        self.assertEqual(len(result), 2)
        self.assertIs(result[0], a.outputs['Mesh'].sv_get()[0])
        self.assertIs(result[1], b.outputs['Mesh'].sv_get()[0])
