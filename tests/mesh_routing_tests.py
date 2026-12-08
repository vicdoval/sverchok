# SPDX-License-Identifier: GPL-3.0-or-later
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.update_system import prepare_input_data
from sverchok.core.mesh_socket_conversions import component_for_socket
from sverchok.core.sv_custom_exceptions import ImplicitConversionProhibited
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshRoutingTests(EmptyTreeTestCase):
    def test_switch_preserves_mesh_identity(self):
        self.tree.sv_process = False
        a = SvMesh([[0,0,0]])
        b = SvMesh([[1,0,0],[2,0,0]],[[0,1]])
        node = self.tree.nodes.new('SvSwitchNodeMK2')
        for name,mesh in (('A_0',a),('B_0',b)):
            src = self.tree.nodes.new('SvBoxNodeMk2')
            out = src.outputs['Mesh']
            out.sv_set([mesh])
            self.tree.links.new(out,node.inputs[name])
            prepare_input_data([out],[node.inputs[name]])
        node.sv_update()
        self.assertEqual(node.outputs[0].bl_idname,'SvMeshSocket')
        sink = self.tree.nodes.new('SvMeshDecomposeNode')
        self.tree.links.new(node.outputs[0],sink.inputs['Mesh'])
        for state,expected in (('True',a),('False',b)):
            node.switch_state = state
            node.process()
            self.assertIs(node.outputs[0].sv_get()[0],expected)
            prepare_input_data([node.outputs[0]],[sink.inputs['Mesh']])
            self.assertIs(sink.inputs['Mesh'].sv_get()[0],expected)
        self.assertEqual(component_for_socket(node.inputs['State']),'NONE')

    def test_switch_nested_groups(self):
        from sverchok.nodes.logic.switch_MK2 import switch_data
        a,b = SvMesh([[0,0,0]]),SvMesh([[1,0,0]])
        result = switch_data([True,False,True],[a,b],[b,a])
        self.assertEqual(len(result),3)
        for actual,expected in zip(result,[a,a,b]):
            self.assertIs(actual,expected)
