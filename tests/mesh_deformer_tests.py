# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshDeformerTests(EmptyTreeTestCase):
    def test_native_deformers_share_topology(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[1,0,0],[0,1,0]], [[0,1]], [[0,1,2]])
        original = mesh.to_pydata()
        for kind, properties in (
            ('SvMoveNodeMk3', {'movement_vectors':(1,2,3)}),
            ('SvScaleNodeMk3', {'scale':(2,3,4)}),
            ('SvRotationNodeMk3', {'angle_':45})):
            for numpy in (False, True):
                old, new = [self.tree.nodes.new(kind) for _ in range(2)]
                old.mesh_input_mode = old.mesh_output_mode = 'COMPONENTS'
                for node,name,data,out in ((old,'Vertices',[original[0]],'Vertices'),
                                           (new,'Mesh',[mesh],'Mesh')):
                    node.output_numpy = numpy
                    for prop,value in properties.items():
                        setattr(node,prop,value)
                    src = self.tree.nodes.new('NodeReroute')
                    dst = self.tree.nodes.new('NodeReroute')
                    self.tree.links.new(src.outputs[0],node.inputs[name])
                    self.tree.links.new(node.outputs[out],dst.inputs[0])
                    sv_set_socket(node.inputs[name],data)
                    node.process()
                result = new.outputs['Mesh'].sv_get()[0]
                self.assertTrue(result.shares_topology(mesh))
                np.testing.assert_allclose(result.vertices,old.outputs['Vertices'].sv_get()[0],atol=1e-6)
                self.assertEqual(mesh.to_pydata(),original)
                if kind == 'SvRotationNodeMk3':
                    identifier = new.inputs['Mesh'].identifier
                    new.mode = 'EULER'
                    self.assertEqual(new.inputs['Mesh'].identifier,identifier)
                    self.assertTrue(new.inputs['Mesh'].is_linked)

    def test_vertex_count_change_rejected(self):
        from sverchok.nodes.transforms.move_mk3 import move_meshes
        from sverchok.data_structure import list_match_func
        from sverchok.utils.nodes_mixins.mesh_deformer import deform_mesh_tree
        mesh = SvMesh([[0,0,0],[1,0,0]], [[0,1]])
        with self.assertRaisesRegex(ValueError,'vertex count'):
            deform_mesh_tree([mesh], [[[ [1,0,0],[2,0,0],[3,0,0] ]], [[1]]],
                             ['REPEAT',False],move_meshes,list_match_func['REPEAT'],[3,3,2])
