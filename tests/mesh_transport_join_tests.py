# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh Join: mixed representations, matrix/group parity and socket links."""
import numpy as np
from mathutils import Matrix
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportJoinTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_join_group_and_matrix_parity(self):
        self.tree.sv_process = False
        a = SvMesh([[0,0,0],[1,0,0],[0,1,0]],[[0,1],[1,2],[2,0]],[[0,1,2]])
        b = SvMesh([[2,0,0],[3,0,0]],[[0,1]],[])
        for join in (False,True):
            for apply in (False,True):
                for mixed in (False,True):
                    results = []
                    for native in (False,True):
                        node = self.tree.nodes.new('SvMeshJoinNodeMK3')
                        node.mesh_join = join
                        node.matrixes_apply = apply
                        node.do_last_group_empty = True
                        node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                        node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                        node.sv_update()
                        for i,mesh in enumerate((a,b)):
                            if native and (not mixed or i==0):
                                self.source(node,f'mesh{i}',[mesh])
                            else:
                                for name,data in zip(('vertices','edges','polygons'),
                                                     (mesh.vertices,mesh.edges,mesh.faces)):
                                    self.source(node,f'{name}{i}',[data])
                            node.sv_update()
                            self.source(node,f'matrices{i}',[Matrix.Translation((0,0,i+1))])
                            node.sv_update()
                        names = ('vertices','edges','polygons','matrices','original_ids','ids')
                        for name in names:
                            self.sink(node,name)
                        if native:
                            self.sink(node,'Mesh')
                        node.process()
                        data = [node.outputs[name].sv_get() for name in names]
                        results.append(data)
                        if native:
                            for i,mesh in enumerate(node.outputs['Mesh'].sv_get()):
                                self.assertIs(mesh.vertices,data[0][i])
                                self.assertIs(mesh.edges,data[1][i])
                                self.assertIs(mesh.faces,data[2][i])
                    self.assertEqual(results[0],results[1])

    def test_mode_switch_preserves_links(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvMeshJoinNodeMK3')
        self.source(node,'vertices0',[[[0,0,0]]])
        node.sv_update()
        identifier = node.inputs['vertices0'].identifier
        node.mesh_input_mode = 'MESH'
        self.assertEqual(node.inputs['vertices0'].identifier,identifier)
        self.assertTrue(node.inputs['vertices0'].is_linked)
        self.source(node,'mesh0',[SvMesh([[1,0,0]])])
        node.mesh_input_mode = 'COMPONENTS'
        self.assertTrue(node.inputs['mesh0'].is_linked)
        self.assertTrue(node.inputs['vertices0'].is_linked)
