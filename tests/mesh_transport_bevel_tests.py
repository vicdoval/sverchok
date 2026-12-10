# SPDX-License-Identifier: GPL-3.0-or-later
"""Bevel keeps the existing geometry and selection semantics."""
import copy
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect, run_node


class MeshTransportBevelTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_bevel_parity(self):
        self.tree.sv_process = False
        box = self.tree.nodes.new('SvBoxNodeMk2')
        box.mesh_output_mode = 'MESH'
        self.sink(box,'Mesh')
        box.process()
        mesh = box.outputs['Mesh'].sv_get()[0]
        before = copy.deepcopy((mesh.vertices,mesh.edges,mesh.faces))
        for vertex_only in (False,True):
            results = []
            for native in (False,True):
                node = self.tree.nodes.new('SvBevelNodeMK2')
                node.vertexOnly = vertex_only
                node.offset_amounts = 0.1
                node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                if native:
                    self.source(node,'Mesh',[mesh])
                    self.sink(node,'Mesh')
                else:
                    for name,value in zip(('vertices','edges','polygons'),before):
                        self.source(node,name,[value])
                self.source(node,'FaceData',[[1,2,3,4,5,6]])
                self.source(node,'BevelFaceData',[[9]])
                names = ('vertices','edges','polygons','FaceData','NewPolys')
                for name in names:
                    self.sink(node,name)
                node.process()
                data = [node.outputs[name].sv_get() for name in names]
                results.append(data)
                if native:
                    out = node.outputs['Mesh'].sv_get()[0]
                    for obj,value in zip((out.vertices,out.edges,out.faces),data):
                        self.assertIs(obj,value[0])
                    for row in (*out.edges,*out.faces):
                        self.assertTrue(all(0 <= i < len(out.vertices) for i in row))
            self.assertEqual(results[0],results[1])
            self.assertEqual((mesh.vertices,mesh.edges,mesh.faces),before)
