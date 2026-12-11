# SPDX-License-Identifier: GPL-3.0-or-later
"""UV Connection is a topology generator, not a mesh consumer."""
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportUVConnectTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_grid_modes_and_multiple_inputs(self):
        self.tree.sv_process = False
        rows = [[(i,j,0.) for i in range(4)] for j in range(3)]
        for direction in ('U_dir','V_dir'):
            for output_type in ('Edges','Pols'):
                for slicing in (False,True):
                    for grouped in (False,True):
                        node = self.tree.nodes.new('LineConnectNodeMK3')
                        node.direction = direction
                        node.output_type = output_type
                        node.slice_polygons = slicing
                        node.mesh_output_mode = 'BOTH'
                        self.assertNotIn('Mesh',node.inputs)
                        self.source(node,node.inputs[0].name,[rows,rows] if grouped else rows)
                        names = ('vertices','edges','polygons')
                        for name in (*names,'Mesh'):
                            self.sink(node,name)
                        node.process()
                        v,e,f = [node.outputs[name].sv_get() for name in names]
                        meshes = node.outputs['Mesh'].sv_get()
                        self.assertEqual(len(meshes),len(v))
                        self.assertGreater(len(meshes),0)
                        for i,mesh in enumerate(meshes):
                            self.assertIs(mesh.vertices,v[i])
                            if output_type == 'Edges':
                                self.assertIs(mesh.edges,e[i])
                                self.assertEqual(mesh.faces,[])
                            else:
                                self.assertIs(mesh.faces,f[i])
                                self.assertEqual(mesh.edges,[])
                            for row in (*mesh.edges,*mesh.faces):
                                self.assertTrue(all(0 <= j < len(mesh.vertices) for j in row))
                        for name in names:
                            self.tree.links.remove(node.outputs[name].links[0])
                        node.mesh_output_mode = 'MESH'
                        node.process()
                        self.assertEqual(len(node.outputs['Mesh'].sv_get()),len(meshes))

    def test_dynamic_row_sockets(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('LineConnectNodeMK3')
        row_a = [(0,0,0),(1,0,0),(2,0,0)]
        row_b = [(0,1,0),(1,1,0),(2,1,0)]
        self.source(node,node.inputs[0].name,[row_a])
        node.sv_update()
        self.assertGreaterEqual(len(node.inputs),2)
        self.source(node,node.inputs[1].name,[row_b])
        node.sv_update()
        node.mesh_output_mode = 'MESH'
        self.sink(node,'Mesh')
        node.output_type = 'Edges'
        node.direction = 'V_dir'
        node.process()
        meshes = node.outputs['Mesh'].sv_get()
        self.assertEqual(len(meshes),3)
        for mesh in meshes:
            self.assertEqual(len(mesh.vertices),2)
            self.assertEqual(len(mesh.edges),1)
