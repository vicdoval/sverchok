# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounding Box produces its original wire geometry in Mesh mode."""
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportBBoxOutputTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_wire_box_and_auxiliary_outputs(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            v = [[-1.,-2.,-3.],[2.,4.,6.],[0.,0.,0.]]
            if numpy:
                v = np.asarray(v)
            for dims,count,edges in (('2D',4,4),('3D',8,12)):
                node = self.tree.nodes.new('SvBBoxNodeMk3')
                node.box_dimensions = dims
                node.mesh_input_mode = 'MESH'
                node.mesh_output_mode = 'BOTH'
                self.source(node,'Mesh',[SvMesh(v)])
                for name in ('Vertices','Edges','Mean','Center','Mesh'):
                    self.sink(node,name)
                node.process()
                m = node.outputs['Mesh'].sv_get()[0]
                self.assertEqual(len(m.vertices),count)
                self.assertEqual(len(m.edges),edges)
                self.assertEqual(m.faces,[])
                self.assertIs(m.vertices,node.outputs['Vertices'].sv_get()[0])
                self.assertIs(m.edges,node.outputs['Edges'].sv_get()[0])
                for name in ('Vertices','Edges','Mean','Center'):
                    self.tree.links.remove(node.outputs[name].links[0])
                node.mesh_output_mode = 'MESH'
                node.process()
                m = node.outputs['Mesh'].sv_get()[0]
                self.assertEqual((len(m.vertices),len(m.edges)),(count,edges))
