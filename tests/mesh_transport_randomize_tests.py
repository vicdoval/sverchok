# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportRandomizeTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_seed_and_repeat_parity(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            v = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
            if not numpy:
                v = v.tolist()
            mesh = SvMesh(v,[[0,1],[1,2]],[[0,1,2]])
            results = []
            for native in (False,True):
                node = self.tree.nodes.new('SvRandomizeVerticesNode')
                node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                node.output_numpy = numpy
                self.source(node,'Mesh' if native else 'Vertices',[mesh] if native else [v])
                for name,data in (('RandomX',[[1.,2.,3.]]),('RandomY',[[0.5]]),
                                  ('RandomZ',[[2.]]),('Seed',[[7,9,11]])):
                    self.source(node,name,data)
                self.sink(node,'Vertices')
                if native:
                    self.sink(node,'Mesh')
                node.process()
                result = node.outputs['Vertices'].sv_get()
                self.assertEqual(len(result),3)
                results.append(result)
                if native:
                    for m,verts in zip(node.outputs['Mesh'].sv_get(),result):
                        self.assertIs(m.vertices,verts)
                        self.assertIs(m.edges,mesh.edges)
                        self.assertIs(m.faces,mesh.faces)
            np.testing.assert_array_equal(results[0],results[1])
            np.testing.assert_array_equal(v,[[0,0,0],[1,0,0],[0,1,0]])
