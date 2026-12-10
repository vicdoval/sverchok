# SPDX-License-Identifier: GPL-3.0-or-later
"""Delete Loose preserves both edge and polygon connectivity in Mesh mode."""
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportDeleteLooseTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_components_and_mesh(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            v = [[0.,0.,0.],[99.,99.,99.],[1.,0.,0.],[0.,1.,0.],[2.,0.,0.],[3.,0.,0.]]
            e = [[4,5]]
            f = [[0,2,3]]
            if numpy:
                v,e,f = np.asarray(v),np.asarray(e),np.asarray(f)
            for edges,faces in ((e,[]),([],f),(e,f),([],[])):
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new('SvDeleteLooseNode')
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    node.mesh_output_mode = 'BOTH'
                    if native:
                        self.source(node,'Mesh',[SvMesh(v,edges,faces)])
                    else:
                        self.source(node,'Vertices',[v])
                        self.source(node,'PolyEdge',[[*edges,*faces]])
                    for name in ('Mesh','Vertices','PolyEdge','VertsMask'):
                        self.sink(node,name)
                    node.process()
                    mesh = node.outputs['Mesh'].sv_get()[0]
                    mask = node.outputs['VertsMask'].sv_get()[0]
                    self.assertIs(mesh.vertices,node.outputs['Vertices'].sv_get()[0])
                    results.append((np.asarray(mesh.vertices).tolist(),mesh.edges,mesh.faces,mask))
                self.assertEqual(results[0],results[1])
                if len(edges) and len(faces):
                    self.assertEqual(results[1][1:],([[3,4]],[[0,1,2]],[True,False,True,True,True,True]))
