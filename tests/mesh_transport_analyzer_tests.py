# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only mesh transport into existing analyzer kernels."""
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportAnalyzerTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_volume_groups(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            v = [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]
            f = [[0,2,1],[0,1,3],[0,3,2],[1,2,3]]
            if numpy:
                v,f = np.asarray(v),np.asarray(f)
            result = []
            for native in (False,True):
                node = self.tree.nodes.new('SvVolumeNodeMK3')
                node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                if native:
                    self.source(node,'Mesh',[SvMesh(v,[],f),SvMesh(v,[],f)])
                else:
                    self.source(node,'vertices',[v,v])
                    self.source(node,'polygons',[f,f])
                self.source(node,'groups_id',[[7],[7]])
                for out in node.outputs:
                    self.sink(node,out.name)
                node.process()
                result.append([out.sv_get() for out in node.outputs])
            self.assertEqual(result[0],result[1])
            np.testing.assert_allclose(result[1][0],[[1/6],[1/6]],rtol=1e-6)
            np.testing.assert_allclose(result[1][2],[[1/3]],rtol=1e-6)

    def test_edge_angles(self):
        self.tree.sv_process = False
        v = [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]
        e = [[0,1],[1,2],[2,0],[1,3],[3,0]]
        f = [[0,1,2],[1,0,3]]
        mesh = SvMesh(v,e,f)
        for signed in (False,True):
            for complement in (False,True):
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new('SvEdgeAnglesNode')
                    node.signed = signed
                    node.complement = complement
                    node.degenerated_mode = 'zero'
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    if native:
                        self.source(node,'Mesh',[mesh])
                    else:
                        for name,data in zip(('Vertices','Edges','Polygons'),(v,e,f)):
                            self.source(node,name,[data])
                    self.sink(node,'Angles')
                    node.process()
                    results.append(node.outputs['Angles'].sv_get())
                self.assertEqual(results[0],results[1])

    def test_bbox_input(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            v = [[-1.,-2.,-3.],[2.,4.,6.],[0.,0.,0.]]
            if numpy:
                v = np.asarray(v)
            for dims in ('2D','3D'):
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new('SvBBoxNodeMk3')
                    node.box_dimensions = dims
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    self.source(node,'Mesh' if native else 'Vertices',
                                [SvMesh(v)] if native else [v])
                    for name in ('Vertices','Edges','Mean','Center'):
                        self.sink(node,name)
                    node.process()
                    results.append([node.outputs[name].sv_get() for name in
                                    ('Vertices','Edges','Mean','Center')])
                self.assertEqual(results[0],results[1])
