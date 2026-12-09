# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 1 deformers use unchanged kernels and borrow unchanged topology."""
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect, run_node


class MeshTransportDeformerTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_scale_and_rotate_parity(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            for matching in ('REPEAT','CYCLE','SHORT'):
                for kind,mode in (('SvScaleNodeMk3',None),('SvRotationNodeMk3','AXIS'),
                                  ('SvRotationNodeMk3','EULER'),('SvRotationNodeMk3','QUAT')):
                    v = [[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]
                    if numpy:
                        v = np.array(v,dtype=np.float32)
                    mesh = SvMesh(v,[[0,1],[1,2]],[[0,1,2]])
                    results = []
                    for native in (False,True):
                        node = self.tree.nodes.new(kind)
                        node.list_match = matching
                        node.output_numpy = numpy
                        node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                        node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                        if native:
                            self.source(node,'Mesh',[mesh])
                            self.sink(node,'Mesh')
                        else:
                            self.source(node,'Vertices',[v])
                        self.sink(node,'Vertices')
                        if mode:
                            node.mode = mode
                        # All per-vertex inputs match the vertex count so
                        # SHORT cannot truncate the original topology.
                        self.source(node,'Centers',[[(0.2,0.3,0.4)]*3])
                        if mode == 'AXIS':
                            self.source(node,'Axis',[[(0,0,1)]*3])
                            self.source(node,'Angle',[[20,40,60]])
                        elif mode == 'EULER':
                            for name,values in zip(('X','Y','Z'),([10,20,30],[0,15,20],[20,40,60])):
                                self.source(node,name,[values])
                        elif mode == 'QUAT':
                            for name,values in zip(('X','Y','Z','W'),([0,0,0],[0,0,0],[0.2,0.4,0.6],[1,1,1])):
                                self.source(node,name,[values])
                        else:
                            self.source(node,'Scale',[[(2,3,4)]*3])
                            self.source(node,'Strength',[[1,0.5,2]])
                        node.process()
                        result = node.outputs['Vertices'].sv_get()[0]
                        results.append(result)
                        if native:
                            output = node.outputs['Mesh'].sv_get()[0]
                            self.assertIs(output.vertices,result)
                            self.assertIs(output.edges,mesh.edges)
                            self.assertIs(output.faces,mesh.faces)
                    np.testing.assert_array_equal(results[0],results[1])
                    np.testing.assert_array_equal(v,[[1,0,0],[0,1,0],[0,0,1]])

    def test_rotate_mode_switch_preserves_mesh_link(self):
        self.tree.sv_process = False
        plane = self.tree.nodes.new('SvPlaneNodeMk3')
        plane.mesh_output_mode = 'MESH'
        rotate = self.tree.nodes.new('SvRotationNodeMk3')
        rotate.mesh_input_mode = 'MESH'
        rotate.mesh_output_mode = 'MESH'
        connect(self.tree,plane,'Mesh',rotate,'Mesh')
        self.sink(rotate,'Mesh')
        socket_id = rotate.inputs['Mesh'].identifier
        run_node(plane)
        original = plane.outputs['Mesh'].sv_get()[0]
        for mode in ('EULER','QUAT','AXIS'):
            rotate.mode = mode
            self.assertEqual(rotate.inputs['Mesh'].identifier,socket_id)
            self.assertEqual(rotate.inputs['Mesh'].links[0].from_node,plane)
            run_node(rotate)
            result = rotate.outputs['Mesh'].sv_get()[0]
            self.assertIs(result.edges,original.edges)
            self.assertIs(result.faces,original.faces)
            np.testing.assert_allclose(result.vertices,original.vertices,atol=1e-6)
