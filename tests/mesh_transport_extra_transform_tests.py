# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh transport for existing vertex transformation algorithms."""
import numpy as np
from mathutils import Matrix
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportExtraTransformTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_mirror_modes(self):
        self.tree.sv_process = False
        for mode in ('VERTEX','AXIS2P','AXISPD','PLANE_M','PLANE_N',
                     'COORDINATE_AXIS','COORDINATE_PLANE'):
            for numpy in (False,True):
                v = [[1.,2.,3.],[2.,3.,4.],[3.,1.,0.]]
                if numpy:
                    v = np.asarray(v)
                mesh = SvMesh(v,[[0,1],[1,2]],[[0,1,2]])
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new('SvMirrorNodeMk2')
                    node.mode = mode
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                    self.source(node,'Mesh' if native else 'Vertices',[mesh] if native else [v])
                    if mode == 'PLANE_M':
                        self.source(node,'Plane',[[Matrix.Identity(4)]])
                    self.sink(node,'Vertices')
                    if native:
                        self.sink(node,'Mesh')
                    node.process()
                    results.append(node.outputs['Vertices'].sv_get()[0])
                    if native:
                        out = node.outputs['Mesh'].sv_get()[0]
                        self.assertIs(out.edges,mesh.edges)
                        self.assertIs(out.faces,mesh.faces)
                        self.assertIs(out.vertices,results[-1])
                np.testing.assert_array_equal(results[0],results[1])

    def test_transform_mesh_modes(self):
        self.tree.sv_process = False
        for mode in ('Move','Rotate','Scale'):
            for selection in ('Verts','Edges','Faces'):
                v = [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]]
                e = [[0,1],[1,2],[2,3],[3,0]]
                f = [[0,1,2,3]]
                mesh = SvMesh(v,e,f)
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new('SvTransformMesh')
                    node.transform_mode = mode
                    node.select_mode = selection
                    node.space_mode = 'Global'
                    node.direction_mode = 'Z'
                    node.factor = 0.5
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    node.mesh_output_mode = 'BOTH'
                    if native:
                        self.source(node,'Mesh',[mesh])
                    else:
                        for name,data in zip(('Verts','Edges','Faces'),(v,e,f)):
                            self.source(node,name,[data])
                    self.sink(node,'Verts')
                    self.sink(node,'Mesh')
                    node.process()
                    results.append(node.outputs['Verts'].sv_get()[0])
                    out = node.outputs['Mesh'].sv_get()[0]
                    self.assertIs(out.edges,e)
                    self.assertIs(out.faces,f)
                    self.assertIs(out.vertices,results[-1])
                np.testing.assert_array_equal(results[0],results[1])
