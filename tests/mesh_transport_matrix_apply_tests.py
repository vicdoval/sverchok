# SPDX-License-Identifier: GPL-3.0-or-later
"""Atomic matrix matching must never misassociate optional topology."""
import numpy as np
from mathutils import Matrix
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportMatrixApplyTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_mixed_domains_and_join(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            vs = [[[0.,0.,0.]],[[1.,0.,0.],[2.,0.,0.]],
                  [[3.,0.,0.],[3.,1.,0.],[3.,0.,1.]]]
            es = [[],[[0,1]],[]]
            fs = [[],[],[[0,1,2]]]
            if numpy:
                vs = [np.asarray(v) for v in vs]
                es = [np.asarray(e,dtype=int).reshape(-1,2) for e in es]
                fs = [np.asarray(f,dtype=int).reshape(-1,3) for f in fs]
            meshes = [SvMesh(v,e,f) for v,e,f in zip(vs,es,fs)]
            for native in (False,True):
                node = self.tree.nodes.new('SvMatrixApplyJoinNode')
                node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                node.mesh_output_mode = 'BOTH'
                node.implementation = 'NumPy' if numpy else 'Python'
                if native:
                    self.source(node,'Mesh',meshes)
                else:
                    for name,data in zip(('Vertices','Edges','Faces'),(vs,es,fs)):
                        self.source(node,name,data)
                self.source(node,'Matrices',[Matrix.Translation((0,0,2))])
                for name in ('Mesh','Vertices','Edges','Faces'):
                    self.sink(node,name)
                node.do_join = False
                node.process()
                result = node.outputs['Mesh'].sv_get()
                self.assertEqual(len(result),3)
                for i,m in enumerate(result):
                    self.assertIs(m.edges,es[i])
                    self.assertIs(m.faces,fs[i])
                    np.testing.assert_allclose(m.vertices,np.asarray(vs[i])+[0,0,2])
                    self.assertIs(m.vertices,node.outputs['Vertices'].sv_get()[i])
                node.do_join = True
                node.process()
                m = node.outputs['Mesh'].sv_get()[0]
                self.assertEqual(len(m.vertices),6)
                self.assertEqual([list(row) for row in m.edges],[[1,2]])
                self.assertEqual([list(row) for row in m.faces],[[3,4,5]])

    def test_matrix_groups_and_identity(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvMatrixApplyJoinNode')
        node.mesh_input_mode = 'MESH'
        node.mesh_output_mode = 'MESH'
        node.do_join = False
        m = SvMesh([[0,0,0],[1,0,0],[0,1,0]],[[0,1]],[[0,1,2]])
        self.source(node,'Mesh',[m])
        self.sink(node,'Mesh')
        node.process()
        self.assertIs(node.outputs['Mesh'].sv_get()[0],m)
        self.source(node,'Matrices',[[Matrix.Identity(4),Matrix.Translation((0,0,2))]])
        node.process()
        result = node.outputs['Mesh'].sv_get()[0]
        self.assertEqual(len(result.vertices),6)
        self.assertEqual([list(row) for row in result.edges],[[0,1],[3,4]])
        self.assertEqual(result.faces,[[0,1,2],[3,4,5]])
        np.testing.assert_allclose(result.vertices[3:],np.asarray(m.vertices)+[0,0,2])

    def test_nested_single_matrices_and_empty_input(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvMatrixApplyJoinNode')
        node.mesh_input_mode = 'MESH'
        node.mesh_output_mode = 'MESH'
        node.do_join = False
        mesh = SvMesh([[0,0,0]],[],[])
        self.source(node,'Mesh',[[mesh,mesh],[mesh]])
        self.source(node,'Matrices',[[Matrix.Translation((0,0,1))],[Matrix.Translation((0,0,2))]])
        self.sink(node,'Mesh')
        node.process()
        result = node.outputs['Mesh'].sv_get()
        self.assertEqual([len(g) for g in result],[2,1])
        self.assertIs(result[0][0].edges,mesh.edges)
        sv_set_socket(node.inputs['Mesh'],[])
        node.process()
        self.assertEqual(node.outputs['Mesh'].sv_get(),[])
