# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh

class MeshRecursiveOutputTests(EmptyTreeTestCase):
    def link_output(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(node.outputs[name],sink.inputs[0])

    def test_icosphere_mesh_only_and_both(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvIcosphereNodeMk2')
        self.link_output(node,'Mesh')
        for backend in ('BMESH','NUMPY','NUMBA'):
            node.implementation = backend
            node.process()
            mesh = node.outputs['Mesh'].sv_get()[0]
            self.assertEqual((len(mesh.vertices),len(mesh.edges),len(mesh.faces)),(42,120,80))
            self.assertTrue(np.allclose(np.linalg.norm(mesh.vertices,axis=1),1,atol=1e-5))
        node.mesh_output_mode = 'BOTH'
        for name in ('Vertices','Edges','Faces'):
            self.link_output(node,name)
        node.process()
        mesh = node.outputs['Mesh'].sv_get()[0]
        np.testing.assert_allclose(mesh.vertices,node.outputs['Vertices'].sv_get()[0])
        np.testing.assert_equal(mesh.edges,node.outputs['Edges'].sv_get()[0])
        self.assertEqual(mesh.faces.to_list(),node.outputs['Faces'].sv_get()[0])

    def test_mesh_clean_retains_provenance(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvMeshCleanNode')
        mesh = SvMesh([[0,0,0],[1,0,0],[0,1,0],[9,9,9]],[[0,1],[1,0]],[[0,1,2]])
        src = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(src.outputs[0],node.inputs['Mesh'])
        sv_set_socket(node.inputs['Mesh'],[mesh])
        self.link_output(node,'Mesh')
        self.link_output(node,'Removed Vertices Idx')
        node.remove_loose_verts = node.remove_duplicated_edges = True
        node.process()
        result = node.outputs['Mesh'].sv_get()[0]
        self.assertEqual(len(result.vertices),3)
        self.assertEqual(len(result.edges),1)
        self.assertEqual(result.faces.to_list(),[[0,1,2]])
        self.assertEqual(node.outputs['Removed Vertices Idx'].sv_get(),[[3]])
