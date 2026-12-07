# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh
from sverchok.nodes.transforms.randomize import randomize


class MeshRandomizeTests(EmptyTreeTestCase):
    def test_seed_and_topology(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[1,0,0],[0,1,0]],[[0,1]],[[0,1,2]])
        node = self.tree.nodes.new('SvRandomizeVerticesNode')
        node.random_x_, node.random_y_, node.random_z_, node.random_seed_ = 1,2,3,7
        src = self.tree.nodes.new('NodeReroute')
        sink = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(src.outputs[0],node.inputs['Mesh'])
        self.tree.links.new(node.outputs['Mesh'],sink.inputs[0])
        sv_set_socket(node.inputs['Mesh'],[mesh])
        node.process()
        out = node.outputs['Mesh'].sv_get()[0]
        np.testing.assert_allclose(out.vertices,randomize(mesh.vertices,1,2,3,7,True))
        self.assertTrue(out.shares_topology(mesh))
        self.assertEqual(mesh.vertices.tolist(),[[0,0,0],[1,0,0],[0,1,0]])
