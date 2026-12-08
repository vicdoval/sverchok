# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshNormalsAnglesTests(EmptyTreeTestCase):
    def link_data(self, node, name, data):
        src = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(src.outputs[0], node.inputs[name])
        sv_set_socket(node.inputs[name], data)

    def test_equivalence(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
                      [[1,2],[0,2],[0,1],[0,3],[1,3]],
                      [[0,1,2],[1,0,3]])
        original = mesh.to_pydata()
        for kind,names,values,options in (
                ('SvGetNormalsNodeMk2',('Vertices','Polygons'),
                 (original[0],original[2]),
                 [{'implementation':'BMESH'},{'implementation':'MWE'},
                  {'implementation':'MWA','output_numpy':True}]),
                ('SvEdgeAnglesNode',('Vertices','Edges','Polygons'),original,
                 [{'degenerated_mode':'zero'},
                  {'signed':True,'angles_mode':'degrees','degenerated_mode':'pi'}])):
            old,native = [self.tree.nodes.new(kind) for _ in range(2)]
            old.mesh_input_mode = 'COMPONENTS'
            self.assertEqual(native.mesh_input_mode,'MESH')
            for name,value in zip(names,values):
                self.link_data(old,name,[value])
            self.link_data(native,'Mesh',[mesh])
            for node in (old,native):
                for out in node.outputs:
                    sink = self.tree.nodes.new('NodeReroute')
                    self.tree.links.new(out,sink.inputs[0])
            for settings in options:
                for node in (old,native):
                    for key,value in settings.items():
                        setattr(node,key,value)
                    node.process()
                for a,b in zip(old.outputs,native.outputs):
                    np.testing.assert_allclose(a.sv_get(),b.sv_get(),atol=1e-6)
            sv_set_socket(native.inputs['Mesh'],[])
            native.process()
            for out in native.outputs:
                self.assertEqual(out.sv_get(),[])
        self.assertEqual(mesh.to_pydata(),original)

    def test_normals_direct_dense_view(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvGetNormalsNodeMk2')
        mesh = SvMesh([[0,0,0],[1,0,0],[0,1,0]], faces=[[0,1,2]])
        node.implementation = 'MWE'
        v, _, f = node.recursive_mesh_components([mesh])
        self.assertTrue(np.shares_memory(v[0],mesh.vertices))
        self.assertTrue(np.shares_memory(f[0],mesh.faces.indices))
        node.implementation = 'BMESH'
        v, _, f = node.recursive_mesh_components([mesh])
        self.assertIsInstance(v[0],list)
        self.assertEqual(f[0],[[0,1,2]])
