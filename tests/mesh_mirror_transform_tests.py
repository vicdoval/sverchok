# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh

class MeshMirrorTransformTests(EmptyTreeTestCase):
    def test_native_equivalence(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[1,0,0],[0,1,1]],[[0,1],[1,2],[2,0]],[[0,1,2]])
        original = mesh.to_pydata()
        for kind,names,props in (
            ('SvMirrorNodeMk2',('Vertices',),{'mode':'COORDINATE_PLANE','plane':'XY'}),
            ('SvTransformMesh',('Verts','Edges','Faces'),{'space_mode':'Global','factor':2.0})):
            old,new = [self.tree.nodes.new(kind) for _ in range(2)]
            old.mesh_input_mode = old.mesh_output_mode = 'COMPONENTS'
            for node in (old,new):
                for key,value in props.items():
                    setattr(node,key,value)
                values = zip(names,original) if node == old else [('Mesh',mesh)]
                for name,value in values:
                    src = self.tree.nodes.new('NodeReroute')
                    self.tree.links.new(src.outputs[0],node.inputs[name])
                    sv_set_socket(node.inputs[name],[value])
                sink = self.tree.nodes.new('NodeReroute')
                self.tree.links.new(node.outputs[names[0] if node == old else 'Mesh'],sink.inputs[0])
                node.process()
            result = new.outputs['Mesh'].sv_get()[0]
            self.assertTrue(result.shares_topology(mesh))
            np.testing.assert_allclose(result.vertices,old.outputs[names[0]].sv_get()[0],atol=1e-6)
            self.assertEqual(mesh.to_pydata(),original)
