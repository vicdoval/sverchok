# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshRecursiveAnalyzerTests(EmptyTreeTestCase):
    def test_equivalence(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[1,0,0],[0,1,0]], [[0,1],[1,2],[2,0]], [[0,1,2]])
        original = mesh.to_pydata()
        for kind,names,options in (
            ('SvComponentAnalyzerNode',('Vertices','Edges','Faces'),{'mode':'Edges','edge_mode':'Length'}),
            ('SvMeshSelectNodeMk2',('Vertices','Edges','Polygons'),{'mode':'BySphere','radius':0.5})):
            old,new = [self.tree.nodes.new(kind) for _ in range(2)]
            old.mesh_input_mode = 'COMPONENTS'
            for node in (old,new):
                for key,value in options.items():
                    setattr(node,key,value)
                for socket in node.outputs:
                    if not socket.hide:
                        sink = self.tree.nodes.new('NodeReroute')
                        self.tree.links.new(socket,sink.inputs[0])
                values = zip(names, original) if node == old else [('Mesh',mesh)]
                for name,value in values:
                    src = self.tree.nodes.new('NodeReroute')
                    self.tree.links.new(src.outputs[0],node.inputs[name])
                    sv_set_socket(node.inputs[name],[value])
                node.process()
            for a,b in zip(old.outputs,new.outputs):
                if a.is_linked:
                    np.testing.assert_equal(a.sv_get(),b.sv_get())
            self.assertEqual(mesh.to_pydata(),original)
