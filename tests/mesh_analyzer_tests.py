# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshAnalyzerTests(EmptyTreeTestCase):
    def test_area_and_origins(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[2,0,0],[2,2,0],[0,2,0]],
                      [[0,1],[1,2],[2,3],[3,0]],[[0,1,2,3]])
        original = mesh.to_pydata()
        for kind,names,outputs in (
            ('SvAreaNodeMK2',('vertices','polygons'),('area','groups_id')),
            ('SvOrigins',('Verts','Edges','Faces'),('Origin','Normal','Tangent','Matrix'))):
            old,new = [self.tree.nodes.new(kind) for _ in range(2)]
            old.mesh_input_mode = 'COMPONENTS'
            for node in (old,new):
                for name in outputs:
                    sink = self.tree.nodes.new('NodeReroute')
                    self.tree.links.new(node.outputs[name],sink.inputs[0])
                data = [('Mesh',[mesh])] if node == new else list(zip(names,
                    [[original[0]],[original[2]]] if len(names)==2 else [[v] for v in original]))
                for name,value in data:
                    src = self.tree.nodes.new('NodeReroute')
                    self.tree.links.new(src.outputs[0],node.inputs[name])
                    sv_set_socket(node.inputs[name],value)
            for option in ((False,True) if kind=='SvAreaNodeMK2' else ('Verts','Edges','Faces')):
                for node in (old,new):
                    if kind=='SvAreaNodeMK2':
                        node.sum_faces=option
                    else:
                        node.mode=option
                    node.process()
                for name in outputs:
                    np.testing.assert_allclose(old.outputs[name].sv_get(),new.outputs[name].sv_get())
            self.assertEqual(mesh.to_pydata(),original)
