# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshBevelTests(EmptyTreeTestCase):
    def test_native_and_components(self):
        self.tree.sv_process = False
        box = self.tree.nodes.new('SvBoxNodeMk2')
        sink = self.tree.nodes.new('SvMeshDecomposeNode')
        self.tree.links.new(box.outputs['Mesh'], sink.inputs['Mesh'])
        box.process()
        mesh = box.outputs['Mesh'].sv_get()[0]
        original = mesh.to_pydata()
        old,new = [self.tree.nodes.new('SvBevelNodeMK2') for _ in range(2)]
        old.mesh_input_mode = 'COMPONENTS'
        for node in (old,new):
            dst = self.tree.nodes.new('SvMeshDecomposeNode')
            self.tree.links.new(node.outputs['Mesh'],dst.inputs['Mesh'])
            data = [('Mesh',[mesh])] if node == new else list(zip(
                ('vertices','edges','polygons'),[[v] for v in original]))
            for name,value in data:
                src = self.tree.nodes.new('NodeReroute')
                self.tree.links.new(src.outputs[0],node.inputs[name])
                sv_set_socket(node.inputs[name],value)
            node.offset_amounts = 0.1
        for vertex_only in (False,True):
            for segments in (1,2):
                for node in (old,new):
                    node.vertexOnly = vertex_only
                    node.bevel_segments = segments
                    node.process()
                a,b = [n.outputs['Mesh'].sv_get()[0] for n in (old,new)]
                np.testing.assert_allclose(a.vertices,b.vertices)
                self.assertEqual(a.edges.tolist(),b.edges.tolist())
                self.assertEqual(a.faces.to_list(),b.faces.to_list())
                self.assertEqual(old.outputs['NewPolys'].sv_get(),new.outputs['NewPolys'].sv_get())
        self.assertEqual(mesh.to_pydata(),original)
