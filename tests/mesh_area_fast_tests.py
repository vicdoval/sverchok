# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh
from sverchok.utils.modules.polygon_utils import areas_from_polygons, areas_from_polygons_numpy


class MeshAreaFastTests(EmptyTreeTestCase):
    def test_kernel_parity(self):
        v = [[0,0,0],[1,0,0],[1,1,1],[0,1,0],[-1,0,0]]
        for f in ([[0,1,2],[0,2,3]], [[0,1,2,3],[0,0,0,0]],
                  [[0,1,2],[0,1,2,3]], [[0,1,2,3,4]], []):
            np.testing.assert_allclose(areas_from_polygons_numpy(v,f),
                                       areas_from_polygons(v,f),rtol=2e-6,atol=1e-7)
        f = np.array([[0,1,2,3]])
        mesh = SvMesh(v,faces=f)
        np.testing.assert_allclose(areas_from_polygons_numpy(mesh.vertices,mesh.uniform_face_indices()),
                                   areas_from_polygons(v,f),rtol=2e-6)

    def test_grouped_and_ungrouped(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[1,0,0],[1,1,1],[0,1,0]],
                      faces=[[0,1,2],[0,2,3],[0,0,0]])
        expected = mesh.to_pydata()
        for mode in ('MESH','COMPONENTS'):
            node = self.tree.nodes.new('SvAreaNodeMK2')
            node.mesh_input_mode = mode
            def link(name,data):
                src = self.tree.nodes.new('NodeReroute')
                self.tree.links.new(src.outputs[0],node.inputs[name])
                sv_set_socket(node.inputs[name],data)
            if mode == 'MESH':
                link('Mesh',[mesh])
            else:
                link('vertices',[expected[0]])
                link('polygons',[expected[2]])
            link('groups_id',[[2,None]])  # deliberately shorter than faces
            for out in node.outputs:
                sink = self.tree.nodes.new('NodeReroute')
                self.tree.links.new(out,sink.inputs[0])
            for grouped in (False,True):
                node.sum_faces = grouped
                node.use_numpy = False
                node.process()
                ref = [s.sv_get() for s in node.outputs]
                node.use_numpy = True
                node.process()
                np.testing.assert_allclose(node.outputs['area'].sv_get(),ref[0],rtol=2e-6)
                self.assertEqual(node.outputs['groups_id'].sv_get(),ref[1])
        self.assertEqual(mesh.to_pydata(),expected)
