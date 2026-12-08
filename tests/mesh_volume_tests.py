# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshVolumeTests(EmptyTreeTestCase):
    def link_data(self, node, name, data):
        source = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(source.outputs[0], node.inputs[name])
        sv_set_socket(node.inputs[name], data)

    def test_components_and_mesh_grouped_volume(self):
        self.tree.sv_process = False
        verts = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]])
        faces = [[0,2,1], [0,1,3], [0,3,2], [1,2,3]]
        meshes = [SvMesh(verts, faces=faces), SvMesh(2*verts, faces=faces),
                  SvMesh(3*verts, faces=faces)]
        original = [mesh.to_pydata() for mesh in meshes]
        groups = [[5], [2]]
        nodes = [self.tree.nodes.new('SvVolumeNodeMK3') for _ in range(2)]
        old, native = nodes
        old.mesh_input_mode = 'COMPONENTS'
        self.assertEqual(native.mesh_input_mode, 'MESH')
        self.link_data(old, 'vertices', [m[0] for m in original])
        self.link_data(old, 'polygons', [m[2] for m in original])
        # Analyzer follows the existing flat object-list contract.
        self.link_data(native, 'Mesh', [[meshes[0]], meshes[1:]])
        for node in nodes:
            self.link_data(node, 'groups_id', groups)
            for name in ('volumes', 'groups_id', 'grouped_volumes', 'grouped_id'):
                sink = self.tree.nodes.new('NodeReroute')
                self.tree.links.new(node.outputs[name], sink.inputs[0])
            node.process()
            np.testing.assert_allclose(node.outputs['volumes'].sv_get(),
                                       [[1/6], [8/6], [27/6]], rtol=1e-6)
            self.assertEqual(node.outputs['groups_id'].sv_get(), [[5], [2], [2]])
            self.assertEqual(node.outputs['grouped_id'].sv_get(), [[5], [2]])
            np.testing.assert_allclose(node.outputs['grouped_volumes'].sv_get(),
                                       [[1/6], [35/6]], rtol=1e-6)
        self.assertEqual(groups, [[5], [2]])
        self.assertEqual([m.to_pydata() for m in meshes], original)
        sv_set_socket(native.inputs['Mesh'], [])
        native.process()
        for out in native.outputs:
            self.assertEqual(out.sv_get(), [])
