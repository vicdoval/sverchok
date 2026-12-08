# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh
from sverchok.nodes.viz.mesh_viewer import _mesh_topology_cache, _try_update_mesh_vertices


class MeshViewerTopologyTests(EmptyTreeTestCase):
    def test_exact_reuse_and_external_change(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvMeshViewer')
        node.is_active = node.fast_mesh_update = True
        source = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(source.outputs[0],node.inputs['Mesh'])
        mesh = SvMesh([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],
                      [[0,1],[1,2],[2,0],[2,3],[3,0]],[[0,1,2],[0,2,3]])
        sv_set_socket(node.inputs['Mesh'],[mesh])
        node.process()
        previous = _mesh_topology_cache[node.node_id][0]
        self.assertIs(previous[0],mesh)
        updated = mesh.with_vertices(mesh.vertices + 2)
        sv_set_socket(node.inputs['Mesh'],[updated])
        node.process()
        self.assertIs(_mesh_topology_cache[node.node_id][0],previous)
        target = node.mesh_data[0].mesh
        coords = np.empty(12,dtype=np.float32)
        target.vertices.foreach_get('co',coords)
        np.testing.assert_allclose(coords.reshape(-1,3),updated.vertices)
        # Same counts, different connectivity edited outside the viewer.
        target.clear_geometry()
        target.from_pydata(updated.vertices.tolist(),[],[[0,1,3],[1,2,3]])
        target.update()
        self.assertFalse(_try_update_mesh_vertices(node.mesh_data[0],updated,previous))
        node.process()
        self.assertIsNot(_mesh_topology_cache[node.node_id][0],previous)
        self.assertEqual([list(p.vertices) for p in target.polygons],mesh.faces.to_list())
        # Fresh mesh with the same counts must not reuse a shared-topology entry.
        changed = SvMesh(mesh.vertices,faces=[[0,1,3],[1,2,3]])
        sv_set_socket(node.inputs['Mesh'],[changed])
        node.process()
        self.assertEqual([list(p.vertices) for p in target.polygons],changed.faces.to_list())
