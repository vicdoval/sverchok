# SPDX-License-Identifier: GPL-3.0-or-later
from mathutils import Matrix
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshIOTests(EmptyTreeTestCase):
    def link_data(self, node, name, data):
        src = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(src.outputs[0], node.inputs[name])
        sv_set_socket(node.inputs[name], data)

    def link_output(self, node, name):
        sink = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(node.outputs[name], sink.inputs[0])

    def test_object_in_lite_cache(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvObjInLite')
        self.link_output(node, 'Mesh')
        self.link_output(node, 'MaterialIdx')
        data = dict(Vertices=[[0,0,0],[1,0,0],[0,1,0]], Edges=[[0,1]],
                    Polygons=[[0,1,2]], MaterialIdx=[2], Matrix=Matrix())
        node.node_dict[hash(node)] = data
        try:
            node.process()
            mesh = node.outputs['Mesh'].sv_get()[0]
            self.assertEqual(mesh.to_pydata(), tuple(data[k] for k in ('Vertices','Edges','Polygons')))
            self.assertEqual(node.outputs['MaterialIdx'].sv_get(), [[2]])
        finally:
            node.node_dict.pop(hash(node),None)

    def test_uv_connect_mesh_output(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('LineConnectNodeMK3')
        self.link_data(node, node.inputs[0].name, [[[0,0,0],[1,0,0],[2,0,0]],
                                                   [[0,1,0],[1,1,0],[2,1,0]]])
        self.link_output(node,'Mesh')
        node.output_type = 'Edges'
        node.direction = 'U_dir'
        node.process()
        meshes = node.outputs['Mesh'].sv_get()
        self.assertEqual(len(meshes),2)
        for mesh in meshes:
            self.assertEqual(mesh.edges.tolist(),[[0,1],[1,2]])
            self.assertEqual(len(mesh.faces),0)

    def test_index_viewer_geometry(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvIDXViewer28')
        mesh = SvMesh([[0,0,0],[1,0,0],[0,1,0]], [[0,1]], [[0,1,2]])
        self.link_data(node,'Mesh',[mesh])
        node.display_vert_index = node.display_edge_index = node.display_face_index = True
        geom = node.get_geometry()
        self.assertEqual([len(geom.vert_data[0]),len(geom.edge_data[0]),len(geom.face_data[0])],[3,1,1])
        self.assertEqual(mesh.vertices.tolist(),[[0,0,0],[1,0,0],[0,1,0]])
