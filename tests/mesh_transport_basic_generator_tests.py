# SPDX-License-Identifier: GPL-3.0-or-later
"""Transport-only generator tests, including mixed topology and output layouts."""
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import iter_meshes, component_tree
from sverchok.tests.mesh_transport_tests import connect, run_node


class MeshTransportBasicGeneratorTests(EmptyTreeTestCase):
    def make(self,kind,names):
        self.tree.sv_process = False
        node = self.tree.nodes.new(kind)
        node.mesh_output_mode = 'BOTH'
        for name in ('Mesh',*names):
            sink = self.tree.nodes.new('NodeReroute')
            connect(self.tree,node,name,sink,sink.inputs[0].name)
        return node

    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def verify(self,node,names):
        node.process()
        meshes = node.outputs['Mesh'].sv_get()
        self.assertTrue(list(iter_meshes(meshes)))
        for name,role in zip(names,('vertices','edges','faces')):
            def compare(a,b):
                # Component objects, including arrays and ragged face lists,
                # must be reused, not reconstructed.
                if a is b:
                    return
                self.assertIsInstance(a,(list,tuple))
                self.assertIsInstance(b,(list,tuple))
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b):
                    compare(x,y)
            compare(component_tree(meshes,role),node.outputs[name].sv_get())
        for mesh in iter_meshes(meshes):
            for row in (*mesh.edges,*mesh.faces):
                self.assertTrue(all(0 <= i < len(mesh.vertices) for i in row))

    def test_box_group_modes(self):
        names = ('Vers','Edgs','Pols')
        node = self.make('SvBoxNodeMk2',names)
        for mode in ('FLAT','JOIN','NONE'):
            node.correct_output = mode
            for numpy in (False,True):
                node.out_np = (numpy,)*3
                self.verify(node,names)
        # Native-only output, with all component sockets disconnected.
        for name in names:
            self.tree.links.remove(node.outputs[name].links[0])
        node.mesh_output_mode = 'MESH'
        self.verify(node,names)

    def test_circle_full_and_arc(self):
        names = ('Vertices','Edges','Polygons')
        node = self.make('SvCircleNode',names)
        for angle in (90,360):
            node.degr_ = angle
            for mode in (False,True):
                node.mode_ = mode
                self.verify(node,names)

    def test_line_split_and_numpy(self):
        names = ('Verts','Edges')
        node = self.make('SvLineNodeMK4',names)
        node.num = 5
        for split in (False,True):
            node.split = split
            for numpy in (False,True):
                node.as_numpy = numpy
                self.verify(node,names)
                for mesh in iter_meshes(node.outputs['Mesh'].sv_get()):
                    self.assertEqual(len(mesh.faces),0)
