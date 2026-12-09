# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate grouped geometry and the legacy Sphere UV coordinate contract."""
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.mesh_transport import iter_meshes
from sverchok.tests.mesh_transport_tests import connect
from sverchok.nodes.generator.sphere import sphere_verts


class MeshTransportGroupedGeneratorTests(EmptyTreeTestCase):
    def make(self,kind):
        self.tree.sv_process = False
        node = self.tree.nodes.new(kind)
        node.mesh_output_mode = 'BOTH'
        for name in ('Mesh','Vertices','Edges','Polygons'):
            sink = self.tree.nodes.new('NodeReroute')
            connect(self.tree,node,name,sink,sink.inputs[0].name)
        return node

    def valid_indices(self,mesh):
        for row in (*mesh.edges,*mesh.faces):
            self.assertTrue(all(0 <= i < len(mesh.vertices) for i in row))

    def test_cylinder_separate_and_combined(self):
        node = self.make('SvCylinderNodeMK2')
        node.parallels,node.meridians = 3,8
        for separate in (False,True):
            for cyclic in (False,True):
                for cap in (False,True):
                    node.separate,node.cyclic = separate,cyclic
                    node.cap_bottom,node.cap_top = cap,cap
                    node.process()
                    data = node.outputs['Mesh'].sv_get()
                    v,e,f = (node.outputs[name].sv_get() for name in ('Vertices','Edges','Polygons'))
                    self.assertEqual(len(data),1)
                    if separate:
                        self.assertEqual(len(data[0]),3)
                        for mesh,verts,edges,faces in zip(data[0],v[0],e[0],f[0]):
                            self.assertIs(mesh.vertices,verts)
                            self.assertIs(mesh.edges,edges)
                            self.assertIs(mesh.faces,faces)
                            self.assertEqual(len(mesh.vertices),8)
                            self.valid_indices(mesh)
                    else:
                        mesh = data[0]
                        self.assertIs(mesh.vertices,v[0])
                        self.assertIs(mesh.edges,e[0])
                        self.assertIs(mesh.faces,f[0])
                        self.assertEqual(len(mesh.vertices),24)
                        self.valid_indices(mesh)

    def test_sphere_separate_coordinates_remain_legacy(self):
        node = self.make('SphereNode')
        node.U_,node.V_ = 8,5
        for separate in (False,True):
            node.Separate = separate
            node.process()
            mesh = node.outputs['Mesh'].sv_get()[0]
            v,e,f = (node.outputs[name].sv_get()[0] for name in ('Vertices','Edges','Polygons'))
            self.assertEqual(len(mesh.vertices),26)
            self.assertEqual(len(mesh.faces),32)
            self.assertIs(mesh.edges,e)
            self.assertIs(mesh.faces,f)
            self.valid_indices(mesh)
            if separate:
                self.assertEqual(v,sphere_verts(8,5,node.rad_,True))
                self.assertEqual(mesh.vertices,sphere_verts(8,5,node.rad_,False))
            else:
                self.assertIs(mesh.vertices,v)
        for name in ('Vertices','Edges','Polygons'):
            self.tree.links.remove(node.outputs[name].links[0])
        node.mesh_output_mode = 'MESH'
        node.process()
        self.valid_indices(node.outputs['Mesh'].sv_get()[0])
