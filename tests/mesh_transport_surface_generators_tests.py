# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh output parity for point and field surface generators."""
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.field.scalar import SvScalarField
from sverchok.tests.mesh_transport_tests import connect


class SphereField(SvScalarField):
    def evaluate(self,x,y,z):
        return x*x+y*y+z*z

    def evaluate_grid(self,xs,ys,zs):
        return xs*xs+ys*ys+zs*zs


class MeshTransportSurfaceGeneratorTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def valid(self,mesh):
        self.assertGreater(len(mesh.vertices),0)
        for row in (*mesh.edges,*mesh.faces):
            self.assertTrue(all(0 <= i < len(mesh.vertices) for i in row))

    def test_voronoi(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('Voronoi2DNode')
        node.mesh_output_mode = 'BOTH'
        points = [[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[2.,2.,0.],[0.8,0.7,0.]]
        self.source(node,'Vertices',[points])
        for name in ('Vertices','Edges','Mesh'):
            self.sink(node,name)
        for make_faces in (False,True):
            node.make_faces = make_faces
            if make_faces:
                self.sink(node,'Faces')
            for bound in ('BOX','CIRCLE'):
                node.bound_mode = bound
                node.process()
                mesh = node.outputs['Mesh'].sv_get()[0]
                self.assertIs(mesh.vertices,node.outputs['Vertices'].sv_get()[0])
                self.assertIs(mesh.edges,node.outputs['Edges'].sv_get()[0])
                if make_faces:
                    self.assertIs(mesh.faces,node.outputs['Faces'].sv_get()[0])
                else:
                    self.assertEqual(mesh.faces,[])
                self.valid(mesh)
        for name in ('Vertices','Edges','Faces'):
            self.tree.links.remove(node.outputs[name].links[0])
        node.mesh_output_mode = 'MESH'
        node.process()
        self.valid(node.outputs['Mesh'].sv_get()[0])

    def test_marching_cubes(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvExMarchingCubesNode')
        node.mesh_output_mode = 'BOTH'
        node.sample_size = 8
        self.source(node,'Field',[SphereField()])
        self.source(node,'Bounds',[[(-1.5,-1.5,-1.5),(1.5,1.5,1.5)]])
        for name in ('Vertices','Faces','Mesh'):
            self.sink(node,name)
        for mode, *_ in node.modes:
            node.implementation = mode
            node.process()
            mesh = node.outputs['Mesh'].sv_get()[0]
            self.assertIs(mesh.vertices,node.outputs['Vertices'].sv_get()[0])
            self.assertIs(mesh.faces,node.outputs['Faces'].sv_get()[0])
            self.assertEqual(mesh.edges,[])
            self.assertGreater(len(mesh.faces),0)
            self.valid(mesh)
