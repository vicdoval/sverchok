# SPDX-License-Identifier: GPL-3.0-or-later
"""Generator parity with the current upstream kernels."""
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.mesh_transport import iter_meshes
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportExtraGeneratorTests(EmptyTreeTestCase):
    def make(self,kind,faces='Polygons',extra=()):
        self.tree.sv_process = False
        node = self.tree.nodes.new(kind)
        node.mesh_output_mode = 'BOTH'
        for name in ('Mesh','Vertices','Edges',faces,*extra):
            sink = self.tree.nodes.new('NodeReroute')
            connect(self.tree,node,name,sink,sink.inputs[0].name)
        return node

    def verify(self,node,faces='Polygons',separate=False):
        node.process()
        meshes = list(iter_meshes(node.outputs['Mesh'].sv_get()))
        self.assertTrue(meshes)
        for mesh,v,e,f in zip(meshes,*(node.outputs[name].sv_get() for name in ('Vertices','Edges',faces))):
            self.assertIs(mesh.edges,e)
            self.assertIs(mesh.faces,f)
            if separate:
                self.assertEqual(mesh.vertices,[p for row in v for p in row])
            else:
                self.assertIs(mesh.vertices,v)
            self.assertTrue(len(mesh.vertices)>0)
            for row in (*mesh.edges,*mesh.faces):
                self.assertTrue(all(0 <= i < len(mesh.vertices) for i in row))

    def test_icosphere_backends(self):
        node = self.make('SvIcosphereNodeMk2','Faces')
        for mode in ('BMESH','NUMPY','NUMBA'):
            node.implementation = mode
            for level in (0,2):
                node.subdivisions = level
                for numpy in (False,True):
                    node.out_np = (numpy,)*3
                    self.verify(node,'Faces')
        for name in ('Vertices','Edges','Faces'):
            self.tree.links.remove(node.outputs[name].links[0])
        node.mesh_output_mode = 'MESH'
        node.process()
        mesh = node.outputs['Mesh'].sv_get()[0]
        self.assertGreater(len(mesh.faces),0)

    def test_torus_separate(self):
        node = self.make('SvTorusNodeMK2',extra=('Normals',))
        for separate in (False,True):
            node.Separate = separate
            self.verify(node,separate=separate)
            mesh = node.outputs['Mesh'].sv_get()[0]
            self.assertEqual(len(node.outputs['Normals'].sv_get()[0]),len(mesh.vertices))

    def test_ngon(self):
        node = self.make('SvNGonNode')
        self.verify(node)
        for name in ('Vertices','Edges','Polygons'):
            self.tree.links.remove(node.outputs[name].links[0])
        node.mesh_output_mode = 'MESH'
        node.process()
        mesh = node.outputs['Mesh'].sv_get()[0]
        self.assertGreaterEqual(len(mesh.vertices),3)
        self.assertGreater(len(mesh.faces),0)
