# SPDX-License-Identifier: GPL-3.0-or-later
"""Topology generators keep their point inputs and existing algorithms."""
import numpy as np
from sverchok.dependencies import scipy
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.mesh_transport import iter_meshes, component_tree
from sverchok.tests.mesh_transport_tests import connect
import unittest


class MeshTransportSpatialTests(EmptyTreeTestCase):
    def make(self,kind,points):
        self.tree.sv_process = False
        node = self.tree.nodes.new(kind)
        node.mesh_output_mode = 'BOTH'
        self.assertNotIn('Mesh',node.inputs)
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,'Vertices')
        sv_set_socket(node.inputs['Vertices'],points)
        for out in node.outputs:
            sink = self.tree.nodes.new('NodeReroute')
            connect(self.tree,node,out.name,sink,sink.inputs[0].name)
        return node

    def valid(self,meshes):
        self.assertTrue(list(iter_meshes(meshes)))
        for mesh in iter_meshes(meshes):
            for row in (*mesh.edges,*mesh.faces):
                self.assertTrue(all(0 <= i < len(mesh.vertices) for i in row))

    def test_hull_modes(self):
        points = [[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[2.,2.,0.],[1.,1.,0.]]
        node = self.make('SvConvexHullNodeMK2',[points])
        node.hull_mode = '2D'
        node.plane = 'Z'
        for inside,outside in ((False,True),(True,True),(True,False)):
            node.inside,node.outside = inside,outside
            node.process()
            mesh = node.outputs['Mesh'].sv_get()[0]
            self.assertIs(mesh.vertices,node.outputs['Vertices'].sv_get()[0])
            if outside:
                self.assertIs(mesh.faces,node.outputs['Polygons'].sv_get()[0])
            else:
                self.assertEqual(mesh.faces,[])
            self.assertEqual(mesh.edges,[])
            self.valid([mesh])

    def test_delaunay_2d_mesh_only(self):
        points = [[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[2.,2.,0.],[0.8,0.7,0.]]
        node = self.make('DelaunayTriangulation2DNode',[points])
        node.process()
        mesh = node.outputs['Mesh'].sv_get()[0]
        np.testing.assert_array_equal(mesh.vertices,points)
        self.assertIs(mesh.faces,node.outputs['Polygons'].sv_get()[0])
        self.assertGreater(len(mesh.faces),0)
        self.valid([mesh])
        self.tree.links.remove(node.outputs['Polygons'].links[0])
        node.mesh_output_mode = 'MESH'
        node.process()
        self.valid(node.outputs['Mesh'].sv_get())

    @unittest.skipIf(scipy is None,'SciPy required')
    def test_delaunay_3d_join_and_nested(self):
        points = [[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[0.,0.,2.],[0.4,0.5,0.6]]
        for nested in (False,True):
            node = self.make('SvDelaunay3dMk2Node',[[points],[points]] if nested else [points])
            for join in (False,True):
                node.join = join
                node.process()
                meshes = node.outputs['Mesh'].sv_get()
                self.valid(meshes)
                def leaves(data,role):
                    return component_tree(data,role,flatten=True)
                def compare(a,b):
                    if isinstance(a,np.ndarray) or isinstance(b,np.ndarray):
                        np.testing.assert_array_equal(a,b)
                    elif isinstance(a,(list,tuple)):
                        self.assertEqual(len(a),len(b))
                        for x,y in zip(a,b):
                            compare(x,y)
                    else:
                        self.assertEqual(a,b)
                for name,role in (('Vertices','vertices'),('Edges','edges'),('Faces','faces')):
                    compare(component_tree(meshes,role),node.outputs[name].sv_get())
