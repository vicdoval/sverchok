# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh output from SciPy-dependent spatial generators."""
import unittest
from sverchok.dependencies import scipy
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.mesh_transport import iter_meshes, component_tree
from sverchok.tests.mesh_transport_tests import connect


@unittest.skipIf(scipy is None,'SciPy required')
class MeshTransportSpatialExtraTests(EmptyTreeTestCase):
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

    def verify(self,node):
        node.process()
        meshes = node.outputs['Mesh'].sv_get()
        self.assertTrue(list(iter_meshes(meshes)))
        def compare(a,b):
            if a is b:
                return
            self.assertIsInstance(a,(list,tuple))
            self.assertIsInstance(b,(list,tuple))
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):
                compare(x,y)
        for name,role in (('Vertices','vertices'),('Edges','edges'),('Faces','faces')):
            compare(component_tree(meshes,role),node.outputs[name].sv_get())
        for mesh in iter_meshes(meshes):
            self.assertGreater(len(mesh.vertices),0)
            for row in (*mesh.edges,*mesh.faces):
                self.assertTrue(all(0 <= i < len(mesh.vertices) for i in row))

    def test_concave_hull(self):
        points = [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.2,0.3,0.4]]
        node = self.make('SvConcaveHullNode',[[points],[points]])
        node.alpha = 10
        for normals in (False,True):
            node.normals = normals
            self.verify(node)

    def test_voronoi_3d(self):
        # Non-cospherical outer points with interior sites.
        points = [[0.,0.,0.],[3.,0.,0.],[0.,4.,0.],[0.,0.,5.],
                  [0.5,0.6,0.7],[0.8,0.9,1.1]]
        node = self.make('SvExVoronoi3DNode',[points])
        node.do_clip = False
        for mode in ('REGIONS','RIDGES'):
            node.out_mode = mode
            for join in (False,True):
                node.join = join
                self.verify(node)

    def test_voronoi_sphere(self):
        points = [[1.,1.,1.],[-1.,-1.,1.],[-1.,1.,-1.],[1.,-1.,-1.]]
        node = self.make('SvExVoronoiSphereNode',[points])
        self.verify(node)
        self.tree.links.remove(node.outputs['Vertices'].links[0])
        self.tree.links.remove(node.outputs['Edges'].links[0])
        self.tree.links.remove(node.outputs['Faces'].links[0])
        node.mesh_output_mode = 'MESH'
        node.process()
        self.assertEqual(len(node.outputs['Mesh'].sv_get()[0].faces),4)
