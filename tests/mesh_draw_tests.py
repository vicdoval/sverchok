# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless tests of attribute mapping and real Viewer Draw CPU batches."""
import numpy as np
from mathutils import Matrix
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.utils.mesh.mesh_draw_data import domain_colors
from sverchok.tests.mesh_transport_tests import connect, run_node


class MeshDrawTests(EmptyTreeTestCase):
    def setUp(self):
        super().setUp()
        self.tree.sv_process = False
        self.v = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[0.,0.,1.]])
        self.e = [[0,1],[1,2],[2,3],[3,0],[0,4]]
        self.f = [[0,1,2,3],[0,4,1]]
        self.mesh = SvMesh(self.v,self.e,self.f)

    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def test_global_scalar_range_mask_and_invalid(self):
        low, high = (0,0,0,1), (1,1,1,1)
        out = domain_colors([self.mesh,self.mesh],'FACE','SCALAR',
                            [[0,10],[20,np.nan]], [[True,False],[True,True]],
                            low=low,high=high,masked=(1,0,0,1),invalid=(1,0,1,1))
        np.testing.assert_array_equal(out[0],[[0,0,0,1],[1,0,0,1]])
        np.testing.assert_array_equal(out[1],[[1,1,1,1],[1,0,1,1]])
        constant = domain_colors([self.mesh],'FACE','SCALAR',[[3]],low=low,high=high)
        np.testing.assert_array_equal(constant[0],[[.5,.5,.5,1]]*2)
        fixed = domain_colors([self.mesh],'FACE','SCALAR',[[-10,20]],
                              low=low,high=high,value_range=(0,10))
        np.testing.assert_array_equal(fixed[0],[low,high])

    def test_strict_counts_and_color(self):
        for groups in ([[1,2,3]], [[1],[2]], [[]]):
            with self.assertRaises(ValueError):
                domain_colors([self.mesh],'FACE','SCALAR',groups)
        with self.assertRaises(ValueError):
            domain_colors([self.mesh],'FACE','BOOLEAN',[[0,2]])
        with self.assertRaises(ValueError):
            domain_colors([self.mesh],'FACE','SCALAR',[[1]],value_range=(2,1))
        c = domain_colors([self.mesh],'FACE','COLOR',[[[1,0,0],[0,1,0]]])
        np.testing.assert_array_equal(c[0],[[1,0,0,1],[0,1,0,1]])

    def test_all_domains_with_renderer(self):
        for domain, count in (('OBJECT',1),('VERTEX',5),('EDGE',5),('FACE',2)):
            node = self.tree.nodes.new('SvMeshDrawNode')
            node.domain = domain
            node.display_mode = 'COLOR'
            node.display_verts = True
            self.source(node,'Mesh',[self.mesh])
            colors = np.array([[i/max(1,count),0.2,0.3,1] for i in range(count)],dtype=np.float32)
            self.source(node,'Data',[colors])
            self.source(node,'Matrix',[Matrix.Translation((2,0,0))])
            geom,cfg = node.build_preview()
            self.assertIsNotNone(geom.points)
            self.assertIsNotNone(geom.lines)
            self.assertIsNotNone(geom.faces)
            np.testing.assert_allclose(geom.points.pos[::4],self.v+[2,0,0])
            if domain == 'VERTEX':
                np.testing.assert_array_equal(geom.points.color[::4],colors)
                np.testing.assert_array_equal(geom.lines.color[::4],colors[np.array(self.e)[:,0]])
                np.testing.assert_array_equal(geom.faces.color,colors)
            elif domain == 'EDGE':
                np.testing.assert_array_equal(geom.lines.color[::4],colors)
            elif domain == 'FACE':
                np.testing.assert_array_equal(geom.faces.color,np.repeat(colors,[6,3],axis=0))
            else:
                for batch in (geom.points,geom.lines,geom.faces):
                    np.testing.assert_array_equal(batch.color,np.repeat(colors,len(batch.color),axis=0))
        np.testing.assert_array_equal(self.v,[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1]])

    def test_empty_and_uniform(self):
        node = self.tree.nodes.new('SvMeshDrawNode')
        self.source(node,'Mesh',[])
        self.assertIsNone(node.build_preview()[0])
        node.display_verts = True
        sv_set_socket(node.inputs['Mesh'],[SvMesh(self.v)])
        geom,cfg = node.build_preview()
        self.assertIsNotNone(geom.points)
        self.assertIsNone(geom.faces)
        self.assertIsNone(geom.lines)

    def test_real_generator_connection_and_data_mismatch(self):
        plane = self.tree.nodes.new('SvPlaneNodeMk3')
        plane.mesh_output_mode = 'MESH'
        plane.numx = plane.numy = 3
        node = self.tree.nodes.new('SvMeshDrawNode')
        node.display_mode = 'SCALAR'
        node.domain = 'FACE'
        connect(self.tree,plane,'Mesh',node,'Mesh')
        self.source(node,'Data',[[0,1,2,3]])
        run_node(plane)
        # Real Mesh socket transfer, not just direct input cache injection.
        from sverchok.core.update_system import prepare_input_data
        prepare_input_data([plane.outputs['Mesh']], [node.inputs['Mesh']])
        mesh = plane.outputs['Mesh'].sv_get()[0]
        self.assertIs(node.inputs['Mesh'].sv_get(deepcopy=False)[0],mesh)
        geom,cfg = node.build_preview()
        self.assertEqual(len(geom.faces.idx),8)
        sv_set_socket(node.inputs['Data'],[[0,1]])
        with self.assertRaisesRegex(ValueError,'expected 1 or 4'):
            node.build_preview()

    def test_nested_meshes_broadcast(self):
        node = self.tree.nodes.new('SvMeshDrawNode')
        node.domain = 'OBJECT'
        node.display_mode = 'BOOLEAN'
        node.display_verts = True
        self.source(node,'Mesh',[[self.mesh],[SvMesh([[3,4,5]])]])
        self.source(node,'Data',[[True],[False]])
        geom,cfg = node.build_preview()
        colors = geom.points.color[::4]
        np.testing.assert_allclose(colors[:5],np.tile(node.high_color,(5,1)))
        np.testing.assert_allclose(colors[5],node.low_color)
        self.assertEqual(len(geom.points.pos),24)
