# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.core.update_system import prepare_input_data
from sverchok.utils.mesh.mesh_transport import SvMesh, compose_meshes, component_tree


def connect(tree, source, out, target, inp):
    tree.links.new(source.outputs[out],target.inputs[inp])


def run_node(node):
    for socket in node.inputs:
        if socket.is_linked:
            prepare_input_data([socket.links[0].from_socket],[socket])
    node.process()


def build_chain(tree, native, numpy, n=4):
    tree.sv_process = False
    def make(kind):
        node = tree.nodes.new(kind)
        if hasattr(node,'mesh_input_mode'):
            node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
        if hasattr(node,'mesh_output_mode'):
            node.mesh_output_mode = 'MESH' if native else 'COMPONENTS'
        return node
    plane = make('SvPlaneNodeMk3')
    plane.numx = plane.numy = n
    plane.out_np = (numpy,)*3
    move = make('SvMoveNodeMk3')
    move.output_numpy = numpy
    move.movement_vectors = (0.25,0.5,1.0)
    sub = make('SvSubdivideNodeMK2')
    sub.out_np = (numpy,numpy,numpy,False)
    normals = make('SvGetNormalsNodeMk2')
    normals.implementation = 'MWE'
    normals.planar_faces = True
    normals.output_numpy = numpy
    viewer = make('SvMeshViewer')
    viewer.fast_mesh_update = False
    def link(a,out,b,inp):
        connect(tree,a,out,b,inp)
    if native:
        for a,b in ((plane,move),(move,sub),(sub,normals),(sub,viewer)):
            link(a,'Mesh',b,'Mesh')
    else:
        link(plane,'Vertices',move,'Vertices')
        link(move,'Vertices',sub,'Vertices')
        link(plane,'Edges',sub,'Edges')
        link(plane,'Polygons',sub,'Faces')
        link(sub,'Vertices',normals,'Vertices')
        link(sub,'Faces',normals,'Polygons')
        for src,dst in (('Vertices','vertices'),('Edges','edges'),('Faces','faces')):
            link(sub,src,viewer,dst)
    for name in ('Face Normals','Vertex Normals'):
        sink = tree.nodes.new('NodeReroute')
        link(normals,name,sink,sink.inputs[0].name)
    return plane,move,sub,normals,viewer


class MeshTransportTests(EmptyTreeTestCase):
    def test_reference_wrapper(self):
        for v,e,f in (([[0,0,0],[1,0,0],[0,1,0]],[[0,1]],[[0,1,2]]),
                      (np.zeros((3,3),dtype=np.float32),np.array([[0,1]],dtype=np.int32),
                       np.array([[0,1,2]],dtype=np.int32))):
            mesh = compose_meshes([v],[e],[f])[0]
            self.assertIs(mesh.vertices,v)
            self.assertIs(mesh.edges,e)
            self.assertIs(mesh.faces,f)
            moved = mesh.with_vertices(np.ones((3,3)))
            self.assertIs(moved.edges,e)
            self.assertIs(moved.faces,f)
            self.assertIs(component_tree([moved],'faces')[0],f)
            private = mesh.copy()
            private.vertices[0][0] = 100
            self.assertNotEqual(v[0][0],100)
            with self.assertRaises(ValueError):
                mesh.with_vertices([[0,0,0]])

    def test_nested_and_mixed(self):
        a,b = [[0,0,0],[1,0,0],[0,1,0]],np.zeros((4,3))
        f = [[0,1,2],[0,1,2,3]]
        meshes = compose_meshes([[a],[b]],[[[]],[[]]],[[[]],[f]])
        self.assertIs(meshes[0][0].vertices,a)
        self.assertIs(meshes[1][0].faces,f)
        self.assertEqual(compose_meshes([]),[])
        self.assertEqual(len(compose_meshes([[]])),1)

    def test_pipeline_lists_and_numpy(self):
        for numpy in (False,True):
            results = []
            for native in (False,True):
                nodes = build_chain(self.tree,native,numpy)
                for node in nodes:
                    run_node(node)
                plane,move,sub,normals,viewer = nodes
                if native:
                    start = plane.outputs['Mesh'].sv_get()[0]
                    moved = move.outputs['Mesh'].sv_get()[0]
                    self.assertIs(start.edges,moved.edges)
                    self.assertIs(start.faces,moved.faces)
                    self.assertTrue(np.allclose(np.asarray(start.vertices)[:,2],0))
                    self.assertTrue(np.allclose(np.asarray(moved.vertices)[:,2],1))
                    mesh = sub.outputs['Mesh'].sv_get()[0]
                    v,e,f = mesh.vertices,mesh.edges,mesh.faces
                    private = viewer.inputs['Mesh'].sv_get()
                    # BMesh pydata stores vertices as immutable coordinate tuples.
                    # Mutate the private outer list (or ndarray row), not a tuple.
                    private[0].vertices[0] = (9999, 0, 0)
                    self.assertNotEqual(v[0][0],9999)
                else:
                    v,e,f = (sub.outputs[name].sv_get()[0] for name in ('Vertices','Edges','Faces'))
                obj = viewer.outputs['Objects'].sv_get()[0]
                self.assertEqual(len(obj.data.vertices),len(v))
                self.assertEqual(len(obj.data.polygons),len(f))
                results.append((np.asarray(v),np.asarray(e),np.asarray(f),
                                np.asarray(normals.outputs['Face Normals'].sv_get()[0]),
                                np.asarray(normals.outputs['Vertex Normals'].sv_get()[0])))
            # BMesh ordering can vary; compare coordinates and geometric counts,
            # and normal values on the planar test grid.
            for result in results:
                self.assertEqual(len(result[0]),49)
                self.assertEqual(len(result[2]),36)
                np.testing.assert_allclose(np.abs(result[3][:,2]),1,atol=1e-6)
                np.testing.assert_allclose(np.abs(result[4][:,2]),1,atol=1e-6)
            a,b = (sorted(map(tuple,result[0].round(5))) for result in results)
            np.testing.assert_allclose(a,b,atol=1e-5)

    def test_compose_decompose_identity(self):
        self.tree.sv_process = False
        compose = self.tree.nodes.new('SvMeshComposeNode')
        decompose = self.tree.nodes.new('SvMeshDecomposeNode')
        connect(self.tree,compose,'Mesh',decompose,'Mesh')
        verts,edges,faces = np.zeros((3,3)),[[0,1]],[[0,1,2]]
        for name,value in zip(('Vertices','Edges','Faces'),(verts,edges,faces)):
            src = self.tree.nodes.new('NodeReroute')
            connect(self.tree,src,src.outputs[0].name,compose,name)
            sv_set_socket(compose.inputs[name],[value])
            sink = self.tree.nodes.new('NodeReroute')
            connect(self.tree,decompose,name,sink,sink.inputs[0].name)
        compose.process()
        run_node(decompose)
        for name,value in zip(('Vertices','Edges','Faces'),(verts,edges,faces)):
            self.assertIs(decompose.outputs[name].sv_get()[0],value)
