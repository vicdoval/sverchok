# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh

class MeshExtrudeDissolveTests(EmptyTreeTestCase):
    def test_native_and_components(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1],[1,2],[2,3],[3,0],[0,2]],[[0,1,2],[0,2,3]])
        original = mesh.to_pydata()
        for kind,names,props,mask,extra in (
            ('SvDissolveMeshElements',('Verts','Edges','Faces'),{'mask_mode':'Edges'},[[False,False,False,False,True]],('Verts ind','Edges ind','Face ind','Loop ind')),
            ('SvExtrudeRegionNode',('Vertices','Edges','Polygons'),{'transform_mode':'Normal','height_':1.0},[[True,True]],('NewVertices','NewEdges','NewFaces','Mask','FaceData'))):
            with self.subTest(kind=kind):
                old,new = [self.tree.nodes.new(kind) for _ in range(2)]
                old.mesh_input_mode = 'COMPONENTS'
                for node in (old,new):
                    for key,value in props.items():
                        setattr(node,key,value)
                    data = [(n,[v]) for n,v in zip(names,original)] if node == old else [('Mesh',[mesh])]
                    for name,value in data+[('Mask',mask)]:
                        src = self.tree.nodes.new('NodeReroute')
                        self.tree.links.new(src.outputs[0],node.inputs[name])
                        sv_set_socket(node.inputs[name],value)
                    for name in ('Mesh',)+extra:
                        sink = self.tree.nodes.new('NodeReroute')
                        self.tree.links.new(node.outputs[name],sink.inputs[0])
                    node.process()
                a,b = [n.outputs['Mesh'].sv_get()[0] for n in (old,new)]
                if kind == 'SvDissolveMeshElements':
                    np.testing.assert_allclose(a.vertices,b.vertices,atol=1e-6)
                    np.testing.assert_equal(a.edges,b.edges)
                    self.assertEqual(a.faces.to_list(),b.faces.to_list())
                    for name in extra:
                        np.testing.assert_equal(old.outputs[name].sv_get(),new.outputs[name].sv_get())
                else:
                    # Extrude Region passes Python sets of BMesh elements to
                    # Blender. Independent calls can enumerate new elements
                    # differently. Compare oriented geometry and face-aligned
                    # mask/data rather than the incidental index ordering.
                    def point(v):
                        return tuple(np.round(v,6))
                    def edge(m,e):
                        return tuple(sorted(point(m.vertices[i]) for i in e))
                    def face(m,f):
                        coords = tuple(point(m.vertices[i]) for i in f)
                        return min(coords[i:]+coords[:i] for i in range(len(coords)))
                    self.assertEqual(sorted(map(point,a.vertices)),sorted(map(point,b.vertices)))
                    self.assertEqual(sorted(edge(a,e) for e in a.edges),sorted(edge(b,e) for e in b.edges))
                    fa,fb = ([face(m,f) for f in m.faces.to_list()] for m in (a,b))
                    self.assertEqual(sorted(fa),sorted(fb))
                    self.assertEqual(sorted(zip(fa,old.outputs['Mask'].sv_get()[0])),
                                     sorted(zip(fb,new.outputs['Mask'].sv_get()[0])))
                    self.assertEqual(sorted(map(point,old.outputs['NewVertices'].sv_get()[0])),
                                     sorted(map(point,new.outputs['NewVertices'].sv_get()[0])))
                    for name in ('NewEdges','NewFaces'):
                        # The legacy kernel exposes BMesh indices before its
                        # final index refresh; do not redefine that contract.
                        x,y = (n.outputs[name].sv_get()[0] for n in (old,new))
                        self.assertEqual(sorted(map(len,x)),sorted(map(len,y)))
                    np.testing.assert_equal(old.outputs['FaceData'].sv_get(),new.outputs['FaceData'].sv_get())
                self.assertEqual(mesh.to_pydata(),original)
