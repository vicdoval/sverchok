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
                np.testing.assert_allclose(a.vertices,b.vertices,atol=1e-6)
                np.testing.assert_equal(a.edges,b.edges)
                self.assertEqual(a.faces.to_list(),b.faces.to_list())
                for name in extra:
                    np.testing.assert_equal(old.outputs[name].sv_get(),new.outputs[name].sv_get())
                self.assertEqual(mesh.to_pydata(),original)
