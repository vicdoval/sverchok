# SPDX-License-Identifier: GPL-3.0-or-later
"""Unchanged modifier kernels through both geometry representations."""
import copy
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportModifierTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_modifier_parity(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            for kind,setting in (('SvTriangulateNode','FIXED'),('SvTriangulateNode','BEAUTY'),
                                 ('SvFlipNormalsNode','mask'),('SvFlipNormalsNode','match'),
                                 ('SvRecalcNormalsNode',False),('SvRecalcNormalsNode',True)):
                v = [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[2.,0.,0.],[2.,1.,0.]]
                e = [[0,1],[1,2],[2,3],[3,0],[1,4],[4,5],[5,2]]
                f = [[0,1,2,3],[1,4,5,2]]
                if numpy:
                    v,e,f = np.asarray(v),np.asarray(e),np.asarray(f)
                orig = copy.deepcopy((v,e,f))
                mesh = SvMesh(v,e,f)
                results = []
                extras = ('FaceData','NewEdges','NewPolys') if kind == 'SvTriangulateNode' else ()
                names = ('Vertices','Edges','Polygons')
                for native in (False,True):
                    node = self.tree.nodes.new(kind)
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                    if kind == 'SvTriangulateNode':
                        node.quad_mode = setting
                        self.source(node,'FaceData',[[10,20]])
                    elif kind == 'SvFlipNormalsNode':
                        node.selected_mode = setting
                    else:
                        node.invert = setting
                    if native:
                        self.source(node,'Mesh',[mesh])
                        self.sink(node,'Mesh')
                    else:
                        for name,data in zip(names,(v,e,f)):
                            self.source(node,name,[data])
                    self.source(node,'Mask',[[True,False]])
                    for name in (*names,*extras):
                        self.sink(node,name)
                    node.process()
                    data = [node.outputs[name].sv_get() for name in (*names,*extras)]
                    results.append(data)
                    if native:
                        result = node.outputs['Mesh'].sv_get()[0]
                        for obj,out in zip((result.vertices,result.edges,result.faces),data):
                            self.assertIs(obj,out[0])
                        if kind == 'SvFlipNormalsNode':
                            self.assertIs(result.vertices,v)
                            self.assertIs(result.edges,e)
                # Compare the same kernel's output, including auxiliary face
                # data and new topology indices, without reordering.
                def plain(x):
                    if isinstance(x,np.ndarray):
                        return x.tolist()
                    if isinstance(x,(tuple,list)):
                        return [plain(y) for y in x]
                    return x
                self.assertEqual(plain(results[0]),plain(results[1]))
                self.assertEqual(plain((v,e,f)),plain(orig))

    def test_empty_collection_clears_outputs(self):
        self.tree.sv_process = False
        for kind in ('SvTriangulateNode','SvFlipNormalsNode','SvRecalcNormalsNode'):
            node = self.tree.nodes.new(kind)
            node.mesh_input_mode = 'MESH'
            node.mesh_output_mode = 'MESH'
            self.source(node,'Mesh',[])
            self.sink(node,'Mesh')
            node.process()
            self.assertEqual(node.outputs['Mesh'].sv_get(),[])
