# SPDX-License-Identifier: GPL-3.0-or-later
"""Transport parity for Smooth and Dissolve; existing kernels unchanged."""
import copy
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect


def plain(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,(tuple,list)):
        return [plain(item) for item in value]
    return value


class MeshTransportCleanupTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_smooth_parity(self):
        self.tree.sv_process = False
        for laplacian in (False,True):
            for numpy in (False,True):
                for use_numba in (False,True):
                    v = [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[0.6,0.5,0.2]]
                    e = [[0,1],[1,2],[2,3],[3,0],[0,4],[1,4],[2,4],[3,4]]
                    f = [[0,1,4],[1,2,4],[2,3,4],[3,0,4]]
                    before = copy.deepcopy((v,e,f))
                    results = []
                    for native in (False,True):
                        node = self.tree.nodes.new('SvSmoothNode')
                        node.laplacian = laplacian
                        node.use_numba = use_numba
                        node.output_numpy_vertices = numpy
                        node.output_numpy_edges = numpy
                        node.iterations = 2
                        node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                        node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                        if native:
                            self.source(node,'Mesh',[SvMesh(v,e,f)])
                            self.sink(node,'Mesh')
                        else:
                            for name,value in zip(('Vertices','Edges','Faces'),(v,e,f)):
                                self.source(node,name,[value])
                        self.source(node,'VertMask',[[0,0,0,0,1]])
                        names = ('Vertices','Edges','Faces')
                        for name in names:
                            self.sink(node,name)
                        node.process()
                        data = [node.outputs[name].sv_get()[0] for name in names]
                        results.append(data)
                        if native:
                            mesh = node.outputs['Mesh'].sv_get()[0]
                            for value,out in zip((mesh.vertices,mesh.edges,mesh.faces),data):
                                self.assertIs(value,out)
                    np.testing.assert_allclose(results[0][0],results[1][0],atol=1e-6)
                    self.assertEqual(plain(results[0][1:]),plain(results[1][1:]))
                    self.assertEqual((v,e,f),before)

    def test_dissolve_parity_and_unmasked(self):
        self.tree.sv_process = False
        v = [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]]
        e = [[0,1],[1,2],[2,3],[3,0],[0,2]]
        f = [[0,1,2],[0,2,3]]
        before = copy.deepcopy((v,e,f))
        for masked in (False,True):
            results = []
            for native in (False,True):
                node = self.tree.nodes.new('SvDissolveMeshElements')
                node.mask_mode = 'Edges'
                node.use_verts = False
                node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                if native:
                    self.source(node,'Mesh',[SvMesh(v,e,f)])
                    self.sink(node,'Mesh')
                else:
                    for name,value in zip(('Verts','Edges','Faces'),(v,e,f)):
                        self.source(node,name,[value])
                if masked:
                    self.source(node,'Mask',[[False,False,False,False,True]])
                names = [s.name for s in node.outputs if s.name != 'Mesh']
                for name in names:
                    self.sink(node,name)
                node.process()
                data = [node.outputs[name].sv_get() for name in names]
                results.append(data)
                if native:
                    mesh = node.outputs['Mesh'].sv_get()[0]
                    for value,out in zip((mesh.vertices,mesh.edges,mesh.faces),data):
                        self.assertIs(value,out[0])
                    if not masked:
                        self.assertIs(mesh.vertices,v)
                        self.assertIs(mesh.edges,e)
                        self.assertIs(mesh.faces,f)
            self.assertEqual(plain(results[0]),plain(results[1]))
            self.assertEqual((v,e,f),before)
