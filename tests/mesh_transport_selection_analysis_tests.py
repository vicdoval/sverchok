# SPDX-License-Identifier: GPL-3.0-or-later
"""Parity for mesh-domain analyzers used by downstream visualization."""
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportSelectionAnalysisTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def compare(self,a,b):
        if isinstance(a,np.ndarray) or isinstance(b,np.ndarray):
            np.testing.assert_allclose(a,b)
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):
                self.compare(x,y)
        else:
            self.assertEqual(a,b)

    def test_select_modes(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            v = [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]]
            e = [[0,1],[1,2],[2,3],[3,0]]
            f = [[0,1,2,3]]
            if numpy:
                v,e,f = map(np.asarray,(v,e,f))
            for mode in ('ByNormal','BySphere','BySide','EdgeDir'):
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new('SvMeshSelectNodeMk2')
                    node.mode = mode
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    if native:
                        self.source(node,'Mesh',[SvMesh(v,e,f)])
                    else:
                        for name,data in zip(node.mesh_component_inputs,(v,e,f)):
                            self.source(node,name,[data])
                    for name in ('VerticesMask','EdgesMask','FacesMask'):
                        self.sink(node,name)
                    node.process()
                    results.append([s.sv_get() for s in node.outputs])
                self.compare(*results)

    def test_component_analyzer_modes(self):
        self.tree.sv_process = False
        v = [[0.,0.,0.],[2.,0.,0.],[2.,1.,0.],[0.,1.,0.]]
        e = [[0,1],[1,2],[2,3],[3,0]]
        f = [[0,1,2,3]]
        for mode,prop,value in (('Edges','edge_mode','Length'),('Faces','face_mode','Normal'),
                                ('Verts','vertex_mode','Normal')):
            for numpy in (False,True):
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new('SvComponentAnalyzerNode')
                    node.mode = mode
                    setattr(node,prop,value)
                    node.output_numpy = numpy
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    if native:
                        self.source(node,'Mesh',[SvMesh(v,e,f)])
                    else:
                        for name,data in zip(node.mesh_component_inputs,(v,e,f)):
                            self.source(node,name,[data])
                    self.sink(node,node.outputs[0].name)
                    node.process()
                    results.append(node.outputs[0].sv_get())
                    if native:
                        node.sv_update()
                        self.assertTrue(node.inputs['Mesh'].is_linked)
                        self.assertTrue(all(node.inputs[name].hide for name in node.mesh_component_inputs))
                self.compare(*results)
