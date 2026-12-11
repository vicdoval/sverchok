# SPDX-License-Identifier: GPL-3.0-or-later
"""Origins and Mesh Clean keep their original algorithms."""
import copy
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportOriginsCleanTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def geometry(self,node,mesh,native):
        node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
        if native:
            self.source(node,'Mesh',[mesh])
        else:
            for name,data in zip(node.mesh_component_inputs,(mesh.vertices,mesh.edges,mesh.faces)):
                self.source(node,name,[data])

    def test_origins(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],
                      [[0,1],[1,2],[2,0],[0,3],[1,3],[2,3]],
                      [[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
        for mode in ('Verts','Edges','Faces'):
            for flat in (False,True):
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new('SvOrigins')
                    node.mode = mode
                    node.flat_matrix = flat
                    self.geometry(node,mesh,native)
                    for out in node.outputs:
                        self.sink(node,out.name)
                    node.process()
                    results.append([s.sv_get() for s in node.outputs])
                for a,b in zip(*results):
                    np.testing.assert_allclose(np.asarray(a),np.asarray(b))

    def test_clean(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[9.,9.,9.]],
                      [[0,1],[1,0],[1,2],[2,0],[0,0],[0,9]],
                      [[0,1,2],[2,1,0],[0,0,1],[0,1,9]])
        before = copy.deepcopy((mesh.vertices,mesh.edges,mesh.faces))
        for clean in (False,True):
            results = []
            for native in (False,True):
                node = self.tree.nodes.new('SvMeshCleanNode')
                for prop in ('remove_unreferenced_edges','remove_unreferenced_faces',
                             'remove_loose_verts','remove_duplicated_edges',
                             'remove_duplicated_faces','remove_degenerated_edges',
                             'remove_degenerated_faces'):
                    setattr(node,prop,clean)
                node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                self.geometry(node,mesh,native)
                names = [s.name for s in node.outputs if s.name != 'Mesh']
                for name in names:
                    self.sink(node,name)
                if native:
                    self.sink(node,'Mesh')
                node.process()
                result = [node.outputs[name].sv_get() for name in names]
                results.append(result)
                if native:
                    out = node.outputs['Mesh'].sv_get()[0]
                    for value,data in zip((out.vertices,out.edges,out.faces),result):
                        self.assertIs(value,data[0])
                    if clean:
                        for row in (*out.edges,*out.faces):
                            self.assertTrue(all(0 <= i < len(out.vertices) for i in row))
            self.assertEqual(results[0],results[1])
            self.assertEqual((mesh.vertices,mesh.edges,mesh.faces),before)
