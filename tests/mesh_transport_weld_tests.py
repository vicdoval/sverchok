# SPDX-License-Identifier: GPL-3.0-or-later
"""Transport parity of the merged GRID node, including provenance."""
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh, component_tree
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect
from sverchok.nodes.modifier_change.merge_by_distance_numpy import OUTPUT_NAMES


class MeshTransportWeldTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def make(self,native,output='BOTH'):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvMergeByDistanceNumpyNode')
        node.neighbor_backend = 'GRID_PY'
        node.mesh_data = True
        node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
        node.mesh_output_mode = output
        return node

    def test_metadata_and_nested_matching(self):
        v = [[0,0,0],[0,0,0],[1,0,0],[1,0,0],[1,1,0],[1,1,0],[0,1,0]]
        e = [[0,2],[1,3],[2,4]]
        f = [[0,2,4,6],[1,3,5,6]]
        for numpy in (False,True):
            vs = np.asarray(v,dtype=np.float32) if numpy else v
            mesh = SvMesh(vs,e,f)
            for match in ('REPEAT','CYCLE','SHORT'):
                results = []
                for native in (False,True):
                    node = self.make(native,'BOTH' if native else 'COMPONENTS')
                    node.list_match = match
                    node.numpy_vertices = node.numpy_edges = numpy
                    if native:
                        self.source(node,'Mesh',[[mesh,mesh],[mesh]])
                        self.sink(node,'Mesh')
                    else:
                        for name,data in zip(node.mesh_component_inputs,(vs,e,f)):
                            self.source(node,name,[[data,data],[data]])
                    for name,data in (
                        ('VertData',list('abcdefg')),
                        ('EdgeData',['e0','e1','e2']),
                        ('FaceData',['first','duplicate'])):
                        self.source(node,name,data)
                    for name in OUTPUT_NAMES:
                        self.sink(node,name)
                    node.process()
                    data = [node.outputs[name].sv_get() for name in OUTPUT_NAMES]
                    results.append(data)
                    if native:
                        out = node.outputs['Mesh'].sv_get()
                        self.assertEqual([len(g) for g in out],[2,1])
                        for i,group in enumerate(out):
                            for j,m in enumerate(group):
                                for value,tree in zip((m.vertices,m.edges,m.faces),data):
                                    self.assertIs(value,tree[i][j])
                        self.assertEqual(data[8][0][0],[[0,1],[2,3],[4,5],[6]])
                        self.assertEqual(data[10][0][0],[[0,1]])
                def plain(x):
                    if isinstance(x,np.ndarray):
                        return x.tolist()
                    if isinstance(x,(list,tuple)):
                        return [plain(y) for y in x]
                    return x
                self.assertEqual(plain(results[0]),plain(results[1]))
                np.testing.assert_array_equal(vs,v)

    def test_mesh_only_and_reference_restriction(self):
        node = self.make(True,'MESH')
        mesh = SvMesh([[0,0,0],[0,0,0],[1,0,0],[0,1,0]],[[0,2]],[[0,2,3],[1,2,3]])
        self.source(node,'Mesh',[mesh])
        self.sink(node,'Mesh')
        node.process()
        out = node.outputs['Mesh'].sv_get()[0]
        self.assertEqual(len(out.vertices),3)
        self.assertEqual(len(out.edges),3)
        self.assertEqual(len(out.faces),1)
        node.mode = 'REFERENCE'
        with self.assertRaisesRegex(NotImplementedError,'Mesh input requires GRID'):
            node.process()
        node.mode = 'FAST'
        sv_set_socket(node.inputs['Mesh'],[])
        node.process()
        self.assertEqual(node.outputs['Mesh'].sv_get(),[])

    def test_lazy_sockets_keep_legacy_order(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvMergeByDistanceNumpyNode')
        self.assertNotIn('Mesh',node.inputs)
        self.assertNotIn('Mesh',node.outputs)
        self.source(node,'Vertices',[[[0,0,0]]])
        self.sink(node,'Vertices')
        node.mesh_input_mode = 'MESH'
        node.mesh_output_mode = 'MESH'
        self.assertTrue(node.inputs['Vertices'].is_linked)
        self.assertTrue(node.outputs['Vertices'].is_linked)
        self.assertFalse(node.inputs['Vertices'].hide)
        self.assertFalse(node.outputs['Vertices'].hide)
