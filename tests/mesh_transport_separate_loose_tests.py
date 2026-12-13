# SPDX-License-Identifier: GPL-3.0-or-later
"""Transport parity of the newly merged Separate Loose MK2."""
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportSeparateLooseTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_components_and_mesh_parity(self):
        self.tree.sv_process = False
        v = [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.],[9.,9.,9.]]
        e = [[0,1],[1,2],[2,0],[0,3],[3,4],[4,0]]
        f = [[0,1,2],[0,3,4]]
        for backend in ('PYTHON','NUMPY','NUMBA','AUTO'):
            for mode in ('VERTEX','EDGE'):
                for grouped in (False,True):
                    for numpy in (False,True):
                        meshes = [SvMesh(v,e,f),SvMesh([[5.,5.,5.]])]
                        results = []
                        for native in (False,True):
                            node = self.tree.nodes.new('SvSeparateMeshNodeMk2')
                            node.backend = backend
                            node.connectivity = mode
                            node.group_by_mesh = grouped
                            node.include_isolated = False
                            node.numpy_output = numpy
                            node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                            node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                            if native:
                                self.source(node,'Mesh',meshes)
                                self.sink(node,'Mesh')
                            else:
                                for name,role in zip(node.mesh_component_inputs,('vertices','edges','faces')):
                                    self.source(node,name,[getattr(m,role) for m in meshes])
                            names = [s.name for s in node.outputs if s.name!='Mesh']
                            for name in names:
                                self.sink(node,name)
                            node.process()
                            result = [node.outputs[name].sv_get() for name in names]
                            results.append(result)
                            if native:
                                output = node.outputs['Mesh'].sv_get()
                                if grouped:
                                    self.assertEqual(len(output),2)
                                    self.assertEqual(output[1],[])
                                    for i,group in enumerate(output):
                                        for j,m in enumerate(group):
                                            for component,data in zip((m.vertices,m.edges,m.faces),result):
                                                self.assertIs(component,data[i][j])
                                else:
                                    for j,m in enumerate(output):
                                        for component,data in zip((m.vertices,m.edges,m.faces),result):
                                            self.assertIs(component,data[j])
                        def plain(x):
                            if isinstance(x,np.ndarray):
                                return x.tolist()
                            if isinstance(x,(list,tuple)):
                                return [plain(y) for y in x]
                            return x
                        self.assertEqual(plain(results[0]),plain(results[1]))

    def test_mesh_only_and_empty_groups(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvSeparateMeshNodeMk2')
        node.mesh_input_mode = 'MESH'
        node.mesh_output_mode = 'MESH'
        node.group_by_mesh = True
        node.include_isolated = False
        self.source(node,'Mesh',[SvMesh([[0,0,0],[1,0,0]],[[0,1]]),SvMesh([[5,0,0]])])
        self.sink(node,'Mesh')
        node.process()
        output = node.outputs['Mesh'].sv_get()
        self.assertEqual([len(g) for g in output],[1,0])
        self.assertEqual(output[0][0].edges,[[0,1]])
        sv_set_socket(node.inputs['Mesh'],[])
        node.process()
        self.assertEqual(node.outputs['Mesh'].sv_get(),[])
