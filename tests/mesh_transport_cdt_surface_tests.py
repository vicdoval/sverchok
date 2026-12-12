# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.utils.surface import SvSurface
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


class FlatSurface(SvSurface):
    def get_u_min(self): return 0.
    def get_u_max(self): return 1.
    def get_v_min(self): return 0.
    def get_v_max(self): return 1.
    def evaluate(self,u,v): return np.array([u,v,0.])
    def evaluate_array(self,us,vs): return np.column_stack((us,vs,np.zeros_like(us)))


class MeshTransportCdtSurfaceTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_constrained_triangulation(self):
        self.tree.sv_process = False
        v = [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]]
        e = [[0,1],[1,2],[2,3],[3,0]]
        f = [[0,1,2,3]]
        for mode in ('convex','inside'):
            results = []
            for native in (False,True):
                node = self.tree.nodes.new('SvDelaunay2DCdt')
                node.mode = mode
                node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                if native:
                    self.source(node,'Mesh',[SvMesh(v,e,f)])
                    self.sink(node,'Mesh')
                else:
                    for name,data in zip(('Verts','Edges','Faces'),(v,e,f)):
                        self.source(node,name,[data])
                self.source(node,'Face data',[[42]])
                names = ('Verts','Edges','Faces','Face data')
                for name in names:
                    self.sink(node,name)
                node.process()
                result = [node.outputs[name].sv_get() for name in names]
                results.append(result)
                if native:
                    mesh = node.outputs['Mesh'].sv_get()[0]
                    for component,value in zip((mesh.vertices,mesh.edges,mesh.faces),result):
                        self.assertIs(component,value[0])
            self.assertEqual(results[0],results[1])

    def test_surface_grid_and_points(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            node = self.tree.nodes.new('SvExEvalSurfaceNode')
            node.mesh_output_mode = 'MESH'
            node.output_numpy = numpy
            node.samples_u = 4
            node.samples_v = 5
            self.source(node,'Surface',[FlatSurface()])
            self.sink(node,'Mesh')
            node.process()
            mesh = node.outputs['Mesh'].sv_get()[0]
            self.assertEqual((len(mesh.vertices),len(mesh.edges),len(mesh.faces)),(20,31,12))
            self.assertEqual(isinstance(mesh.vertices,np.ndarray),numpy)
            node.eval_mode = 'EXPLICIT'
            node.process()
            mesh = node.outputs['Mesh'].sv_get()[0]
            self.assertEqual(len(mesh.vertices),1)
            self.assertEqual(mesh.edges,[])
            self.assertEqual(mesh.faces,[])
