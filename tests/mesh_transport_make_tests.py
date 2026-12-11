# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh construction transport parity with unchanged geometry kernels."""
import copy
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportMakeTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_surface_operations(self):
        self.tree.sv_process = False
        for kind,setting in (('SvFillsHoleNodeMK2',None),
                             ('SvSolidifyNodeMk2','Sverchok'),
                             ('SvSolidifyNodeMk2','Blender'),
                             ('SvWireframeNode',None),
                             ('SvDualMeshNodeMK2',0),
                             ('SvDualMeshNodeMK2',1)):
            with self.subTest(kind=kind,setting=setting):
                if kind == 'SvDualMeshNodeMK2':
                    v = [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]
                    e = [[0,1],[1,2],[2,0],[0,3],[1,3],[2,3]]
                    f = [[0,2,1],[0,1,3],[1,2,3],[2,0,3]]
                else:
                    v = [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]]
                    e = [[0,1],[1,2],[2,3],[3,0]]
                    f = [] if kind == 'SvFillsHoleNodeMK2' else [[0,1,2,3]]
                original = copy.deepcopy((v,e,f))
                mesh = SvMesh(v,e,f)
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new(kind)
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                    if kind == 'SvSolidifyNodeMk2':
                        node.implementation = setting
                    if kind == 'SvDualMeshNodeMK2':
                        node.dual_mesh_levels = setting
                    names = node.mesh_component_outputs
                    if native:
                        self.source(node,'Mesh',[mesh])
                        self.sink(node,'Mesh')
                    else:
                        for name,value in zip(node.mesh_component_inputs,(v,e,f)):
                            if name:
                                self.source(node,name,[value])
                    output_names = [socket.name for socket in node.outputs if socket.name != 'Mesh']
                    for name in output_names:
                        self.sink(node,name)
                    node.process()
                    data = {name:node.outputs[name].sv_get() for name in output_names}
                    results.append(data)
                    if native:
                        out = node.outputs['Mesh'].sv_get()[0]
                        for obj,name in zip((out.vertices,out.edges,out.faces),names):
                            self.assertIs(obj,data[name][0])
                        for row in (*out.edges,*out.faces):
                            self.assertTrue(all(0 <= i < len(out.vertices) for i in row))
                        if kind == 'SvDualMeshNodeMK2' and setting == 0:
                            self.assertIs(out.vertices,v)
                            self.assertIs(out.edges,e)
                            self.assertIs(out.faces,f)
                # Compare coordinates, oriented connectivity and face
                # attributes; BMesh order is not a stable cross-call contract.
                def canonical(data):
                    coords = [tuple(round(float(x),6) for x in row) for row in data[names[0]][0]]
                    def face(row):
                        cycle = tuple(coords[i] for i in row)
                        return min(cycle[i:]+cycle[:i] for i in range(len(cycle))) if cycle else ()
                    edges = sorted(tuple(sorted(coords[i] for i in row)) for row in data[names[1]][0])
                    faces = data[names[2]][0]
                    records = [(face(row), data['Pols Group'][0][i] if 'Pols Group' in data else None)
                               for i,row in enumerate(faces)]
                    aux = []
                    for name in ('New Pols','Rim Pols'):
                        if name in data:
                            aux.append(sorted(face(row) for row in data[name][0]))
                    if 'New Verts Mask' in data:
                        aux.append(sorted(zip(coords,data['New Verts Mask'][0])))
                    if 'dual_mesh_levels' in data:
                        aux.append(data['dual_mesh_levels'])
                    return sorted(coords),edges,sorted(records),aux
                self.assertEqual(canonical(results[0]),canonical(results[1]))
                self.assertEqual((v,e,f),original)
