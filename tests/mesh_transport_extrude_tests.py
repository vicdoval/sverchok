# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare existing extrusion/poke kernels across transport modes."""
import copy
import numpy as np
from mathutils import Matrix
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportExtrudeTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_extrusion_and_poke_parity(self):
        self.tree.sv_process = False
        for kind,mode in (('SvExtrudeRegionNode',None),
                          ('SvExtrudeEdgesNodeMk2','NUMPY'),
                          ('SvExtrudeEdgesNodeMk2','BMESH'),
                          ('SvPokeFacesNode',None)):
            with self.subTest(kind=kind,mode=mode):
                v = [[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]]
                e = [[0,1],[1,2],[2,3],[3,0]]
                f = [[0,1,2,3]]
                original = copy.deepcopy((v,e,f))
                mesh = SvMesh(v,e,f)
                face_name = 'Polygons' if kind == 'SvExtrudeRegionNode' else 'Faces'
                names = ('Vertices','Edges',face_name)
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new(kind)
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                    if mode:
                        node.implementation = mode
                    if 'Matrices' in node.inputs:
                        self.source(node,'Matrices',[Matrix.Translation((0,0,1))])
                    self.source(node,'FaceData',[[7]])
                    if native:
                        self.source(node,'Mesh',[mesh])
                        self.sink(node,'Mesh')
                    else:
                        for name,data in zip(names,(v,e,f)):
                            self.source(node,name,[data])
                    outputs = [s.name for s in node.outputs if s.name != 'Mesh']
                    for name in outputs:
                        self.sink(node,name)
                    node.process()
                    data = [node.outputs[name].sv_get() for name in outputs]
                    results.append(data)
                    if native:
                        out = node.outputs['Mesh'].sv_get()[0]
                        for obj,value in zip((out.vertices,out.edges,out.faces),data):
                            self.assertIs(obj,value[0])
                        for row in (*out.edges,*out.faces):
                            self.assertTrue(all(0 <= i < len(out.vertices) for i in row))
                def plain(x):
                    if isinstance(x,np.ndarray):
                        return x.tolist()
                    if isinstance(x,(list,tuple)):
                        return [plain(y) for y in x]
                    return x
                # BMesh extrusion consumes sets and may reorder generated
                # edges/faces between independent calls. Compare oriented
                # connectivity by coordinates, keeping face data and mask
                # attached to their corresponding polygons.
                if kind == 'SvExtrudeRegionNode' or mode == 'BMESH':
                    def canonical(data):
                        values = dict(zip(outputs,plain(data)))
                        coords = [tuple(round(x,6) for x in v) for v in values['Vertices'][0]]
                        def vertex(index):
                            # Some legacy NewEdges/NewFaces indices may be
                            # unassigned (-1) before pydata index updates.
                            return coords[index] if 0 <= index < len(coords) else (float(index),)
                        def edge(row):
                            return tuple(sorted(vertex(i) for i in row))
                        def face(row):
                            cycle = tuple(vertex(i) for i in row)
                            return min(cycle[i:]+cycle[:i] for i in range(len(cycle))) if cycle else ()
                        polys = values[face_name][0]
                        records = [(face(row), *(values[name][0][i] for name in ('FaceData','Mask')
                                                  if name in values and len(values[name][0]) == len(polys)))
                                   for i,row in enumerate(polys)]
                        result = [sorted(coords), sorted(edge(row) for row in values['Edges'][0]),
                                  sorted(records,key=repr)]
                        for name in ('FaceData','Mask'):
                            if name in values:
                                result.append(len(values[name][0]))
                                if len(values[name][0]) != len(polys):
                                    result.append(values[name][0])
                        result.extend((sorted(tuple(round(x,6) for x in row) for row in values['NewVertices'][0]),
                                       sorted(edge(row) for row in values['NewEdges'][0]),
                                       sorted(face(row) for row in values['NewFaces'][0])))
                        return result
                    self.assertEqual(canonical(results[0]),canonical(results[1]))
                else:
                    self.assertEqual(plain(results[0]),plain(results[1]))
                self.assertEqual((v,e,f),original)
