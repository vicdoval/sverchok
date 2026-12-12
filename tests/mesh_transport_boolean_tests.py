# SPDX-License-Identifier: GPL-3.0-or-later
"""Boolean operands can independently use Mesh or traditional components."""
import os
import numpy as np
from unittest.mock import patch
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect
from sverchok.tests.mesh_boolean_fixtures import box_grid
from sverchok.nodes.modifier_make.boolean_manifold3d import MANIFOLD_AVAILABLE


class MeshTransportBooleanTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_pair_and_accumulate(self):
        self.tree.sv_process = False
        v,f = box_grid(n=1)
        meshes = [SvMesh((v+offset).tolist(),[],f) for offset in
                  ([0,0,0],[.4,.2,.1],[.8,.4,.2])]
        kinds = ['SvMeshBooleanNpNode','SvInternalBooleanNode']
        if os.environ.get('MESH_TRANSPORT_REQUIRE_MANIFOLD') == '1':
            self.assertTrue(MANIFOLD_AVAILABLE, 'Manifold test job must not silently skip backend')
        if MANIFOLD_AVAILABLE:
            kinds.append('SvManifoldBooleanNode')
        for kind in kinds:
            for nested in (False,True):
                for mixed in (False,True):
                    if nested and mixed:
                        continue
                    results = []
                    for native in (False,True):
                        node = self.tree.nodes.new(kind)
                        node.nest_objs = nested
                        node.out_last = False
                        if kind == 'SvMeshBooleanNpNode':
                            node.operation = 'UNION'
                            node.acceleration = 'BVH'
                            node.advanced_outputs = True
                        else:
                            node.selected_mode = 'JOIN'
                            if kind == 'SvManifoldBooleanNode':
                                node.track_origins = True
                        node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                        node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                        operands = [('Nested',meshes)] if nested else [('A',[meshes[0]]),('B',[meshes[1]])]
                        for suffix,values in operands:
                            vn,fn,mn = node.operand_names(suffix)
                            if native and not (mixed and suffix == 'B'):
                                self.source(node,mn,values)
                            else:
                                self.source(node,vn,[m.vertices for m in values])
                                self.source(node,fn,[m.faces for m in values])
                        names = [s.name for s in node.outputs if s.name != 'Mesh']
                        for name in names:
                            self.sink(node,name)
                        if native:
                            self.sink(node,'Mesh')
                        node.process()
                        data = [node.outputs[name].sv_get() for name in names]
                        results.append(data)
                        if native:
                            output = node.outputs['Mesh'].sv_get()
                            self.assertEqual(len(output),2 if nested else 1)
                            for i,m in enumerate(output):
                                self.assertIs(m.vertices,data[0][i])
                                self.assertIs(m.faces,data[names.index('Faces' if kind == 'SvMeshBooleanNpNode' else 'Polygons')][i])
                                if kind == 'SvMeshBooleanNpNode':
                                    self.assertIs(m.edges,data[1][i])
                                else:
                                    self.assertEqual(m.edges,[])
                                self.assertGreater(len(m.faces),0)
                    # Compare all exact NumPy kernel results; Blender/Manifold
                    # may reorder indices, so compare counts and coordinates.
                    if kind == 'SvMeshBooleanNpNode':
                        self.assertEqual(results[0],results[1])
                    else:
                        for a,b in zip(results[0][0],results[1][0]):
                            self.assertEqual(sorted(map(tuple,a)),sorted(map(tuple,b)))

    def test_numpy_mesh_only(self):
        self.tree.sv_process = False
        v,f = box_grid(n=1)
        node = self.tree.nodes.new('SvMeshBooleanNpNode')
        node.mesh_input_mode = 'MESH'
        node.mesh_output_mode = 'MESH'
        node.operation = 'UNION'
        self.source(node,'Mesh A',[SvMesh(v,[],f)])
        self.source(node,'Mesh B',[SvMesh(v+np.array([.3,.2,.1]),[],f)])
        self.sink(node,'Mesh')
        node.process()
        mesh = node.outputs['Mesh'].sv_get()[0]
        self.assertGreater(len(mesh.edges),0)
        self.assertGreater(len(mesh.faces),0)

    def test_manifold_unavailable_clears_mesh_output(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvManifoldBooleanNode')
        node.mesh_output_mode = 'MESH'
        self.sink(node,'Mesh')
        node.outputs['Mesh'].sv_set([SvMesh([[0,0,0]])])
        with patch('sverchok.nodes.modifier_make.boolean_manifold3d.MANIFOLD_AVAILABLE',False):
            node.process()
        self.assertEqual(node.outputs['Mesh'].sv_get(),[])
