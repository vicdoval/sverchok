# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 1 compatibility: no geometry kernel changes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import bpy
import numpy as np
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh, component_tree, map_meshes
from sverchok.utils.sv_json_export import JSONExporter
from sverchok.utils.sv_json_import import JSONImporter
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect, run_node, build_chain


class MeshTransportCompatibilityTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_move_matching_and_nested_groups(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            for matching in ('REPEAT','CYCLE','SHORT'):
                for nested in (False,True):
                    a = [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]
                    b = [[2.,0.,0.],[3.,0.,0.],[3.,1.,0.],[2.,1.,0.]]
                    if numpy:
                        a,b = np.array(a),np.array(b)
                    mesh_a = SvMesh(a,[[0,1]],[[0,1,2]])
                    mesh_b = SvMesh(b,[[0,1],[1,2]],[[0,1,2,3]])
                    meshes = [[mesh_a,mesh_b],[mesh_b]] if nested else [mesh_a,mesh_b]
                    vectors = [[[(0,0,1)],[(0,0,2)],[(0,0,3)]],
                               [[(0,0,4)]]] if nested else [[(0,0,1)],[(0,0,2)],[(0,0,3)]]
                    # SHORT also matches vertices within an object, not just
                    # the object list. Use per-vertex inputs of equal length
                    # for the topology-preserving cases; test truncation below.
                    strengths = [[1]]
                    if matching == 'SHORT':
                        vectors = [[[(0,0,1)]*3,[(0,0,2)]*4],
                                   [[(0,0,4)]*4]] if nested else [[(0,0,1)]*3,[(0,0,2)]*4]
                        strengths = [[[1]*3,[1]*4],[[1]*4]] if nested else [[1]*3,[1]*4]
                    nodes = []
                    for native in (False,True):
                        move = self.tree.nodes.new('SvMoveNodeMk3')
                        move.list_match = matching
                        move.output_numpy = numpy
                        move.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                        move.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                        if native:
                            self.source(move,'Mesh',meshes)
                            self.sink(move,'Mesh')
                        else:
                            self.source(move,'Vertices',component_tree(meshes,'vertices'))
                        self.source(move,'Movement Vectors',vectors)
                        self.source(move,'Strength',strengths)
                        self.sink(move,'Vertices')
                        move.process()
                        nodes.append(move)
                    legacy,native = nodes
                    def compare(a,b):
                        if isinstance(a,np.ndarray):
                            self.assertIsInstance(b,np.ndarray)
                            np.testing.assert_array_equal(a,b)
                        elif isinstance(a,(list,tuple)):
                            self.assertEqual(len(a),len(b))
                            for x,y in zip(a,b):
                                compare(x,y)
                        else:
                            self.assertEqual(a,b)
                    compare(legacy.outputs['Vertices'].sv_get(),native.outputs['Vertices'].sv_get())
                    def verify(mesh):
                        source = mesh_a if len(mesh.vertices)==3 else mesh_b
                        self.assertIs(mesh.edges,source.edges)
                        self.assertIs(mesh.faces,source.faces)
                    map_meshes(native.outputs['Mesh'].sv_get(),verify)

    def test_move_rejects_vertex_count_changes(self):
        self.tree.sv_process = False
        for matching, vectors in (('SHORT', [[(0,0,1)]]),
                                  ('REPEAT', [[(0,0,1)]*4])):
            move = self.tree.nodes.new('SvMoveNodeMk3')
            move.mesh_input_mode = 'MESH'
            move.mesh_output_mode = 'MESH'
            move.list_match = matching
            mesh = SvMesh([[0,0,0],[1,0,0],[0,1,0]],[[0,1]],[[0,1,2]])
            self.source(move,'Mesh',[mesh])
            self.source(move,'Movement Vectors',vectors)
            self.source(move,'Strength',[[1]])
            self.sink(move,'Mesh')
            with self.assertRaisesRegex(ValueError,'preserve vertex count'):
                move.process()

    def test_both_modes_and_branch_isolation(self):
        self.tree.sv_process = False
        plane = self.tree.nodes.new('SvPlaneNodeMk3')
        plane.mesh_output_mode = 'BOTH'
        plane.out_np = (True,True,True)
        a,b = (self.tree.nodes.new('SvMoveNodeMk3') for _ in range(2))
        for move,z in ((a,1),(b,2)):
            move.mesh_input_mode = 'MESH'
            move.mesh_output_mode = 'BOTH'
            move.output_numpy = True
            move.movement_vectors = (0,0,z)
            connect(self.tree,plane,'Mesh',move,'Mesh')
            connect(self.tree,plane,'Vertices',move,'Vertices')
            self.sink(move,'Mesh')
            self.sink(move,'Vertices')
        for name in ('Edges','Polygons'):
            self.sink(plane,name)
        run_node(plane)
        original = plane.outputs['Mesh'].sv_get()[0]
        self.assertIs(original.vertices,plane.outputs['Vertices'].sv_get()[0])
        self.assertIs(original.edges,plane.outputs['Edges'].sv_get()[0])
        self.assertIs(original.faces,plane.outputs['Polygons'].sv_get()[0])
        for move,z in ((a,1),(b,2)):
            run_node(move)
            result = move.outputs['Mesh'].sv_get()[0]
            self.assertIs(result.edges,original.edges)
            self.assertIs(result.faces,original.faces)
            self.assertIs(result.vertices,move.outputs['Vertices'].sv_get()[0])
            np.testing.assert_allclose(result.vertices[:,2],z)
        copy = a.inputs['Mesh'].sv_get()[0]
        copy.edges[0] = (0,0)
        copy.vertices[0] = (9,9,9)
        self.assertNotEqual(original.vertices[0,2],9)
        self.assertNotEqual(tuple(original.edges[0]),(0,0))
        plane.mesh_output_mode = 'COMPONENTS'
        self.assertFalse(plane.outputs['Mesh'].hide)
        a.mesh_input_mode = 'COMPONENTS'
        run_node(a)
        result = a.outputs['Mesh'].sv_get()[0]
        self.assertEqual(len(result.edges),0)
        self.assertEqual(len(result.faces),0)
        self.assertFalse(a.inputs['Mesh'].hide)
        # Disconnection falls back to the remaining linked representation.
        self.tree.links.remove(a.inputs['Vertices'].links[0])
        run_node(a)
        self.assertIs(a.outputs['Mesh'].sv_get()[0].edges,original.edges)

    def _make_persistence_tree(self):
        self.tree.sv_process = False
        plane = self.tree.nodes.new('SvPlaneNodeMk3')
        plane.name = 'MeshPlane'
        plane.mesh_output_mode = 'BOTH'
        move = self.tree.nodes.new('SvMoveNodeMk3')
        move.name = 'NativeMove'
        move.mesh_input_mode = 'MESH'
        move.mesh_output_mode = 'MESH'
        connect(self.tree,plane,'Mesh',move,'Mesh')
        viewer = self.tree.nodes.new('SvMeshViewer')
        viewer.name = 'LegacyViewer'
        viewer.is_active = False
        viewer.property_unset('mesh_input_mode')
        viewer.inputs.remove(viewer.inputs['Mesh'])
        legacy = self.tree.nodes.new('SvPlaneNodeMk3')
        legacy.name = 'LegacyPlane'
        legacy.property_unset('mesh_output_mode')
        legacy.outputs.remove(legacy.outputs['Mesh'])
        connect(self.tree,legacy,'Vertices',viewer,'vertices')

    def _check_persistence(self,tree):
        plane,move = tree.nodes['MeshPlane'],tree.nodes['NativeMove']
        self.assertEqual(plane.mesh_output_mode,'BOTH')
        self.assertEqual(move.mesh_input_mode,'MESH')
        self.assertEqual(move.mesh_output_mode,'MESH')
        self.assertEqual(move.inputs['Mesh'].bl_idname,'SvMeshSocket')
        self.assertEqual(move.inputs['Mesh'].links[0].from_node.name,'MeshPlane')
        legacy,viewer = tree.nodes['LegacyPlane'],tree.nodes['LegacyViewer']
        self.assertEqual(legacy.mesh_output_mode,'COMPONENTS')
        self.assertEqual(viewer.mesh_input_mode,'COMPONENTS')
        self.assertTrue(viewer.inputs['vertices'].is_linked)
        legacy.mesh_output_mode = 'MESH'
        viewer.mesh_input_mode = 'MESH'
        self.assertIn('Mesh',legacy.outputs)
        self.assertIn('Mesh',viewer.inputs)
        self.assertFalse(legacy.outputs['Vertices'].hide)
        self.assertFalse(viewer.inputs['vertices'].hide)

    def test_json_roundtrip(self):
        self._make_persistence_tree()
        structure = json.loads(json.dumps(JSONExporter.get_tree_structure(self.tree)))
        with self.temporary_node_tree('TransportJSONRoundtrip') as restored:
            restored.sv_process = False
            importer = JSONImporter(structure)
            importer.import_into_tree(restored,print_log=False)
            self.assertFalse(importer.has_fails,importer.fail_massage)
            self._check_persistence(restored)

    def test_blend_roundtrip(self):
        self._make_persistence_tree()
        with TemporaryDirectory() as directory:
            path = str(Path(directory)/'transport.blend')
            bpy.data.libraries.write(path,{self.tree})
            with bpy.data.libraries.load(path,link=False) as (source,target):
                target.node_groups = [self.tree.name]
            restored = target.node_groups[0]
            try:
                self._check_persistence(restored)
            finally:
                bpy.data.node_groups.remove(restored)

    def test_pipeline_connectivity(self):
        for numpy in (False,True):
            results = []
            for native in (False,True):
                nodes = build_chain(self.tree,native,numpy)
                for node in nodes:
                    run_node(node)
                sub = nodes[2]
                if native:
                    mesh = sub.outputs['Mesh'].sv_get()[0]
                    v,e,f = mesh.vertices,mesh.edges,mesh.faces
                else:
                    v,e,f = (sub.outputs[name].sv_get()[0] for name in ('Vertices','Edges','Faces'))
                coords = [tuple(row) for row in np.asarray(v).round(5)]
                # Compare geometric connectivity, independent of BMesh order.
                edges = sorted(tuple(sorted(coords[i] for i in row)) for row in e)
                faces = sorted(tuple(sorted(coords[i] for i in row)) for row in f)
                results.append((edges,faces))
            self.assertEqual(results[0],results[1])
