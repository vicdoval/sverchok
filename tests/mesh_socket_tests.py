# SPDX-License-Identifier: GPL-3.0-or-later
from types import SimpleNamespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import bpy
from mathutils import Matrix
from sverchok.utils.sv_json_export import JSONExporter
from sverchok.utils.sv_json_import import JSONImporter
from sverchok.core.update_system import prepare_input_data
from sverchok.core.mesh_socket_conversions import component_for_socket
from sverchok.core.sv_custom_exceptions import ImplicitConversionProhibited
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh, mesh_component


class MeshSocketTests(EmptyTreeTestCase):
    def create(self, type_name):
        return self.tree.nodes.new(type_name)

    def box(self):
        box = self.create('SvBoxNodeMk2')
        box.mesh_output_mode = 'MESH'
        return box

    def transfer(self, output, input_socket):
        if not input_socket.is_linked:
            self.tree.links.new(output, input_socket)
        prepare_input_data([output], [input_socket])
        return input_socket.sv_get(deepcopy=False)

    def test_box_legacy_viewer_and_modes(self):
        box = self.box()
        viewer = self.create('SvMeshViewer')
        mesh_socket = box.outputs['Mesh']
        self.assertFalse(mesh_socket.hide)
        self.assertTrue(box.outputs['Vers'].hide)
        for name in ('vertices', 'edges', 'faces'):
            self.tree.links.new(mesh_socket, viewer.inputs[name])
        box.process()
        mesh = mesh_socket.sv_get()[0]
        self.assertIsInstance(mesh, SvMesh)
        self.assertEqual((len(mesh.vertices), len(mesh.edges), len(mesh.faces)), (8, 12, 6))
        for name, component in (('vertices', 'VERTICES'), ('edges', 'EDGES'), ('faces', 'FACES')):
            self.assertEqual(self.transfer(mesh_socket, viewer.inputs[name]), mesh_component([mesh], component))
        box.mesh_output_mode = 'COMPONENTS'
        self.assertTrue(mesh_socket.is_linked)
        self.assertFalse(mesh_socket.hide)
        self.assertFalse(box.outputs['Vers'].hide)
        box.mesh_output_mode = 'BOTH'
        self.assertFalse(box.outputs['Edgs'].hide)

    def test_compose_decompose_and_nested(self):
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        compose = self.create('SvMeshComposeNode')
        decompose = self.create('SvMeshDecomposeNode')
        viewer = self.create('SvMeshViewer')
        for src, dst in (('Vers', 'Vertices'), ('Edgs', 'Edges'), ('Pols', 'Faces')):
            self.tree.links.new(box.outputs[src], compose.inputs[dst])
        self.tree.links.new(compose.outputs['Mesh'], decompose.inputs['Mesh'])
        self.tree.links.new(decompose.outputs['Faces'], viewer.inputs['faces'])
        for mode in ('FLAT', 'NONE', 'JOIN'):
            box.correct_output = mode
            box.process()
            for src, dst in (('Vers', 'Vertices'), ('Edgs', 'Edges'), ('Pols', 'Faces')):
                self.transfer(box.outputs[src], compose.inputs[dst])
            compose.process()
            meshes = self.transfer(compose.outputs['Mesh'], decompose.inputs['Mesh'])
            decompose.process()
            self.assertEqual(decompose.outputs['Faces'].sv_get(), mesh_component(meshes, 'FACES'))

    def test_reject_numeric_and_manual_override(self):
        box = self.box()
        viewer = self.create('SvMeshViewer')
        target = viewer.inputs['material_idx']
        self.tree.links.new(box.outputs['Mesh'], target)
        box.outputs['Mesh'].sv_set([SvMesh([[0, 0, 0]])])
        with self.assertRaises(ImplicitConversionProhibited):
            self.transfer(box.outputs['Mesh'], target)
        # Explicit semantic override also covers otherwise unrecognised sockets.
        target.mesh_component = 'FACES'
        self.assertEqual(self.transfer(box.outputs['Mesh'], target), [[]])

    def test_aliases_and_semantics(self):
        for kind, name, expected in (
                ('SvVerticesSocket', 'Verts A', 'VERTICES'),
                ('SvVerticesSocket', 'Vers', 'VERTICES'),
                ('SvStringsSocket', 'Polys A', 'FACES'),
                ('SvStringsSocket', 'Faces Cutter', 'FACES'),
                ('SvStringsSocket', 'EdgesA', 'EDGES'),
                ('SvStringsSocket', 'edges0', 'EDGES'),
                ('SvStringsSocket', 'edg_pol', 'FACES_OR_EDGES'),
                ('SvStringsSocket', 'EdgeMask', 'NONE'),
                ('SvStringsSocket', 'FaceData', 'NONE'),
                ('SvStringsSocket', 'Distance', 'NONE'),
                ('SvVerticesSocket', 'Direction', 'VERTICES'),
                ('SvVerticesSocket', 'Normals', 'VERTICES'),
                ('SvVerticesSocket', 'Origin', 'VERTICES'),
                ('SvVerticesSocket', 'A', 'VERTICES'),
                ('SvStringsSocket', 'Direction', 'NONE')):
            with self.subTest(name=name):
                sock = SimpleNamespace(bl_idname=kind, name=name, mesh_component='AUTO',
                                       node=SimpleNamespace(bl_idname='TestNode'))
                self.assertEqual(component_for_socket(sock), expected)

    def test_vector_socket_conversion_by_type(self):
        self.tree.sv_process = False
        box = self.box()
        line = self.create('SvLineNodeMK4')
        line.direction = 'OD'
        source = SvMesh([[1, 2, 3], [4, 5, 6]], [[0, 1]])
        box.outputs['Mesh'].sv_set([[source], [source]])
        expected = [[[ [1.0, 2.0, 3.0], [4.0, 5.0, 6.0] ]],
                    [[ [1.0, 2.0, 3.0], [4.0, 5.0, 6.0] ]]]
        for name in ('Origin', 'Direction'):
            target = line.inputs[name]
            self.assertEqual(target.bl_idname, 'SvVerticesSocket')
            self.assertEqual(self.transfer(box.outputs['Mesh'], target), expected)
        origin = line.inputs['Origin'].sv_get(deepcopy=False)
        origin[0][0][0][0] = 999
        self.assertEqual(line.inputs['Direction'].sv_get(deepcopy=False), expected)
        self.assertEqual(source.vertices.tolist(), expected[0][0])
        target = line.inputs['Direction']
        target.mesh_component = 'NONE'
        with self.assertRaises(ImplicitConversionProhibited):
            self.transfer(box.outputs['Mesh'], target)

    def test_list_join(self):
        a, b = self.box(), self.box()
        join = self.create('ListJoinNode')
        out = self.create('SvMeshDecomposeNode')
        self.tree.links.new(a.outputs['Mesh'], join.inputs[0])
        join.sv_update()
        self.tree.links.new(b.outputs['Mesh'], join.inputs[1])
        join.sv_update()
        self.tree.links.new(join.outputs[0], out.inputs[0])
        a.process()
        b.process()
        self.transfer(a.outputs['Mesh'], join.inputs[0])
        self.transfer(b.outputs['Mesh'], join.inputs[1])
        join.process()
        result = self.transfer(join.outputs[0], out.inputs[0])
        self.assertEqual(len(result), 2)
        self.assertIs(result[0], a.outputs['Mesh'].sv_get()[0])
        self.assertIs(result[1], b.outputs['Mesh'].sv_get()[0])

    def test_native_viewer_geometry(self):
        self.tree.sv_process = False
        box = self.box()
        viewer = self.create('SvMeshViewer')
        viewer.mesh_input_mode = 'MESH'
        self.assertTrue(viewer.inputs['vertices'].hide)
        self.assertFalse(viewer.inputs['Mesh'].hide)
        self.assertFalse(viewer.inputs['matrix'].hide)
        self.assertFalse(viewer.inputs['material_idx'].hide)
        self.tree.links.new(box.outputs['Mesh'], viewer.inputs['Mesh'])
        box.process()
        self.transfer(box.outputs['Mesh'], viewer.inputs['Mesh'])
        viewer.process()
        result = viewer.mesh_data[0].mesh
        self.assertEqual((len(result.vertices), len(result.edges), len(result.polygons)), (8, 12, 6))
        # Mesh input is still usable in Components mode if no legacy link exists.
        viewer.mesh_input_mode = 'COMPONENTS'
        self.assertTrue(viewer.uses_mesh_input())
        self.assertFalse(viewer.inputs['Mesh'].hide)
        self.assertTrue(viewer.inputs['Mesh'].is_linked)
        self.tree.links.new(box.outputs['Mesh'], viewer.inputs['vertices'])
        self.assertFalse(viewer.uses_mesh_input())
        viewer.mesh_input_mode = 'MESH'
        self.assertTrue(viewer.uses_mesh_input())
        self.assertFalse(viewer.inputs['vertices'].hide)
        self.assertTrue(viewer.inputs['vertices'].is_linked)

    def test_native_viewer_nested_wire_and_empty(self):
        self.tree.sv_process = False
        box = self.box()
        viewer = self.create('SvMeshViewer')
        viewer.mesh_input_mode = 'MESH'
        self.tree.links.new(box.outputs['Mesh'], viewer.inputs['Mesh'])
        wire = SvMesh([[0, 0, 0], [1, 0, 0]], [[0, 1]])
        point = SvMesh([[2, 0, 0]])
        data = [[wire], [], [point]]
        box.outputs['Mesh'].sv_set(data)
        self.transfer(box.outputs['Mesh'], viewer.inputs['Mesh'])
        viewer.process()
        self.assertEqual(len(viewer.mesh_data), 2)
        self.assertEqual(len(viewer.mesh_data[0].mesh.edges), 1)
        self.assertEqual(len(viewer.mesh_data[1].mesh.vertices), 1)
        self.assertEqual(wire.edges.tolist(), [[0, 1]])
        viewer.is_merge = True
        box.outputs['Mesh'].sv_set([])
        self.transfer(box.outputs['Mesh'], viewer.inputs['Mesh'])
        viewer.process()
        self.assertEqual(len(viewer.mesh_data), 0)

    def _persistence_tree(self):
        self.tree.sv_process = False
        box = self.box()
        box.name = 'MeshBox'
        box.mesh_output_mode = 'BOTH'
        viewer = self.create('SvMeshViewer')
        viewer.name = 'NativeViewer'
        viewer.is_active = False
        viewer.mesh_input_mode = 'MESH'
        self.tree.links.new(box.outputs['Mesh'], viewer.inputs['Mesh'])
        legacy = self.create('SvMeshViewer')
        legacy.name = 'LegacyViewer'
        legacy.mesh_input_mode = 'COMPONENTS'
        legacy.property_unset('mesh_input_mode')
        legacy.is_active = False
        self.tree.links.new(box.outputs['Mesh'], legacy.inputs['faces'])
        legacy.inputs['faces'].mesh_component = 'FACES'
        # Simulate the socket collections of a pre-Mesh-Socket saved tree.
        legacy.inputs.remove(legacy.inputs['Mesh'])
        old_box = self.create('SvBoxNodeMk2')
        old_box.name = 'LegacyBox'
        old_box.mesh_output_mode = 'COMPONENTS'
        old_box.property_unset('mesh_output_mode')
        old_box.outputs.remove(old_box.outputs['Mesh'])
        self.tree.links.new(old_box.outputs['Vers'], legacy.inputs['vertices'])

    def _check_persistence(self, tree):
        box = tree.nodes['MeshBox']
        viewer = tree.nodes['NativeViewer']
        legacy = tree.nodes['LegacyViewer']
        old_box = tree.nodes['LegacyBox']
        self.assertEqual(box.mesh_output_mode, 'BOTH')
        self.assertEqual(viewer.mesh_input_mode, 'MESH')
        self.assertEqual(viewer.inputs['Mesh'].bl_idname, 'SvMeshSocket')
        self.assertEqual(viewer.inputs['Mesh'].links[0].from_node.name, 'MeshBox')
        self.assertEqual(legacy.inputs['faces'].mesh_component, 'FACES')
        self.assertEqual(legacy.inputs['vertices'].links[0].from_node.name, 'LegacyBox')
        self.assertEqual(old_box.mesh_output_mode, 'COMPONENTS')
        self.assertNotIn('Mesh', old_box.outputs)
        self.assertNotIn('Mesh', legacy.inputs)
        old_box.mesh_output_mode = 'MESH'
        legacy.mesh_input_mode = 'MESH'
        self.assertIn('Mesh', old_box.outputs)
        self.assertIn('Mesh', legacy.inputs)
        self.assertTrue(old_box.outputs['Vers'].is_linked)
        self.assertFalse(old_box.outputs['Vers'].hide)
        self.assertTrue(legacy.inputs['vertices'].is_linked)

    def test_json_roundtrip_and_legacy_socket_upgrade(self):
        self._persistence_tree()
        structure = json.loads(json.dumps(JSONExporter.get_tree_structure(self.tree)))
        with self.temporary_node_tree('MeshSocketJSONRoundtrip') as restored:
            restored.sv_process = False
            importer = JSONImporter(structure)
            importer.import_into_tree(restored, print_log=False)
            self.assertFalse(importer.has_fails, importer.fail_massage)
            self._check_persistence(restored)

    def test_blend_library_roundtrip(self):
        self._persistence_tree()
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / 'mesh_socket.blend')
            bpy.data.libraries.write(path, {self.tree})
            with bpy.data.libraries.load(path, link=False) as (source, target):
                target.node_groups = [self.tree.name]
            restored = target.node_groups[0]
            self.assertIsNotNone(restored)
            try:
                self._check_persistence(restored)
            finally:
                bpy.data.node_groups.remove(restored)

    def test_generators_mesh_matches_components(self):
        import numpy as np
        self.tree.sv_process = False
        for kind, names in (
                ('SvPlaneNodeMk3', ('Vertices', 'Edges', 'Polygons')),
                ('SphereNode', ('Vertices', 'Edges', 'Polygons')),
                ('SvCylinderNodeMK2', ('Vertices', 'Edges', 'Polygons')),
                ('SvLineNodeMK4', ('Verts', 'Edges'))):
            with self.subTest(node=kind):
                node = self.create(kind)
                self.assertEqual(node.mesh_output_mode, 'MESH')
                self.assertFalse(node.outputs['Mesh'].hide)
                node.mesh_output_mode = 'BOTH'
                viewer = self.create('SvMeshViewer')
                viewer.is_active = False
                viewer.mesh_input_mode = 'MESH'
                self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
                decompose = self.create('SvMeshComposeNode')
                for name, target in zip(names, ('Vertices', 'Edges', 'Faces')):
                    self.tree.links.new(node.outputs[name], decompose.inputs[target])
                node.process()
                meshes = node.outputs['Mesh'].sv_get(deepcopy=False)
                self.assertTrue(meshes)
                for name, comp in zip(names, ('VERTICES', 'EDGES', 'FACES')):
                    self.assert_sverchok_data_equal(
                        mesh_component(meshes, comp),
                        node.outputs[name].sv_get(deepcopy=False))
                node.mesh_output_mode = 'MESH'
                for name in names:
                    self.assertFalse(node.outputs[name].hide)
                for link in list(self.tree.links):
                    if link.from_node == node and link.from_socket.name != 'Mesh':
                        self.tree.links.remove(link)
                node.sv_update()
                for name in names:
                    self.assertTrue(node.outputs[name].hide)
                node.process()
                self.assertTrue(node.outputs['Mesh'].sv_get())
                if kind == 'SvLineNodeMK4':
                    self.assertTrue(all(not len(m.faces) for m in node.outputs['Mesh'].sv_get()))

    def test_plane_mesh_group_modes(self):
        self.tree.sv_process = False
        plane = self.create('SvPlaneNodeMk3')
        plane.mesh_output_mode = 'MESH'
        viewer = self.create('SvMeshViewer')
        viewer.is_active = False
        viewer.mesh_input_mode = 'MESH'
        self.tree.links.new(plane.outputs['Mesh'], viewer.inputs['Mesh'])
        for mode in ('FLAT', 'NONE', 'JOIN'):
            plane.correct_output = mode
            plane.process()
            meshes = plane.outputs['Mesh'].sv_get()
            mesh = meshes[0][0] if mode == 'NONE' else meshes[0]
            self.assertEqual((len(mesh.vertices), len(mesh.edges), len(mesh.faces)), (4, 4, 1))

    def test_sphere_separate_mesh_is_combined(self):
        self.tree.sv_process = False
        node = self.create('SphereNode')
        node.U_, node.V_, node.Separate = 8, 5, True
        node.mesh_output_mode = 'BOTH'
        viewer = self.create('SvMeshViewer')
        viewer.is_active = False
        viewer.mesh_input_mode = 'MESH'
        self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
        self.tree.links.new(node.outputs['Vertices'], viewer.inputs['vertices'])
        node.process()
        self.assertEqual(len(node.outputs['Vertices'].sv_get()[0]), 5)
        mesh = node.outputs['Mesh'].sv_get()[0]
        self.assertEqual(len(mesh.vertices), 26)
        self.assertEqual(len(mesh.faces), 32)

    def test_cylinder_separate_mesh_groups(self):
        self.tree.sv_process = False
        node = self.create('SvCylinderNodeMK2')
        node.parallels, node.meridians, node.separate = 3, 8, True
        node.mesh_output_mode = 'MESH'
        viewer = self.create('SvMeshViewer')
        viewer.is_active = False
        viewer.mesh_input_mode = 'MESH'
        self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
        node.process()
        meshes = node.outputs['Mesh'].sv_get()
        self.assertEqual(len(meshes[0]), 3)
        for mesh in meshes[0]:
            self.assertEqual((len(mesh.vertices), len(mesh.edges), len(mesh.faces)), (8, 8, 1))

    def test_viewer_draw_mesh_baker_and_cpu_geometry(self):
        from sverchok.nodes.viz.viewer_draw_mk5 import build_geom
        self.tree.sv_process = False
        box = self.box()
        viewer = self.create('SvViewerDrawMk5')
        viewer.mesh_input_mode = 'MESH'
        self.tree.links.new(box.outputs['Mesh'], viewer.inputs['Mesh'])
        box.process()
        self.transfer(box.outputs['Mesh'], viewer.inputs['Mesh'])
        mesh = box.outputs['Mesh'].sv_get()[0]
        self.assertTrue(viewer.inputs['Vertices'].hide)
        self.assertFalse(viewer.inputs['Matrix'].hide)
        self.assertEqual(viewer.mesh_input_pydata(), tuple([d] for d in mesh.to_pydata()))
        coords, edges, faces, verts, matrices = viewer.get_data()
        self.assertEqual(len(coords[0]), 8)
        self.assertEqual(len(edges[0]), 12)
        self.assertEqual(len(faces[0]), 6)
        cfg = viewer.create_config()
        self.assertTrue(cfg.draw_polys)
        color = [[(1., 1., 1., 1.)]]
        geometry = build_geom(cfg, verts, edges, faces, [], color, color, color, 1)
        self.assertIsNotNone(geometry)
        self.assertIsNotNone(geometry.faces)
        self.assertEqual(len(geometry.faces.idx), 12)

    def test_branch_isolation_with_legacy_conversion(self):
        self.tree.sv_process = False
        box = self.box()
        a, b = self.create('SvMeshViewer'), self.create('SvMeshViewer')
        legacy = self.create('SvMeshViewer')
        for node in (a, b):
            node.is_active = False
            node.mesh_input_mode = 'MESH'
            self.tree.links.new(box.outputs['Mesh'], node.inputs['Mesh'])
        legacy.is_active = False
        for name in ('vertices', 'edges', 'faces'):
            self.tree.links.new(box.outputs['Mesh'], legacy.inputs[name])
        box.process()
        source = box.outputs['Mesh'].sv_get()[0]
        expected = source.to_pydata()
        for node in (a, b):
            self.transfer(box.outputs['Mesh'], node.inputs['Mesh'])
        for name in ('vertices', 'edges', 'faces'):
            data = self.transfer(box.outputs['Mesh'], legacy.inputs[name])
            data[0][0][0] = 999
        a_mesh = a.inputs['Mesh'].sv_get(deepcopy=False)[0]
        b_mesh = b.inputs['Mesh'].sv_get(deepcopy=False)[0]
        self.assertIs(a_mesh, b_mesh)
        view = a_mesh.vertices
        view.shape = (view.size, 1)
        v, e, f = a.read_geometry_components(flatten=True)
        v[0][0][0] = 100
        e[0][0][0] = 100
        f[0][0][0] = 100
        self.assertEqual(b.read_geometry_components(flatten=True), tuple([x] for x in expected))
        self.assertEqual(source.to_pydata(), expected)

    def test_shared_matrix_kernel_equivalence(self):
        from sverchok.nodes.matrix.apply_and_join import apply_matrix, apply_matrices
        from sverchok.utils.mesh.sv_mesh_core.adapters import mesh_components, pack_components
        import numpy as np
        source = SvMesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                        [[0, 1], [1, 2]], [[0, 1, 2], [0, 1, 2, 3]])
        expected = source.to_pydata()
        matrices = [Matrix.Translation((2, 3, 4)), Matrix.Scale(2, 4)]
        for implementation in ('Python', 'NumPy'):
            for kernel, params in ((apply_matrix, {'matrix': matrices[0]}),
                                   (apply_matrices, {'matrices': matrices})):
                with self.subTest(implementation=implementation, kernel=kernel.__name__):
                    old = kernel(vertices=expected[0], edges=expected[1], polygons=expected[2],
                                 implementation=implementation, **params)
                    v, e, f = mesh_components(source)
                    new = kernel(vertices=v, edges=e, polygons=f,
                                 implementation=implementation, **params)
                    np.testing.assert_allclose(old[0], new[0])
                    self.assertEqual(old[1:], new[1:])
                    packed = pack_components([new[0]], [new[1]], [new[2]])[0]
                    np.testing.assert_allclose(packed.vertices, old[0])
                    self.assertEqual(packed.edges.tolist(), [list(x) for x in old[1]])
                    self.assertEqual(packed.faces.to_list(), [list(x) for x in old[2]])
                    self.assertEqual(source.to_pydata(), expected)

    def test_bmesh_boundary_is_independent(self):
        import bmesh
        from sverchok.utils.mesh.sv_mesh_core.adapters import mesh_components
        source = SvMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
        expected = source.to_pydata()
        v, e, f = mesh_components(source)
        bm = bmesh.new()
        try:
            verts = [bm.verts.new(co) for co in v]
            for face in f:
                bm.faces.new([verts[i] for i in face])
            verts[0].co.x = 8
            bm.verts.new((1, 1, 1))
            self.assertEqual(source.to_pydata(), expected)
        finally:
            bm.free()

    def test_matrix_apply_dual_socket_equivalence(self):
        import numpy as np
        self.tree.sv_process = False
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        matrix_node = self.create('SvMatrixInNodeMK4')
        legacy = self.create('SvMatrixApplyJoinNode')
        hybrid = self.create('SvMatrixApplyJoinNode')
        hybrid.mesh_input_mode = 'MESH'
        for node in (legacy, hybrid):
            node.mesh_output_mode = 'BOTH'
            viewer = self.create('SvMeshViewer')
            viewer.is_active = False
            viewer.mesh_input_mode = 'MESH'
            self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
            for src, dst in (('Vertices', 'vertices'), ('Edges', 'edges'), ('Faces', 'faces')):
                self.tree.links.new(node.outputs[src], viewer.inputs[dst])
            self.tree.links.new(matrix_node.outputs[0], node.inputs['Matrices'])
        for src, dst in (('Vers', 'Vertices'), ('Edgs', 'Edges'), ('Pols', 'Faces')):
            self.tree.links.new(box.outputs[src], legacy.inputs[dst])
        self.tree.links.new(box.outputs['Mesh'], hybrid.inputs['Mesh'])
        box.process()
        source = box.outputs['Mesh'].sv_get()[0]
        before = source.to_pydata()
        for src, dst in (('Vers', 'Vertices'), ('Edgs', 'Edges'), ('Pols', 'Faces')):
            self.transfer(box.outputs[src], legacy.inputs[dst])
        self.transfer(box.outputs['Mesh'], hybrid.inputs['Mesh'])
        m1, m2 = Matrix.Translation((2, 3, 4)), Matrix.Scale(2, 4)
        for implementation in ('Python', 'NumPy'):
            for join in (False, True):
                for matrices in ([], [m1], [m1, m2], [[m1, m2]]):
                    with self.subTest(implementation=implementation, join=join, matrices=matrices):
                        matrix_node.outputs[0].sv_set(matrices)
                        for node in (legacy, hybrid):
                            node.implementation = implementation
                            node.do_join = join
                            self.transfer(matrix_node.outputs[0], node.inputs['Matrices'])
                            node.process()
                        a = legacy.outputs['Mesh'].sv_get()
                        b = hybrid.outputs['Mesh'].sv_get()
                        self.assertEqual(len(a), len(b))
                        for old, new in zip(a, b):
                            np.testing.assert_allclose(old.vertices, new.vertices, rtol=1e-6, atol=1e-6)
                            self.assertEqual(old.edges.tolist(), new.edges.tolist())
                            self.assertEqual(old.faces.to_list(), new.faces.to_list())
                            self.assertEqual(new.shares_topology(source), not join and matrices != [[m1, m2]])
                        for name in ('Vertices', 'Edges', 'Faces'):
                            self.assert_sverchok_data_equal(legacy.outputs[name].sv_get(),
                                                            hybrid.outputs[name].sv_get(), precision=6)
                        self.assertEqual(source.to_pydata(), before)
        # Native-only output, then Components-only with the native input.
        hybrid.do_join = False
        hybrid.mesh_output_mode = 'MESH'
        for link in list(self.tree.links):
            if link.from_node == hybrid and link.from_socket.name != 'Mesh':
                self.tree.links.remove(link)
        hybrid.process()
        self.assertTrue(hybrid.outputs['Mesh'].sv_get())
        hybrid.mesh_output_mode = 'COMPONENTS'
        for link in list(self.tree.links):
            if link.from_node == hybrid and link.from_socket.name == 'Mesh':
                self.tree.links.remove(link)
        viewer = self.create('SvMeshViewer')
        viewer.is_active = False
        self.tree.links.new(hybrid.outputs['Vertices'], viewer.inputs['vertices'])
        hybrid.process()
        self.assertTrue(hybrid.outputs['Vertices'].sv_get())

    def test_matrix_apply_mixed_topology_join_offsets(self):
        import numpy as np
        from sverchok.nodes.matrix.apply_and_join import _transform_mesh_input, join_meshes
        point = SvMesh([[10, 0, 0]])
        wire = SvMesh([[0, 0, 0], [1, 0, 0]], [[0, 1]])
        face = SvMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
        original = [point, wire, face]
        matrix = Matrix.Translation((0, 0, 2))
        for implementation in ('Python', 'NumPy'):
            result = _transform_mesh_input(original, [matrix], implementation, False)
            self.assertEqual(len(result), 3)
            for item, mesh in zip(result, original):
                transformed = item.mesh()
                self.assertTrue(transformed.shares_topology(mesh))
                np.testing.assert_allclose(transformed.vertices, mesh.vertices + [0, 0, 2])
            joined = _transform_mesh_input(original, [matrix], implementation, True)[0].mesh()
            self.assertEqual(joined.edges.tolist(), [[1, 2]])
            self.assertEqual(joined.faces.to_list(), [[3, 4, 5]])
            self.assertEqual(len(joined.vertices), 6)
        # Same shared join kernel, including explicit empty NumPy topology.
        v, e, f = join_meshes(vertices=[m.vertices for m in original],
                              edges=[m.edges for m in original],
                              polygons=[m.faces.to_list() for m in original])
        self.assertEqual(e, [[1, 2]])
        self.assertEqual(f, [[3, 4, 5]])

    def test_matrix_apply_two_branches_and_metadata(self):
        import numpy as np
        from sverchok.nodes.matrix.apply_and_join import _transform_mesh_input
        mesh = SvMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1]], [[0, 1, 2]])
        before = mesh.to_pydata()
        a = _transform_mesh_input([mesh], [Matrix.Translation((2, 0, 0))], 'NumPy', False)[0].mesh()
        b = _transform_mesh_input([mesh], [Matrix.Translation((0, 3, 0))], 'NumPy', False)[0].mesh()
        self.assertTrue(a.shares_topology(b))
        self.assertTrue(np.shares_memory(a.edges, b.edges))
        self.assertFalse(np.shares_memory(a.vertices, b.vertices))
        a.edges.shape = (2, 1)
        a.faces.indices.dtype = np.uint8
        self.assertEqual(b.to_pydata()[1:], before[1:])
        self.assertEqual(mesh.to_pydata(), before)
        np.testing.assert_allclose(a.vertices, mesh.vertices + [2, 0, 0])
        np.testing.assert_allclose(b.vertices, mesh.vertices + [0, 3, 0])

    def test_mesh_join_implicit_conversion_without_socket_changes(self):
        import numpy as np
        self.tree.sv_process = False
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        line = self.create('SvLineNodeMK4')
        line.mesh_output_mode = 'BOTH'
        legacy = self.create('SvMeshJoinNodeMK3')
        converted = self.create('SvMeshJoinNodeMK3')
        matrix_node = self.create('SvMatrixInNodeMK4')
        matrix = Matrix.Translation((3, 4, 5))
        expected_outputs = ['vertices', 'edges', 'polygons', 'matrices',
                            'original_ids', 'ids']

        # Do not change the existing dynamic input layout, identifiers or
        # output collection. Mesh values cross the standard socket bridge.
        for node in (legacy, converted):
            # Reproduce a saved pre-Mesh node, rather than a newly created
            # hybrid node. Keep the original implicit-conversion coverage.
            node.mesh_input_mode = node.mesh_output_mode = 'COMPONENTS'
            node.inputs.remove(node.inputs['mesh0'])
            node.outputs.remove(node.outputs['Mesh'])
            node.sv_update()
            self.assertEqual([s.name for s in node.outputs], expected_outputs)
            self.assertEqual([s.name for s in node.inputs],
                             ['join_groups', 'vertices0', 'edges0', 'polygons0', 'matrices0'])
            node.do_last_group_empty = True
            node.sv_update()

        links = {
            legacy.name: [(box, 'Vers', 'vertices0'),
                     (box, 'Edgs', 'edges0'), (box, 'Pols', 'polygons0'),
                     (line, 'Verts', 'vertices1'), (line, 'Edges', 'edges1')],
            converted.name: [(box, 'Mesh', 'vertices0'),
                        (box, 'Mesh', 'edges0'), (box, 'Mesh', 'polygons0'),
                        (line, 'Mesh', 'vertices1'), (line, 'Mesh', 'edges1'),
                        (line, 'Mesh', 'polygons1')]
        }
        compose_nodes = {}
        for node in (legacy, converted):
            for source, output, target in links[node.name]:
                self.tree.links.new(source.outputs[output], node.inputs[target])
                node.sv_update()
            self.assertIn('vertices2', node.inputs)
            self.assertFalse(any(s.bl_idname == 'SvMeshSocket' for s in node.inputs))
            self.assertEqual([s.name for s in node.outputs], expected_outputs)
            self.tree.links.new(matrix_node.outputs[0], node.inputs['matrices1'])

            compose = self.create('SvMeshComposeNode')
            viewer = self.create('SvMeshViewer')
            viewer.is_active = False
            viewer.mesh_input_mode = 'MESH'
            for output, target in (('vertices', 'Vertices'), ('edges', 'Edges'),
                                   ('polygons', 'Faces')):
                self.tree.links.new(node.outputs[output], compose.inputs[target])
            self.tree.links.new(compose.outputs['Mesh'], viewer.inputs['Mesh'])
            compose_nodes[node.name] = compose

        self.assertEqual([s.name for s in legacy.inputs],
                         [s.name for s in converted.inputs])
        box.process()
        line.process()
        matrix_node.outputs[0].sv_set([matrix])
        for node in (legacy, converted):
            for source, output, target in links[node.name]:
                self.transfer(source.outputs[output], node.inputs[target])
            self.transfer(matrix_node.outputs[0], node.inputs['matrices1'])

        original_box = box.outputs['Mesh'].sv_get()[0].to_pydata()
        original_line = line.outputs['Mesh'].sv_get()[0].to_pydata()
        for join in (False, True):
            for apply in (False, True):
                with self.subTest(join=join, apply=apply):
                    for node in (legacy, converted):
                        node.mesh_join = join
                        node.matrixes_apply = apply
                        node.process()
                        compose = compose_nodes[node.name]
                        for output, target in (('vertices', 'Vertices'),
                                               ('edges', 'Edges'),
                                               ('polygons', 'Faces')):
                            self.transfer(node.outputs[output], compose.inputs[target])
                        compose.process()

                    a, b = (compose_nodes[node.name].outputs['Mesh'].sv_get()
                            for node in (legacy, converted))
                    self.assertTrue(a)
                    self.assertEqual(len(a), len(b))
                    for old, new in zip(a, b):
                        np.testing.assert_allclose(old.vertices, new.vertices)
                        self.assertEqual(old.edges.tolist(), new.edges.tolist())
                        self.assertEqual(old.faces.to_list(), new.faces.to_list())
                    for name in ('original_ids', 'ids'):
                        self.assertEqual(legacy.outputs[name].sv_get(),
                                         converted.outputs[name].sv_get())
                    for old, new in zip(legacy.outputs['matrices'].sv_get(),
                                        converted.outputs['matrices'].sv_get()):
                        np.testing.assert_allclose(old, new)

        self.assertEqual(box.outputs['Mesh'].sv_get()[0].to_pydata(), original_box)
        self.assertEqual(line.outputs['Mesh'].sv_get()[0].to_pydata(), original_line)

    def test_separate_loose_parts_mixed_topology(self):
        self.tree.sv_process = False
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        old, new = self.create('SvSeparateMeshNode'), self.create('SvSeparateMeshNode')
        new.mesh_input_mode = 'MESH'
        for node in (old, new):
            node.mesh_output_mode = 'BOTH'
            viewer = self.create('SvMeshViewer')
            viewer.is_active = False
            viewer.mesh_input_mode = 'MESH'
            self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
        # Explicit wire attached to a triangle, separate wire and isolated point.
        v = [[i, i % 2, 0] for i in range(7)]
        e = [[2, 3], [4, 5]]
        f = [[0, 1, 2]]
        source = SvMesh(v, e, f)
        self.tree.links.new(box.outputs['Vers'], old.inputs['Vertices'])
        self.tree.links.new(box.outputs['Pols'], old.inputs['Poly Egde'])
        self.tree.links.new(box.outputs['Mesh'], new.inputs['Mesh'])
        box.outputs['Vers'].sv_set([v])
        box.outputs['Pols'].sv_set([e + f])
        box.outputs['Mesh'].sv_set([source])
        self.transfer(box.outputs['Vers'], old.inputs['Vertices'])
        self.transfer(box.outputs['Pols'], old.inputs['Poly Egde'])
        self.transfer(box.outputs['Mesh'], new.inputs['Mesh'])
        old.process()
        new.process()
        a, b = (node.outputs['Mesh'].sv_get() for node in (old, new))
        self.assertEqual([len(m.vertices) for m in b], [4, 2, 1])
        self.assertEqual([m.to_pydata() for m in a], [m.to_pydata() for m in b])
        self.assertEqual(b[0].edges.tolist(), [[2, 3]])
        self.assertEqual(b[0].faces.to_list(), [[0, 1, 2]])
        self.assertEqual(b[1].edges.tolist(), [[0, 1]])
        self.assertEqual(b[2].to_pydata(), ([v[6]], [], []))
        self.assertEqual(source.to_pydata(), (v, e, f))

    def test_separate_loose_parts_empty_and_points(self):
        from sverchok.utils.mesh.separate_loose_mesh import separate_loose_mesh
        self.assertEqual(separate_loose_mesh([], [], include_isolated=True), ([], [], []))
        points = [[0, 0, 0], [1, 0, 0]]
        v, e, old = separate_loose_mesh(points, [], include_isolated=True)
        self.assertEqual(v, [[points[0]], [points[1]]])
        self.assertEqual(e, [[], []])
        self.assertEqual(old, [[], []])

    def test_new_nodes_default_to_mesh(self):
        self.tree.sv_process = False
        for kind in ('SvBoxNodeMk2', 'SvPlaneNodeMk3', 'SphereNode',
                     'SvCylinderNodeMK2', 'SvLineNodeMK4', 'SvCircleNode',
                     'SvNGonNode', 'SvTorusNodeMK2', 'SvFlipNormalsNode',
                     'SvTriangulateNode', 'SvDeleteLooseNode',
                     'SvRecalcNormalsNode', 'SvPokeFacesNode', 'SvSmoothNode',
                     'SvSolidifyNodeMk2', 'SvSubdivideNodeMK2', 'SvDualMeshNodeMK2',
                     'SvMergeByDistanceNumpyNode', 'SvWireframeNode', 'SvFillsHoleNodeMK2',
                     'SvMatrixApplyJoinNode', 'SvSeparateMeshNode',
                     'SvMeshViewer', 'SvViewerDrawMk5'):
            with self.subTest(kind=kind):
                node = self.create(kind)
                for side, mode, names in (
                    (node.inputs, 'mesh_input_mode', 'mesh_component_inputs'),
                    (node.outputs, 'mesh_output_mode', 'mesh_component_outputs')):
                    if hasattr(node, mode):
                        self.assertEqual(getattr(node, mode), 'MESH')
                        self.assertFalse(side['Mesh'].hide)
                        for name in getattr(node, names):
                            self.assertTrue(side[name].hide)

    def test_new_generators_mesh_matches_components(self):
        import numpy as np
        self.tree.sv_process = False
        for kind in ('SvCircleNode', 'SvNGonNode', 'SvTorusNodeMK2'):
            node = self.create(kind)
            node.mesh_output_mode = 'BOTH'
            viewer = self.create('SvMeshViewer')
            viewer.is_active = False
            self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
            for name, target in (('Vertices', 'vertices'), ('Edges', 'edges'),
                                 ('Polygons', 'faces')):
                self.tree.links.new(node.outputs[name], viewer.inputs[target])
            cases = [None]
            if kind == 'SvCircleNode':
                cases.append(('degr_', 180))
                cases.append(('mode_', True))
            elif kind == 'SvNGonNode':
                cases.append(('shift_', 1))
            for case in cases:
                if case:
                    setattr(node, *case)
                node.process()
                meshes = node.outputs['Mesh'].sv_get()
                self.assertTrue(meshes)
                for mesh, v, e, f in zip(meshes, *(node.outputs[name].sv_get()
                                                  for name in ('Vertices', 'Edges', 'Polygons'))):
                    np.testing.assert_allclose(mesh.vertices, v)
                    self.assertEqual(mesh.edges.tolist(), [list(row) for row in e])
                    self.assertEqual(mesh.faces.to_list(), [list(row) for row in f])
            if kind == 'SvTorusNodeMK2':
                node.Separate = True
                node.process()
                mesh = node.outputs['Mesh'].sv_get()[0]
                np.testing.assert_allclose(mesh.vertices,
                    np.asarray(node.outputs['Vertices'].sv_get()[0]).reshape(-1, 3))

    def test_new_modifiers_mesh_equivalence(self):
        import numpy as np
        self.tree.sv_process = False
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        source = SvMesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [3, 3, 3]],
                        [[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 1, 2, 3]])
        v, e, f = source.to_pydata()
        for kind in ('SvFlipNormalsNode', 'SvTriangulateNode', 'SvDeleteLooseNode'):
            with self.subTest(kind=kind):
                legacy, native = self.create(kind), self.create(kind)
                legacy.mesh_input_mode = 'COMPONENTS'
                for node in (legacy, native):
                    viewer = self.create('SvMeshViewer')
                    viewer.is_active = False
                    self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
                    if kind == 'SvFlipNormalsNode':
                        node.selected_mode = 'mask'
                        node.reverse = True
                self.tree.links.new(box.outputs['Mesh'], native.inputs['Mesh'])
                links = [('Vers', 'Vertices', [v])]
                if kind == 'SvDeleteLooseNode':
                    links.append(('Pols', 'PolyEdge', [e + f]))
                else:
                    links += [('Edgs', 'Edges', [e]), ('Pols', 'Polygons', [f])]
                for output, target, data in links:
                    self.tree.links.new(box.outputs[output], legacy.inputs[target])
                    box.outputs[output].sv_set(data)
                    self.transfer(box.outputs[output], legacy.inputs[target])
                box.outputs['Mesh'].sv_set([source])
                self.transfer(box.outputs['Mesh'], native.inputs['Mesh'])
                for node in (legacy, native):
                    node.process()
                a, b = [node.outputs['Mesh'].sv_get()[0] for node in (legacy, native)]
                np.testing.assert_allclose(a.vertices, b.vertices)
                self.assertEqual(a.edges.tolist(), b.edges.tolist())
                self.assertEqual(a.faces.to_list(), b.faces.to_list())
                self.assertEqual(source.to_pydata(), (v, e, f))

    def test_poke_recalc_smooth_hybrid_equivalence(self):
        import numpy as np
        self.tree.sv_process = False
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        source = SvMesh([[0, 0, 0], [2, 0, 0], [2, 2, .5], [0, 2, 0]],
                        [[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 1, 2, 3]])
        original = source.to_pydata()
        for kind, face_name in (('SvRecalcNormalsNode', 'Polygons'),
                                ('SvPokeFacesNode', 'Faces'), ('SvSmoothNode', 'Faces')):
            with self.subTest(kind=kind):
                legacy, native = self.create(kind), self.create(kind)
                legacy.mesh_input_mode = 'COMPONENTS'
                legacy.mesh_output_mode = 'BOTH'
                native.mesh_output_mode = 'MESH'
                for node in (legacy, native):
                    viewer = self.create('SvMeshViewer')
                    viewer.is_active = False
                    self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
                for src, dst, data in zip(('Vers', 'Edgs', 'Pols'),
                                          ('Vertices', 'Edges', face_name), original):
                    self.tree.links.new(box.outputs[src], legacy.inputs[dst])
                    box.outputs[src].sv_set([data])
                    self.transfer(box.outputs[src], legacy.inputs[dst])
                self.tree.links.new(box.outputs['Mesh'], native.inputs['Mesh'])
                box.outputs['Mesh'].sv_set([source])
                self.transfer(box.outputs['Mesh'], native.inputs['Mesh'])
                cases = ({'invert': False}, {'invert': True}) if kind == 'SvRecalcNormalsNode' else (
                    ({'iterations': 1}, {'iterations': 2}) if kind == 'SvPokeFacesNode' else
                    tuple({'laplacian': lap, 'use_numba': jit,
                           'output_numpy_vertices': jit, 'output_numpy_edges': jit}
                          for lap in (False, True) for jit in (False, True)))
                for options in cases:
                    for node in (legacy, native):
                        for key, value in options.items():
                            setattr(node, key, value)
                        node.process()
                    old, new = (node.outputs['Mesh'].sv_get()[0] for node in (legacy, native))
                    np.testing.assert_allclose(old.vertices, new.vertices, atol=2e-5, rtol=2e-5)
                    self.assertEqual(old.edges.tolist(), new.edges.tolist())
                    self.assertEqual(old.faces.to_list(), new.faces.to_list())
                    self.assertEqual(source.to_pydata(), original)
                # Mesh-only computation must also work when the source has
                # no objects; do not broadcast mask/parameter defaults into it.
                box.outputs['Mesh'].sv_set([])
                self.transfer(box.outputs['Mesh'], native.inputs['Mesh'])
                native.process()
                self.assertEqual(native.outputs['Mesh'].sv_get(), [])

    def test_solidify_subdivide_dual_mesh_equivalence(self):
        import numpy as np
        self.tree.sv_process = False
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        box.process()
        # A closed cube is valid for both solidify kernels and dual mesh.
        source = SvMesh([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                         [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]],
                        [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],
                         [0,4],[1,5],[2,6],[3,7]],
                        [[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],
                         [2,3,7,6],[3,0,4,7]])
        original = source.to_pydata()
        for kind, names, cases in (
            ('SvSolidifyNodeMk2', ('Vertices','Edges','Polygons'),
             ({'implementation':'Sverchok'}, {'implementation':'Blender'})),
            ('SvSubdivideNodeMK2', ('Vertices','Edges','Faces'),
             ({'cuts':0}, {'cuts':1}, {'cuts':2, 'out_np':(True,True,False,False)})),
            ('SvDualMeshNodeMK2', ('vertices','edges','polygons'),
             ({'dual_mesh_levels':0}, {'dual_mesh_levels':1}, {'dual_mesh_levels':2}))):
            with self.subTest(kind=kind):
                legacy, native = self.create(kind), self.create(kind)
                legacy.mesh_input_mode = 'COMPONENTS'
                legacy.mesh_output_mode = 'BOTH'
                for node in (legacy, native):
                    viewer = self.create('SvMeshViewer')
                    viewer.is_active = False
                    self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
                for src, dst, data in zip(('Vers','Edgs','Pols'), names, original):
                    self.tree.links.new(box.outputs[src], legacy.inputs[dst])
                    box.outputs[src].sv_set([data])
                    self.transfer(box.outputs[src], legacy.inputs[dst])
                self.tree.links.new(box.outputs['Mesh'], native.inputs['Mesh'])
                box.outputs['Mesh'].sv_set([source])
                self.transfer(box.outputs['Mesh'], native.inputs['Mesh'])
                for options in cases:
                    with self.subTest(options=options):
                        for node in (legacy, native):
                            for key, value in options.items():
                                setattr(node, key, value)
                            node.process()
                        a, b = [node.outputs['Mesh'].sv_get()[0] for node in (legacy,native)]
                        np.testing.assert_allclose(a.vertices,b.vertices,atol=2e-5,rtol=2e-5)
                        self.assertEqual(a.edges.tolist(), b.edges.tolist())
                        self.assertEqual(a.faces.to_list(), b.faces.to_list())
                        self.assertEqual(source.to_pydata(), original)
                box.outputs['Mesh'].sv_set([])
                self.transfer(box.outputs['Mesh'], native.inputs['Mesh'])
                native.process()
                self.assertEqual(native.outputs['Mesh'].sv_get(), [])

    def test_merge_by_distance_mesh_with_provenance(self):
        import numpy as np
        self.tree.sv_process = False
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        source = SvMesh([[0,0,0],[0,0,0],[1,0,0],[0,1,0],[2,0,0]],
                        [[0,2],[1,2],[2,4]], [[0,2,3],[1,2,3]])
        original = source.to_pydata()
        legacy, native = [self.create('SvMergeByDistanceNumpyNode') for _ in range(2)]
        legacy.mesh_input_mode = 'COMPONENTS'
        for node in (legacy, native):
            node.neighbor_backend = 'GRID_PY'
            node.mesh_data = True
            node.mesh_output_mode = 'BOTH'
            node.numpy_vertices = node.numpy_edges = True
            viewer = self.create('SvMeshViewer')
            viewer.is_active = False
            self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
            for name in ('VertData', 'EdgeData', 'FaceData', 'Vert Init Index',
                         'Edge Init Index', 'Face Init Index', 'Doubles'):
                sink = self.create('NodeReroute')
                self.tree.links.new(node.outputs[name], sink.inputs[0])
        for src, dst, value in zip(('Vers','Edgs','Pols'), ('Vertices','Edges','Polygons'), original):
            self.tree.links.new(box.outputs[src], legacy.inputs[dst])
            box.outputs[src].sv_set([value])
            self.transfer(box.outputs[src], legacy.inputs[dst])
        self.tree.links.new(box.outputs['Mesh'], native.inputs['Mesh'])
        box.outputs['Mesh'].sv_set([source])
        self.transfer(box.outputs['Mesh'], native.inputs['Mesh'])
        from sverchok.core.socket_data import sv_set_socket
        for node in (legacy, native):
            for name, data in (('VertData', [['a','b','c','d','e']]),
                               ('EdgeData', [['a','b','c']]),
                               ('FaceData', [['a','b']])):
                reroute = self.create('NodeReroute')
                self.tree.links.new(reroute.outputs[0], node.inputs[name])
                sv_set_socket(node.inputs[name], data)
            node.process()
        a, b = [node.outputs['Mesh'].sv_get()[0] for node in (legacy,native)]
        self.assertEqual(len(b.vertices), 4)
        self.assertEqual(len(b.faces), 1)
        self.assertEqual(a.to_pydata(), b.to_pydata())
        for name in ('VertData','EdgeData','FaceData','Vert Init Index',
                     'Edge Init Index','Face Init Index','Doubles'):
            self.assertEqual(legacy.outputs[name].sv_get(), native.outputs[name].sv_get())
        self.assertEqual(source.to_pydata(), original)

    def test_wireframe_mesh_only_output(self):
        import numpy as np
        self.tree.sv_process = False
        box = self.box()
        box.mesh_output_mode = 'BOTH'
        source = SvMesh([[0,0,0],[2,0,0],[2,2,0],[0,2,0]],
                        [[0,1],[1,2],[2,3],[3,0]], [[0,1,2,3]])
        original = source.to_pydata()
        legacy, native = [self.create('SvWireframeNode') for _ in range(2)]
        legacy.mesh_input_mode = 'COMPONENTS'
        for node in (legacy, native):
            viewer = self.create('SvMeshViewer')
            viewer.is_active = False
            self.tree.links.new(node.outputs['Mesh'], viewer.inputs['Mesh'])
        for src, dst, data in (('Vers','vertices',original[0]),('Pols','polygons',original[2])):
            self.tree.links.new(box.outputs[src], legacy.inputs[dst])
            box.outputs[src].sv_set([data])
            self.transfer(box.outputs[src], legacy.inputs[dst])
        self.tree.links.new(box.outputs['Mesh'], native.inputs['Mesh'])
        box.outputs['Mesh'].sv_set([source])
        self.transfer(box.outputs['Mesh'], native.inputs['Mesh'])
        for boundary in (True, False):
            for node in (legacy, native):
                node.boundary = boundary
                node.process()
            a, b = [node.outputs['Mesh'].sv_get()[0] for node in (legacy,native)]
            np.testing.assert_allclose(a.vertices,b.vertices)
            self.assertEqual(a.edges.tolist(),b.edges.tolist())
            self.assertEqual(a.faces.to_list(),b.faces.to_list())
        self.assertEqual(source.to_pydata(),original)

    def test_mesh_join_hybrid_group_modes(self):
        import numpy as np
        from sverchok.core.socket_data import sv_set_socket
        self.tree.sv_process = False
        meshes = [SvMesh([[0,0,0],[1,0,0],[0,1,0]], [[0,1]], [[0,1,2]]),
                  SvMesh([[2,0,0],[3,0,0]], [[0,1]])]
        legacy, native = [self.create('SvMeshJoinNodeMK3') for _ in range(2)]
        self.assertEqual(native.mesh_input_mode, 'MESH')
        self.assertEqual(native.mesh_output_mode, 'MESH')
        legacy.mesh_input_mode = 'COMPONENTS'
        for node in (legacy, native):
            node.do_last_group_empty = True
            node.sv_update()
            node.mesh_output_mode = 'BOTH'
            sink = self.create('NodeReroute')
            self.tree.links.new(node.outputs['Mesh'], sink.inputs[0])
            for i, mesh in enumerate(meshes):
                if node == legacy:
                    values = list(zip(('vertices','edges','polygons'), mesh.to_pydata()))
                else:
                    values = [('mesh', mesh)]
                for name, value in values:
                    src = self.create('NodeReroute')
                    target = node.inputs[f'{name}{i}']
                    self.tree.links.new(src.outputs[0], target)
                    sv_set_socket(target, [value])
                node.sv_update()
            self.assertIn('mesh2', node.inputs)
            src = self.create('NodeReroute')
            self.tree.links.new(src.outputs[0], node.inputs['matrices1'])
            sv_set_socket(node.inputs['matrices1'], [Matrix.Translation((2,3,4))])
        for join in (True, False):
            for apply in (True, False):
                for node in (legacy, native):
                    node.mesh_join = join
                    node.matrixes_apply = apply
                    node.process()
                a,b = [n.outputs['Mesh'].sv_get() for n in (legacy,native)]
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b):
                    np.testing.assert_allclose(x.vertices,y.vertices)
                    self.assertEqual(x.edges.tolist(),y.edges.tolist())
                    self.assertEqual(x.faces.to_list(),y.faces.to_list())
                self.assertEqual(legacy.outputs['original_ids'].sv_get(),
                                 native.outputs['original_ids'].sv_get())
        identifier = native.inputs['mesh0'].identifier
        native.mesh_input_mode = 'COMPONENTS'
        self.assertTrue(native.inputs['mesh0'].is_linked)
        self.assertFalse(native.inputs['mesh0'].hide)
        self.assertEqual(native.inputs['mesh0'].identifier, identifier)

    def test_fill_holes_mesh_input(self):
        from sverchok.core.socket_data import sv_set_socket
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],
                      [[0,1],[1,2],[2,3],[3,0]])
        legacy,native = [self.create('SvFillsHoleNodeMK2') for _ in range(2)]
        legacy.mesh_input_mode = 'COMPONENTS'
        for node in (legacy,native):
            sink = self.create('NodeReroute')
            self.tree.links.new(node.outputs['Mesh'],sink.inputs[0])
        for node,values in ((legacy, [('vertices',mesh.vertices.tolist()),('edges',mesh.edges.tolist())]),
                            (native, [('Mesh',mesh)])):
            for name,value in values:
                src = self.create('NodeReroute')
                self.tree.links.new(src.outputs[0],node.inputs[name])
                sv_set_socket(node.inputs[name],[value])
        for invert in (False,True):
            for node in (legacy,native):
                node.invert_normals = invert
                node.process()
            a,b = [n.outputs['Mesh'].sv_get()[0] for n in (legacy,native)]
            self.assertEqual(len(b.faces),1)
            self.assertEqual(a.to_pydata(),b.to_pydata())
        self.assertEqual(len(mesh.faces),0)
