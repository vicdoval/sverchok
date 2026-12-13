# SPDX-License-Identifier: GPL-3.0-or-later
"""Adaptive Polygons node regressions in Blender."""
import bpy
import numpy as np

from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.testing import SverchokTestCase

RECIPIENT = [(0,0,0), (1,0,0), (1,1,0), (0,1,0),
             (2,0,0), (3,0,0), (2,1,0),
             (4,0,0), (5,0,0), (5,1,0), (4,1,0)]
FACES = [[0,1,2,3], [4,5,6], [7,8,9,10]]
DONOR = [(2,3,0), (4,3,0), (4,5,0), (2,5,0)]
OUTPUTS = ('Vertices', 'Edges', 'Polygons', 'FaceData',
           'VertRecptIdx', 'EdgeRecptIdx', 'FaceRecptIdx')


class AdaptivePolygonsTests(SverchokTestCase):
    def setUp(self):
        super().setUp()
        self.tree = bpy.data.node_groups.new('AdaptivePolygonsCI', 'SverchCustomTreeType')
        self.tree.sv_process = False

    def tearDown(self):
        bpy.data.node_groups.remove(self.tree)
        super().tearDown()

    def run_node(self, inputs=None, *, output_names=OUTPUTS, **settings):
        node = self.tree.nodes.new('SvAdaptivePolygonsNodeMk3')
        node.implementation = 'NumPy'
        for key, value in settings.items():
            setattr(node, key, value)
        values = {'Vertices Recipient': [RECIPIENT],
                  'Polygons Recipient': [FACES],
                  'Vertices Donor': [DONOR],
                  'Edges Donor': [[[0,1], [1,2], [2,3], [3,0]]],
                  'Polygons Donor': [[[0,1,2,3]]]}
        values.update(inputs or {})
        for name, value in values.items():
            reroute = self.tree.nodes.new('NodeReroute')
            self.tree.links.new(reroute.outputs[0], node.inputs[name])
            sv_set_socket(node.inputs[name], value)
        for name in output_names:
            reroute = self.tree.nodes.new('NodeReroute')
            self.tree.links.new(node.outputs[name], reroute.inputs[0])
        node.process()
        return {name: node.outputs[name].sv_get(deepcopy=False) for name in output_names}

    def test_mask_preserves_recipient_indices(self):
        result = self.run_node({'PolyMask': [[1,0,1]]})
        self.assertEqual(result['FaceRecptIdx'], [[0], [2]])
        self.assertEqual(result['VertRecptIdx'], [[0]*4, [2]*4])

    def test_as_is_preserves_recipient_indices(self):
        result = self.run_node({'PolyMask': [[1,0,1]]}, mask_mode='ASIS',
                               output_numpy=True)
        self.assertEqual(result['FaceRecptIdx'], [[0], [1], [2]])
        self.assertIsInstance(result['Vertices'][1], np.ndarray)

    def test_join_multiple_recipients(self):
        other = [(x+10,y,z) for x,y,z in RECIPIENT]
        result = self.run_node({'Vertices Recipient': [RECIPIENT, other]},
                               join=True)
        self.assertEqual([len(v) for v in result['Vertices']], [12,12])
        self.assertEqual([len(p) for p in result['Polygons']], [3,3])
        self.assertEqual(result['FaceRecptIdx'], [[0,1,2], [0,1,2]])
        np.testing.assert_allclose(np.asarray(result['Vertices'][1]) -
                                   np.asarray(result['Vertices'][0]),
                                   np.tile([10,0,0], (12,1)), atol=1e-6)

    def test_join_all_skipped(self):
        result = self.run_node({'PolyMask': [[0]]}, join=True)
        self.assertEqual(result['Vertices'], [[]])
        self.assertEqual(result['FaceRecptIdx'], [[]])

    def test_mixed_triangle_quad_matches_individual_faces(self):
        for backend in ('NumPy', 'Mathutils', 'Auto'):
            with self.subTest(backend=backend):
                result = self.run_node(implementation=backend)
                for i, face in enumerate(FACES):
                    isolated = self.run_node({'Polygons Recipient': [[face]]},
                                             implementation=backend)
                    np.testing.assert_allclose(result['Vertices'][i],
                                               isolated['Vertices'][0], atol=1e-5)

    def test_optional_face_data(self):
        result = self.run_node()
        self.assertEqual(result['FaceData'], [[None], [None], [None]])

    def test_index_matching_keeps_later_donor_data(self):
        result = self.run_node({'Vertices Donor': [DONOR, DONOR],
                                'FaceData Donor': [[], ['second']],
                                'Donor Index': [[0,1,0]]},
                               matching_mode='PERFACE', donor_matching_mode='INDEX')
        self.assertEqual(result['FaceData'], [[None], ['second'], [None]])

    def test_cached_donors_with_alternating_rotation_and_width(self):
        other = [(x*2,y,z+.2) for x,y,z in DONOR]
        inputs = {'Vertices Donor': [DONOR, other],
                  'Donor Index': [[0,1,0]],
                  'Z_Rotation': [[.1,.3,.1]],
                  'W_Coef': [[.8,1.3,.8]]}
        settings = {'matching_mode': 'PERFACE', 'donor_matching_mode': 'INDEX',
                    'normal_mode': 'FACE'}
        actual = self.run_node(inputs, **settings)
        for i, face in enumerate(FACES):
            isolated = self.run_node({
                'Polygons Recipient': [[face]],
                'Vertices Donor': [[DONOR, other][i % 2]],
                'Z_Rotation': [[inputs['Z_Rotation'][0][i]]],
                'W_Coef': [[inputs['W_Coef'][0][i]]],
            }, normal_mode='FACE')
            np.testing.assert_allclose(actual['Vertices'][i],
                                       isolated['Vertices'][0], atol=1e-6)

    def test_weight_cache_reuses_only_compatible_weights(self):
        from sverchok.nodes.modifier_make.adaptive_polygons_mk3 import DonorData
        donor = DonorData()
        donor.raw_verts_np = np.array(DONOR, dtype=float)
        donor.quad_verts_np = donor.raw_verts_np.copy()
        donor.tri_vert_1, donor.tri_vert_2, donor.tri_vert_3 = DONOR[:3]
        a = donor.interpolation_weights('QUAD', (0,1), 1.0)
        self.assertIs(a, donor.interpolation_weights('QUAD', (0,1), 1.0))
        self.assertIsNot(a, donor.interpolation_weights('QUAD', (0,1), 1.5))
        self.assertEqual(donor.interpolation_weights('TRI', (0,1), 1.0).shape, (4,3))
        for width in range(2, 20):
            donor.interpolation_weights('QUAD', (0,1), float(width))
        self.assertLessEqual(len(donor.weights), 8)

    def test_batch_groups_preserve_mixed_patch_order(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        inputs = {'Z_Coef': [[.5,1.2,2.0]], 'Z_Offset': [[.1,.2,.3]],
                  'PolyRotation': [[0,1,2]]}
        with patch.object(module, 'map_patch_batch', wraps=module.map_patch_batch) as batch:
            result = self.run_node(inputs, implementation='NumPy', output_numpy=True)
            self.assertTrue(batch.called)
        self.assertEqual(result['FaceRecptIdx'], [[0], [1], [2]])
        for i, face in enumerate(FACES):
            isolated = self.run_node({
                'Polygons Recipient': [[face]],
                **{name: [[values[0][i]]] for name, values in inputs.items()}
            }, implementation='NumPy', output_numpy=True)
            np.testing.assert_allclose(result['Vertices'][i],
                                       isolated['Vertices'][0], atol=1e-6)

    def test_batch_fan_and_frame_keep_original_face_ids(self):
        result = self.run_node({'PolyMask': [[4,6,1]]}, mask_mode='TRANSFORM',
                               implementation='NumPy', output_numpy=True)
        self.assertEqual(result['FaceRecptIdx'], [[0]]*4 + [[1]]*3 + [[2]])
        self.assertTrue(all(isinstance(v, np.ndarray) for v in result['Vertices']))
        self.assertTrue(all(np.isfinite(v).all() for v in result['Vertices']))

    def test_join_numpy_vertices_with_and_without_weld(self):
        for weld in (False, True):
            with self.subTest(weld=weld):
                result = self.run_node(join=True, remove_doubles=weld, output_numpy=True)
                self.assertIsInstance(result['Vertices'][0], np.ndarray)
                self.assertEqual(result['Vertices'][0].shape[1], 3)
                self.assertEqual(len(result['Vertices'][0]), len(result['VertRecptIdx'][0]))
                self.assertEqual(len(result['Edges'][0]), len(result['EdgeRecptIdx'][0]))
                self.assertEqual(len(result['Polygons'][0]), len(result['FaceRecptIdx'][0]))

    def test_numba_node_backends_match_numpy(self):
        from unittest.mock import patch
        from sverchok.dependencies import numba
        if numba is None:
            self.skipTest("Numba not installed")
        from sverchok.utils.mesh import adaptive_polygons_numba as module
        inputs = {'PolyMask': [[4,6,1]], 'Z_Offset': [[.2,.3,.4]],
                  'FaceData Donor': [['panel']]}
        settings = {'mask_mode': 'TRANSFORM', 'normal_interp_mode': 'SMOOTH',
                    'output_numpy': True, 'join': True}
        expected = self.run_node(inputs, implementation='NumPy', **settings)
        for implementation in ('Numba', 'NumbaParallel'):
            with self.subTest(backend=implementation):
                with patch.object(module, 'map_patch_batch_numba',
                                  wraps=module.map_patch_batch_numba) as compiled:
                    actual = self.run_node(inputs, implementation=implementation, **settings)
                    self.assertTrue(compiled.called)
                    if implementation == 'NumbaParallel':
                        self.assertTrue(any(c.kwargs.get('parallel') for c in compiled.call_args_list))
                np.testing.assert_allclose(actual['Vertices'][0], expected['Vertices'][0], atol=1e-10)
                for name in OUTPUTS[1:]:
                    self.assertEqual(actual[name], expected[name])

    def test_numba_node_falls_back_when_dependency_unavailable(self):
        from unittest.mock import patch
        from sverchok import dependencies
        expected = self.run_node(implementation='NumPy', output_numpy=True)
        with patch.object(dependencies, 'numba', None):
            for implementation in ('Numba', 'NumbaParallel'):
                actual = self.run_node(implementation=implementation, output_numpy=True)
                for a, b in zip(actual['Vertices'], expected['Vertices']):
                    np.testing.assert_allclose(a, b)
                for name in OUTPUTS[1:]:
                    self.assertEqual(actual[name], expected[name])

    def test_numpy_topology_opt_in(self):
        for join, weld in ((False,False),(True,False),(True,True)):
            settings = dict(join=join, remove_doubles=weld, output_numpy=True)
            plain = self.run_node(**settings)
            dense = self.run_node(output_numpy_topology=True, **settings)
            for name in ('Edges', 'Polygons'):
                self.assertEqual(len(plain[name]), len(dense[name]))
                for a,b in zip(plain[name],dense[name]):
                    self.assertIsInstance(b, np.ndarray)
                    self.assertEqual(b.dtype, np.int64)
                    np.testing.assert_array_equal(a,b)
            for a,b in zip(plain['Vertices'],dense['Vertices']):
                np.testing.assert_allclose(a,b)
            for name in ('FaceData','VertRecptIdx','EdgeRecptIdx','FaceRecptIdx'):
                self.assertEqual(plain[name],dense[name])

    def test_numpy_topology_ragged_as_is(self):
        result = self.run_node({'PolyMask': [[0]]}, mask_mode='ASIS',
                               join=True, output_numpy_topology=True)
        self.assertIsInstance(result['Edges'][0], np.ndarray)
        self.assertIsInstance(result['Polygons'][0], list)
        self.assertEqual([len(f) for f in result['Polygons'][0]], [4,3,4])

    def test_auto_batches_many_small_donors(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        verts, faces = [], []
        for i in range(100):
            base = len(verts)
            verts.extend([(i*2,0,0),(i*2+1,0,0),(i*2+1,1,0),(i*2,1,0)])
            faces.append([base,base+1,base+2,base+3])
        inputs = {'Vertices Recipient': [verts], 'Polygons Recipient': [faces]}
        with patch.object(module, 'map_patch_batch', wraps=module.map_patch_batch) as batch:
            result = self.run_node(inputs, implementation='Auto', output_numpy=True)
            self.assertTrue(batch.called)
        expected = self.run_node(inputs, implementation='NumPy', output_numpy=True)
        for a,b in zip(result['Vertices'],expected['Vertices']):
            np.testing.assert_allclose(a,b)
        self.assertEqual(result['FaceRecptIdx'], expected['FaceRecptIdx'])

    def test_dense_recipient_face_normal_route(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        inputs = {'Polygons Recipient': [[FACES[0], FACES[2]]],
                  'Normal Mode': [[0]], 'Z_Offset': [[.4]]}
        for mask in (1, 4):
            settings = dict(implementation='NumPy', output_numpy=True,
                            mask_mode='TRANSFORM')
            inputs['PolyMask'] = [[mask]]
            expected = self.run_node(inputs, **settings)
            with patch.object(module, 'bmesh_from_pydata', side_effect=AssertionError('unexpected BMesh')):
                actual = self.run_node(inputs, experimental_dense_recipient=True, **settings)
            for a,b in zip(actual['Vertices'],expected['Vertices']):
                np.testing.assert_allclose(a,b,atol=2e-6)
            for name in OUTPUTS[1:]:
                self.assertEqual(actual[name],expected[name])

    def test_dense_recipient_nonplanar_ngon_falls_back(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        with patch.object(module, 'bmesh_from_pydata', wraps=module.bmesh_from_pydata) as bmesh:
            self.run_node({'Normal Mode': [[1]], 'Vertices Recipient': [[(0,0,0),(2,0,0),(3,1,.1),(1,2,0),(0,1,0)]], 'Polygons Recipient': [[[0,1,2,3,4]]]}, experimental_dense_recipient=True)
            self.assertTrue(bmesh.called)

    def test_direct_array_recipient_matches_scalar(self):
        # Nonplanar shared vertices, rotated corners, both normal modes and
        # shell-factor cache. Include a donor with nonzero height.
        vertices = [(0,0,0),(1,0,.2),(1,1,0),(0,1,.1),(2,0,.3),(2,1,-.1)]
        faces = [[0,1,2,3],[1,4,5,2]]
        donor = [(x,y,z+.1*i) for i,(x,y,z) in enumerate(DONOR)]
        for normal in (0,1):
            for shell in (False,True):
                inputs = {'Vertices Recipient': [vertices],
                          'Polygons Recipient': [faces], 'Vertices Donor': [donor],
                          'Normal Mode': [[normal]], 'PolyRotation': [[1,2]]}
                settings = dict(use_shell_factor=shell, output_numpy=True)
                a = self.run_node(inputs, implementation='Mathutils', **settings)
                b = self.run_node(inputs, implementation='NumPy', **settings)
                for x,y in zip(a['Vertices'],b['Vertices']):
                    np.testing.assert_allclose(x,y,atol=2e-6)
                for name in OUTPUTS[1:]:
                    self.assertEqual(a[name],b[name])

    def test_join_deferred_list_conversion(self):
        for mask in ([[1]], [[1,0,1]]):
            for weld in (False,True):
                inputs = {'PolyMask': mask}
                settings = dict(join=True, remove_doubles=weld, mask_mode='ASIS',
                                implementation='NumPy')
                plain = self.run_node(inputs, output_numpy=False, **settings)
                dense = self.run_node(inputs, output_numpy=True, **settings)
                self.assertIsInstance(plain['Vertices'][0], list)
                np.testing.assert_allclose(plain['Vertices'][0], dense['Vertices'][0])
                for name in OUTPUTS[1:]:
                    self.assertEqual(plain[name],dense[name])

    def test_direct_join_buffer_dispatch_and_order(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        settings = dict(implementation='NumPy', join=True, output_numpy=True,
                        output_numpy_topology=True)
        for widths, mask in (([[1]], [[1]]), ([[1,.7,1]], [[1]]),
                             ([[1]], [[1,0,1]])):
            inputs = {'W_Coef': widths, 'PolyMask': mask}
            contiguous = widths == [[1]] and mask == [[1]]
            if contiguous:
                inputs['Polygons Recipient'] = [[FACES[0], FACES[2]]]
            with patch.object(module, 'DIRECT_BUFFER_MIN_VERTICES', 1000000):
                expected = self.run_node(inputs, mask_mode='ASIS', **settings)
            with patch.object(module, 'DIRECT_BUFFER_MIN_VERTICES', 1):
                with patch.object(module, 'map_patch_batch', wraps=module.map_patch_batch) as batch:
                    actual = self.run_node(inputs, mask_mode='ASIS', **settings)
                    if contiguous:
                        self.assertTrue(any(c.kwargs.get('out') is not None
                                            for c in batch.call_args_list))
            np.testing.assert_allclose(actual['Vertices'][0], expected['Vertices'][0])
            for name in ('Edges','Polygons'):
                if isinstance(actual[name][0], np.ndarray):
                    np.testing.assert_array_equal(actual[name][0], expected[name][0])
                else:
                    self.assertEqual(actual[name], expected[name])
            for name in ('FaceData','VertRecptIdx','EdgeRecptIdx','FaceRecptIdx'):
                self.assertEqual(actual[name], expected[name])

    def test_direct_join_buffer_subpatches(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        settings = dict(implementation='NumPy', join=True, output_numpy=True,
                        output_numpy_topology=True, mask_mode='TRANSFORM')
        for mode in range(4, 12):
            inputs = {'PolyMask': [[mode, 1, mode]],
                      'FrameWidth': [[.3, .7, 1.0]]}
            with patch.object(module, 'DIRECT_BUFFER_MIN_VERTICES', 1000000):
                expected = self.run_node(inputs, **settings)
            with patch.object(module, 'DIRECT_BUFFER_MIN_VERTICES', 1):
                with patch.object(module, 'map_patch_batch', wraps=module.map_patch_batch) as batch:
                    actual = self.run_node(inputs, **settings)
                    self.assertTrue(batch.called)
                # With no intervening As Is face, a group can write directly.
                with patch.object(module, 'map_patch_batch', wraps=module.map_patch_batch) as batch:
                    self.run_node({'PolyMask': [[mode]], 'FrameWidth': [[.3]]}, **settings)
                    self.assertTrue(any(c.kwargs.get('out') is not None
                                        for c in batch.call_args_list))
            np.testing.assert_allclose(actual['Vertices'][0], expected['Vertices'][0])
            self.assertEqual(len(actual['Vertices'][0]), 35)
            for name in ('Edges', 'Polygons'):
                if isinstance(actual[name][0], np.ndarray):
                    np.testing.assert_array_equal(actual[name][0], expected[name][0])
                else:
                    self.assertEqual(actual[name], expected[name])
            for name in ('FaceData','VertRecptIdx','EdgeRecptIdx','FaceRecptIdx'):
                self.assertEqual(actual[name], expected[name])

    def test_direct_join_buffer_legacy_fallback(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        with patch.object(module, 'DIRECT_BUFFER_MIN_VERTICES', 1):
            with patch.object(module.OutputData, 'allocate_joined_buffer',
                              side_effect=AssertionError('unexpected preallocation')):
                self.run_node({'PolyMask': [[4]]}, mask_mode='TRANSFORM',
                              implementation='Mathutils', join=True, output_numpy=True)

    def test_vectorized_subpatches_match_previous_array_route(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        vertices = [(0,0,0),(2,0,.2),(2,1,0),(0,1,.3),(3,0,.4),(3,1,-.1)]
        faces = [[0,1,2,3],[1,4,5,2]]
        donor = [(x,y,z+.13*i) for i,(x,y,z) in enumerate(DONOR)]
        inputs = {'Vertices Recipient': [vertices], 'Polygons Recipient': [faces],
                  'Vertices Donor': [donor], 'Z_Offset': [[.4,-.2]],
                  'W_Coef': [[.9,1.3]], 'PolyRotation': [[1,2]],
                  'Normal Mode': [[1,0]]}
        for mode in range(4,12):
            for shell in (False,True):
                inputs['PolyMask'] = [[mode]]
                inputs['FrameWidth'] = [[.3,1.0]]
                settings = dict(implementation='NumPy', output_numpy=True,
                                mask_mode='TRANSFORM', use_shell_factor=shell)
                with patch.object(module.SvAdaptivePolygonsNodeMk3, 'queue_subpatches',
                                  return_value=False):
                    expected = self.run_node(inputs, **settings)
                actual = self.run_node(inputs, **settings)
                self.assertEqual(len(actual['Vertices']), len(expected['Vertices']))
                for a,b in zip(actual['Vertices'],expected['Vertices']):
                    np.testing.assert_allclose(a,b,atol=2e-6,rtol=2e-6)
                for name in OUTPUTS[1:]:
                    self.assertEqual(actual[name],expected[name])

    def test_subpatch_auto_z_scaling_falls_back(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        with patch.object(module.SvAdaptivePolygonsNodeMk3, 'calc_z_scale',
                          autospec=True, return_value=1.0) as scale:
            self.run_node({'PolyMask': [[4]]}, mask_mode='TRANSFORM',
                          z_scale='AUTO', implementation='NumPy')
            self.assertTrue(scale.called)

    def test_dense_recipient_mapped_normals_parity(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        inputs = {'Vertices Recipient': [[(0,0,0),(1,0,.2),(1,1,0),
                                          (0,1,.1),(2,0,.3),(2,1,-.1)]],
                  'Polygons Recipient': [[[0,1,2,3],[1,4,5,2]]],
                  'Vertices Donor': [[(x,y,z+.1*i) for i,(x,y,z) in enumerate(DONOR)]],
                  'Normal Mode': [[1,0]], 'Z_Offset': [[.4]], 'PolyRotation': [[1,2]]}
        for mask in (1,4):
            for interp in ('LINEAR','SMOOTH'):
                inputs['PolyMask'] = [[mask]]
                settings = dict(implementation='NumPy', output_numpy=True,
                                mask_mode='TRANSFORM', normal_interp_mode=interp)
                expected = self.run_node(inputs, **settings)
                with patch.object(module, 'bmesh_from_pydata',
                                  side_effect=AssertionError('unexpected BMesh')):
                    actual = self.run_node(inputs, experimental_dense_recipient=True, **settings)
                for a,b in zip(actual['Vertices'],expected['Vertices']):
                    np.testing.assert_allclose(a,b,atol=3e-6,rtol=3e-6)
                for name in OUTPUTS[1:]:
                    self.assertEqual(actual[name],expected[name])

    def test_dense_recipient_mixed_arity_parity(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        inputs = {'Vertices Recipient': [[(0,0,0),(2,0,.2),(2,1,.4),(0,1,-.2),
                                          (3,0,.7),(3,2,-.1)]],
                  'Polygons Recipient': [[[1,4,2],[0,1,2,3],[4,5,2]]],
                  'Vertices Donor': [[(x,y,z+.1*i) for i,(x,y,z) in enumerate(DONOR)]],
                  'Normal Mode': [[1,0,1]], 'Z_Offset': [[.4]], 'PolyRotation': [[1,2]]}
        for mask in (None, [[4]], [[6]]):
            settings = dict(implementation='NumPy', output_numpy=True, join=True)
            if mask:
                inputs['PolyMask'] = mask
                settings['mask_mode'] = 'TRANSFORM'
            expected = self.run_node(inputs, **settings)
            with patch.object(module, 'bmesh_from_pydata',
                              side_effect=AssertionError('unexpected BMesh')):
                actual = self.run_node(inputs, experimental_dense_recipient=True, **settings)
            np.testing.assert_allclose(actual['Vertices'][0],expected['Vertices'][0],
                                       atol=1e-5,rtol=0)
            for name in OUTPUTS[1:]:
                self.assertEqual(actual[name],expected[name])

    def test_auto_z_scale_cached_lengths_match_uncached(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module

        def uncached(node, donor, mode, width):
            if mode == 'TRI':
                source = [donor.tri_vert_1/width, donor.tri_vert_2/width,
                          donor.tri_vert_3/width]
            else:
                source = [node.from2d(donor.min_x, donor.min_y),
                          node.from2d(donor.min_x, donor.max_y),
                          node.from2d(donor.max_x, donor.max_y),
                          node.from2d(donor.max_x, donor.min_y)]
            return [(source[i] - source[(i+1)%len(source)]).length
                    for i in range(len(source))]

        inputs = {'Vertices Donor': [[(x,y,z+.13*i) for i,(x,y,z) in enumerate(DONOR)]],
                  'W_Coef': [[.8,1.3,.8]], 'PolyRotation': [[1,2,0]],
                  'Z_Coef': [[.5,1.1,2.0]]}
        for mode in (None, 4, 5, 6, 10):
            settings = dict(implementation='NumPy', output_numpy=True, z_scale='AUTO')
            if mode is not None:
                settings['mask_mode'] = 'TRANSFORM'
                inputs['PolyMask'] = [[mode]]
            with patch.object(module.SvAdaptivePolygonsNodeMk3, 'donor_source_lengths', uncached):
                expected = self.run_node(inputs, **settings)
            actual = self.run_node(inputs, **settings)
            for x,y in zip(actual['Vertices'],expected['Vertices']):
                np.testing.assert_array_equal(x,y)
            for name in OUTPUTS[1:]:
                self.assertEqual(actual[name],expected[name])

    def test_auto_z_scale_source_cache_is_bounded(self):
        from mathutils import Vector
        from sverchok.nodes.modifier_make.adaptive_polygons_mk3 import DonorData
        node = self.tree.nodes.new('SvAdaptivePolygonsNodeMk3')
        donor = DonorData()
        donor.tri_vert_1, donor.tri_vert_2, donor.tri_vert_3 = map(Vector, DONOR[:3])
        first = node.donor_source_lengths(donor, 'TRI', 1.)
        self.assertIs(first, node.donor_source_lengths(donor, 'TRI', 1.))
        for width in range(2, 20):
            node.donor_source_lengths(donor, 'TRI', float(width))
        self.assertLessEqual(len(donor.source_lengths), 8)

    def test_indexed_patches_match_immediate_gather(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        inputs = {'Vertices Recipient': [[(0,0,0),(2,0,.2),(2,1,.4),(0,1,-.2),
                                          (3,0,.7),(3,2,-.1)]],
                  'Polygons Recipient': [[[1,4,2],[0,1,2,3],[4,5,2]]],
                  'Vertices Donor': [[(x,y,z+.1*i) for i,(x,y,z) in enumerate(DONOR)]],
                  'Normal Mode': [[1,0,1]], 'Z_Offset': [[.4,-.2]],
                  'W_Coef': [[.8,1.3,.8]], 'PolyRotation': [[1,2,0]],
                  'Z_Rotation': [[.1,.2,.1]]}
        for dense, shell in ((False,False),(False,True),(True,False)):
            for join in (False, True):
                settings = dict(implementation='NumPy', output_numpy=True, join=join,
                                experimental_dense_recipient=dense, use_shell_factor=shell)
                with patch.object(module, 'INDEXED_PATCH_MIN_FACES', 1000000):
                    expected = self.run_node(inputs, **settings)
                with patch.object(module, 'INDEXED_PATCH_MIN_FACES', 1):
                    with patch.object(module.SvAdaptivePolygonsNodeMk3, 'queue_numpy_patch',
                                      side_effect=AssertionError('unexpected immediate gather')):
                        actual = self.run_node(inputs, **settings)
                for a,b in zip(actual['Vertices'],expected['Vertices']):
                    np.testing.assert_array_equal(a,b)
                for name in OUTPUTS[1:]:
                    self.assertEqual(actual[name],expected[name])

    def test_indexed_patches_across_flush_boundaries(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        vertices, faces = [], []
        for i in range(2051):
            start = len(vertices)
            vertices.extend([(i*2,0,0),(i*2+1,0,.1),(i*2,1,0)])
            faces.append([start,start+1,start+2])
        inputs = {'Vertices Recipient': [vertices], 'Polygons Recipient': [faces],
                  'Normal Mode': [[1,0]], 'PolyRotation': [[0,1,2]]}
        settings = dict(implementation='NumPy', output_numpy=True, join=True,
                        output_numpy_topology=True)
        with patch.object(module, 'INDEXED_PATCH_MIN_FACES', 1000000):
            expected = self.run_node(inputs, **settings)
        with patch.object(module, 'map_patch_batch', wraps=module.map_patch_batch) as batch:
            actual = self.run_node(inputs, **settings)
            self.assertGreaterEqual(batch.call_count, 2)
        np.testing.assert_array_equal(actual['Vertices'][0],expected['Vertices'][0])
        for name in ('Edges','Polygons'):
            np.testing.assert_array_equal(actual[name][0],expected[name][0])
        for name in OUTPUTS[3:]:
            self.assertEqual(actual[name],expected[name])

    def test_batch_auto_z_scale_against_mathutils_lengths(self):
        from mathutils import Vector
        from sverchok.utils.mesh.adaptive_polygons_batch import auto_z_scale_batch
        node = self.tree.nodes.new('SvAdaptivePolygonsNodeMk3')
        rng = np.random.default_rng(42)
        for width in (3,4):
            corners = rng.normal(size=(64,width,3)).astype(np.float32)
            corners[0] = 0
            corners[1,1] = corners[1,0]
            corners[2] *= 1e-8
            for source in (np.arange(1,width+1), np.zeros(width),
                           np.linspace(0,2,width)):
                expected = [node.calc_z_scale([Vector(v) for v in face],
                                             src_lens=source) for face in corners]
                np.testing.assert_allclose(auto_z_scale_batch(corners, source), expected,
                                           rtol=5e-7, atol=1e-8)

    def test_indexed_auto_z_scale_matches_previous_route(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        inputs = {'Vertices Recipient': [[(0,0,0),(2,0,.2),(2,1,.4),(0,1,-.2),
                                          (3,0,.7),(3,2,-.1)]],
                  'Polygons Recipient': [[[1,4,2],[0,1,2,3],[4,5,2]]],
                  'Vertices Donor': [[(x,y,z+.1*i) for i,(x,y,z) in enumerate(DONOR)]],
                  'Normal Mode': [[1,0,1]], 'Z_Offset': [[.4,-.2]],
                  'W_Coef': [[.8,1.3,.8]], 'PolyRotation': [[1,2,0]],
                  'Z_Rotation': [[.1,.2,.1]], 'Z_Coef': [[.5,2.,1.]]}
        for dense in (False,True):
            settings = dict(implementation='NumPy', output_numpy=True, join=True,
                            experimental_dense_recipient=dense, z_scale='AUTO')
            with patch.object(module, 'INDEXED_PATCH_MIN_FACES', 1000000):
                expected = self.run_node(inputs, **settings)
            with patch.object(module, 'INDEXED_PATCH_MIN_FACES', 1):
                with patch.object(module.SvAdaptivePolygonsNodeMk3, 'calc_z_scale',
                                  side_effect=AssertionError('unexpected scalar scale')):
                    actual = self.run_node(inputs, **settings)
            np.testing.assert_allclose(actual['Vertices'][0],expected['Vertices'][0],
                                       atol=2e-6,rtol=5e-7)
            for name in OUTPUTS[1:]:
                self.assertEqual(actual[name],expected[name])

    def test_dense_convex_ngon_transform_parity(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        inputs = {'Vertices Recipient': [[(0,0,0),(2,0,0),(3,1,0),(1,2,0),(0,1,0),(1,-1,.4)]],
                  'Polygons Recipient': [[[0,1,2,3,4],[1,0,5]]],
                  'Vertices Donor': [[(x,y,z+.1*i) for i,(x,y,z) in enumerate(DONOR)]],
                  'Normal Mode': [[1,0]], 'Z_Offset': [[.4]], 'PolyRotation': [[1,2]]}
        for mode in (2,3,4,5,6,9,10,11):
            inputs['PolyMask'] = [[mode]]
            settings = dict(implementation='NumPy', output_numpy=True, join=True,
                            mask_mode='TRANSFORM')
            expected = self.run_node(inputs, **settings)
            with patch.object(module, 'bmesh_from_pydata',
                              side_effect=AssertionError('unexpected BMesh')):
                actual = self.run_node(inputs, experimental_dense_recipient=True, **settings)
            np.testing.assert_allclose(actual['Vertices'][0],expected['Vertices'][0],
                                       atol=1e-5,rtol=0)
            for name in OUTPUTS[1:]:
                self.assertEqual(actual[name],expected[name])

    def test_new_properties_round_trip(self):
        from sverchok.utils.sv_json_export import JSONExporter
        from sverchok.utils.sv_json_import import JSONImporter
        node = self.tree.nodes.new('SvAdaptivePolygonsNodeMk3')
        self.assertEqual(node.implementation, 'Auto')
        self.assertFalse(node.output_numpy)
        self.assertFalse(node.output_numpy_topology)
        self.assertFalse(node.experimental_dense_recipient)
        self.assertEqual(node.weld_backend, 'BMESH')
        node.weld_backend = 'GRID'
        node.implementation = 'NumbaParallel'
        node.output_numpy = True
        node.output_numpy_topology = True
        node.experimental_dense_recipient = True
        node.z_scale = 'AUTO'
        data = JSONExporter.get_tree_structure(self.tree)
        self.tree.nodes.clear()
        importer = JSONImporter(data)
        importer.import_into_tree(self.tree)
        self.assertFalse(importer.has_fails, importer.fail_massage)
        restored = next(n for n in self.tree.nodes if n.bl_idname == 'SvAdaptivePolygonsNodeMk3')
        self.assertEqual(restored.implementation, 'NumbaParallel')
        self.assertTrue(restored.output_numpy)
        self.assertTrue(restored.output_numpy_topology)
        self.assertTrue(restored.experimental_dense_recipient)
        self.assertEqual(restored.weld_backend, 'GRID')
        self.assertEqual(restored.z_scale, 'AUTO')

    def test_numpy_outputs_feed_merge_by_distance(self):
        # Use the same socket data transfer as the tree update system.
        from sverchok.core.update_system import prepare_input_data
        names = ('Vertices','Edges','Polygons')
        outputs = []
        for dense in (False, True):
            self.tree.nodes.clear()
            self.run_node(join=True, output_numpy=dense, output_numpy_topology=dense)
            source = next(n for n in self.tree.nodes if n.bl_idname == 'SvAdaptivePolygonsNodeMk3')
            target = self.tree.nodes.new('SvMergeByDistanceNumpyNode')
            target.neighbor_backend = 'GRID_PY'
            for name in names:
                self.tree.links.new(source.outputs[name], target.inputs[name])
                sink = self.tree.nodes.new('NodeReroute')
                self.tree.links.new(target.outputs[name], sink.inputs[0])
            prepare_input_data([source.outputs[name] for name in names],
                               [target.inputs[name] for name in names])
            target.process()
            outputs.append({name: target.outputs[name].sv_get(deepcopy=False) for name in names})
        for name in names:
            self.assertEqual(len(outputs[0][name]),len(outputs[1][name]))
            for a,b in zip(outputs[0][name],outputs[1][name]):
                np.testing.assert_array_equal(a,b)


    def test_grid_weld_matches_standalone_kernel(self):
        from unittest.mock import patch
        from sverchok.nodes.modifier_make import adaptive_polygons_mk3 as module
        from sverchok.utils.mesh.merge_numpy import merge_by_distance
        # Two adjacent planar recipient quads share the donor boundary.
        # Distinct face payloads and origins must follow retained elements.
        inputs = {
            'Vertices Recipient': [[(0,0,0),(1,0,0),(2,0,0),(0,1,0),(1,1,0),(2,1,0)]],
            'Polygons Recipient': [[[0,1,4,3],[1,2,5,4]]],
            'Vertices Donor': [DONOR, DONOR],
            'FaceData Donor': [[{'label': 'left'}], [{'label': 'right'}]],
        }
        settings = dict(join=True, matching_mode='PERFACE', normal_mode='FACE',
                        threshold=1e-4)
        source = self.run_node(inputs, output_numpy=True,
                               output_numpy_topology=True, **settings)
        reference = merge_by_distance(
            source['Vertices'][0], source['Polygons'][0], 1e-4,
            edges=source['Edges'][0], face_data=source['FaceData'][0],
            vert_data=source['VertRecptIdx'][0], edge_data=source['EdgeRecptIdx'][0],
            backend='AUTO', reference_version='4.3' if bpy.app.version[:2] == (4,3) else '5.1',
            output_numpy=True, output_mesh_data=True, output_doubles=False, output_mask=False)
        self.assertLess(len(reference[0]), len(source['Vertices'][0]))
        self.assertEqual(len(reference[0]), 6)
        for arrays in (False, True):
            with patch.object(module, 'remove_doubles',
                              side_effect=AssertionError('unexpected BMesh weld')):
                actual = self.run_node(inputs, remove_doubles=True, weld_backend='GRID',
                                       output_numpy=arrays, output_numpy_topology=arrays,
                                       **settings)
            np.testing.assert_array_equal(actual['Vertices'][0], reference[0])
            np.testing.assert_array_equal(actual['Edges'][0], reference[1])
            np.testing.assert_array_equal(actual['Polygons'][0], reference[2].to_list())
            self.assertEqual(actual['FaceData'][0], reference[3])
            self.assertEqual(actual['VertRecptIdx'][0], reference[6])
            self.assertEqual(actual['EdgeRecptIdx'][0], reference[7])
            self.assertEqual(actual['FaceRecptIdx'][0],
                             [source['FaceRecptIdx'][0][origin[0]]
                              for origin in reference[10]])
            for name in ('Vertices','Edges','Polygons'):
                self.assertEqual(isinstance(actual[name][0], np.ndarray), arrays)

    def test_grid_weld_geometry_only_skips_provenance(self):
        from unittest.mock import patch
        from sverchok.utils.mesh import merge_numpy
        names = ('Vertices','Edges','Polygons')
        with patch.object(merge_numpy, 'merge_by_distance',
                          wraps=merge_numpy.merge_by_distance) as weld:
            result = self.run_node(join=True, remove_doubles=True, weld_backend='GRID',
                                   output_names=names)
            self.assertEqual(weld.call_count, 1)
            call = weld.call_args
            self.assertFalse(call.kwargs['output_mesh_data'])
            self.assertFalse(call.kwargs['output_face_data'])
            self.assertIsInstance(call.args[0], np.ndarray)
            self.assertIsInstance(call.args[1], np.ndarray)
            self.assertIsInstance(call.kwargs['edges'], np.ndarray)
        self.assertGreater(len(result['Vertices'][0]), 0)

    def test_grid_weld_implicit_edge_provenance(self):
        result = self.run_node({'Edges Donor': [[]]},
                               join=True, remove_doubles=True, weld_backend='GRID')
        self.assertGreater(len(result['Edges'][0]), 0)
        self.assertEqual(result['EdgeRecptIdx'][0], [None] * len(result['Edges'][0]))
        self.assertEqual(len(result['FaceData'][0]), len(result['Polygons'][0]))
        self.assertEqual(len(result['FaceRecptIdx'][0]), len(result['Polygons'][0]))

    def test_grid_weld_skip_and_separate_do_not_call_kernel(self):
        from unittest.mock import patch
        from sverchok.utils.mesh import merge_numpy
        with patch.object(merge_numpy, 'merge_by_distance',
                          side_effect=AssertionError('unexpected GRID weld')):
            result = self.run_node({'PolyMask': [[0]]}, join=True,
                                   remove_doubles=True, weld_backend='GRID')
            self.assertEqual(result['Vertices'], [[]])
            result = self.run_node(join=False, remove_doubles=True, weld_backend='GRID')
            self.assertEqual(len(result['Vertices']), len(FACES))

    def test_grid_weld_keeps_multiple_recipient_objects_separate(self):
        result = self.run_node({'Vertices Recipient': [RECIPIENT, RECIPIENT]},
                               join=True, remove_doubles=True, weld_backend='GRID',
                               output_numpy=True, output_numpy_topology=True)
        self.assertEqual(len(result['Vertices']), 2)
        for name in OUTPUTS:
            if isinstance(result[name][0], np.ndarray):
                np.testing.assert_array_equal(result[name][0], result[name][1])
            else:
                self.assertEqual(result[name][0], result[name][1])


    def test_grid_weld_vertices_only_skips_topology(self):
        from unittest.mock import patch
        from sverchok.utils.mesh import merge_numpy
        with patch.object(merge_numpy, 'merge_by_distance',
                          wraps=merge_numpy.merge_by_distance) as weld:
            result = self.run_node(join=True, remove_doubles=True, weld_backend='GRID',
                                   output_names=('Vertices',))
            self.assertEqual(weld.call_count, 1)
            call = weld.call_args
            self.assertFalse(call.kwargs['output_edges'])
            self.assertFalse(call.kwargs['output_polygons'])
            self.assertEqual(len(call.args[1]), 0)
            self.assertEqual(len(call.kwargs['edges']), 0)
        self.assertGreater(len(result['Vertices'][0]), 0)

    def test_grid_weld_bmesh_geometric_parity_on_planar_boundary(self):
        inputs = {
            'Vertices Recipient': [[(0,0,0),(1,0,0),(2,0,0),(0,1,0),(1,1,0),(2,1,0)]],
            'Polygons Recipient': [[[0,1,4,3],[1,2,5,4]]],
        }
        def canonical(result):
            vertices = [tuple(round(float(x),6) for x in v)
                        for v in result['Vertices'][0]]
            return (sorted(vertices),
                    sorted(tuple(sorted(vertices[i] for i in e))
                           for e in result['Edges'][0]),
                    sorted(tuple(sorted(vertices[i] for i in f))
                           for f in result['Polygons'][0]))
        settings = dict(join=True, remove_doubles=True, normal_mode='FACE')
        expected = self.run_node(inputs, weld_backend='BMESH', **settings)
        actual = self.run_node(inputs, weld_backend='GRID', **settings)
        self.assertEqual(canonical(actual),canonical(expected))
        self.assertEqual(len(actual['Vertices'][0]),6)
