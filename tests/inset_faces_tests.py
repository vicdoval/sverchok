import numpy as np

from sverchok.utils.testing import SverchokTestCase
from sverchok.utils.mesh.inset_faces import inset_special_np


class InsetFacesTests(SverchokTestCase):
    def test_quad_fans(self):
        vertices = [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
                    [3, 0, 0], [5, 0, 0], [5, 2, 0], [3, 2, 0]]
        # Keep each polygon as one object for the variable-polygon path.
        faces = np.empty(2, dtype=object)
        faces[:] = [[0, 1, 2, 3], [4, 5, 6, 7]]
        triangles = [[0, 1, 8], [1, 2, 8], [2, 3, 8], [3, 0, 8],
                     [4, 5, 9], [5, 6, 9], [6, 7, 9], [7, 4, 9]]
        for distances, centers in [([0], [[1, 1, 0], [4, 1, 0]]),
                                   ([0, 0], [[1, 1, 0], [4, 1, 0]]),
                                   ([0, 2], [[1, 1, 0], [4, 1, 2]]),
                                   ([1, -2], [[1, 1, 1], [4, 1, -2]])]:
            for metadata in [False, True]:
                with self.subTest(distances=distances, metadata=metadata):
                    result = inset_special_np(
                        vertices, faces, [0], distances, [False], [True], [], [],
                        zero_mode='FAN', offset_mode='CENTER',
                        output_old_face_id=metadata, output_old_v_id=metadata,
                        output_pols_groups=metadata, output_new_verts_mask=metadata)
                    self.assert_sverchok_data_equal(result[0], vertices + centers)
                    self.assertEqual(result[1], triangles)
                    self.assertEqual(result[2], [])
                    self.assertEqual(result[3], [])
                    self.assertEqual(result[4], list(range(8)) + [0, 4] if metadata else [])
                    self.assertEqual(result[5], [[0] * 4, [1] * 4] if metadata else [])
                    self.assertEqual(result[6], [1] * 8 if metadata else [])
                    self.assertEqual(result[7], [0] * 8 + [1, 1] if metadata else [])

    def test_single_quad_fan_zero_distance(self):
        vertices = [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]]
        faces = np.empty(1, dtype=object)
        faces[:] = [[0, 1, 2, 3]]
        result = inset_special_np(
            vertices, faces, [0], [0], [False], [True], [], [],
            zero_mode='FAN', offset_mode='CENTER')
        self.assert_sverchok_data_equal(result[0], vertices + [[1, 1, 0]])
        self.assertEqual(result[1], [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        self.assertEqual(result[2:], ([], [], [], [], [], []))


    def test_numba_center_fan_parity(self):
        from sverchok.dependencies import numba
        if numba is None:
            self.skipTest("Numba unavailable")
        vertices = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 1],
                             [0, 2, 0], [-1, 1, 0]], dtype=float)
        faces = [[0, 1, 2, 3], [0, 3, 4], [0, 1, 2, 3, 4],
                 [2, 1, 0], [3, 2, 1, 0]]
        for mode in ('SKIP', 'FAN'):
            for metadata in (False, True):
                args = (vertices, faces, [.5, 0, 1.2, -.3, 0],
                        [1, -2, 0, .4, 0], [False, False, False, True, False],
                        [True, False, False, True, True], [], [])
                kwargs = dict(zero_mode=mode, output_old_face_id=metadata,
                              output_old_v_id=metadata, output_pols_groups=metadata,
                              output_new_verts_mask=metadata)
                expected = inset_special_np(*args, **kwargs)
                actual = inset_special_np(*args, use_numba=True, **kwargs)
                np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
                self.assertEqual(actual[1:], expected[1:])

    def test_numba_custom_normals_with_mask(self):
        from sverchok.dependencies import numba
        if numba is None:
            self.skipTest("Numba unavailable")
        vertices = [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]]
        faces = [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
        result = inset_special_np(
            vertices, faces, [1, 1, 0], [1], [True, False, False],
            [True], [[0, 0, 9], [0, 0, 2], [0, 0, 3]], [],
            zero_mode='FAN', use_numba=True)
        np.testing.assert_allclose(result[0][3:6],
                                   [[0, 0, 2], [2, 0, 2], [0, 2, 2]])
        np.testing.assert_allclose(result[0][6], [2/3, 2/3, 3])


    def test_packed_input_formats_and_empty_selection(self):
        from sverchok.dependencies import numba
        if numba is None:
            self.skipTest("Numba unavailable")
        vertices = np.array([[0., 0., 0.], [1., 0., 0.],
                             [1., 1., 0.], [0., 1., 0.]])
        faces = [[0, 1, 2, 3], [3, 2, 1, 0]]
        for data in (faces, np.array(faces), np.array(faces, dtype=object)):
            for rates, ignores in (([0], [False]), ([1], [True]),
                                   ([0, .5], [False]), ([.5], [False, True])):
                for mode in ('SKIP', 'FAN'):
                    args = (vertices, data, rates, [.3], ignores, [True], [], [])
                    kw = dict(zero_mode=mode, output_old_face_id=True,
                              output_old_v_id=True, output_pols_groups=True,
                              output_new_verts_mask=True)
                    expected = inset_special_np(*args, **kw)
                    actual = inset_special_np(*args, use_numba=True, **kw)
                    if expected is None:
                        self.assertIsNone(actual)
                    else:
                        np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
                        self.assertEqual(actual[1:], expected[1:])


    def test_numba_sides_parity(self):
        from sverchok.dependencies import numba
        if numba is None:
            self.skipTest("Numba unavailable")
        vertices = np.array([[0., 0., 0.], [3., 0., 0.], [3., 3., 0.],
                             [1.5, 1., 0.], [0., 3., 0.], [1., -1., .2]])
        faces = [[0, 1, 2, 3, 4], [0, 5, 1], [4, 3, 2, 1]]
        for concave in (False, True):
            for proportional in (False, True):
                for normals in ([], [[0., 0., 1.]]):
                    args = (vertices, faces, [.2, 0., -.1], [.3, 0., -.2],
                            [False], [True, False, True], normals, [])
                    kw = dict(offset_mode='SIDES', concave_support=concave,
                              proportional=proportional, output_old_face_id=True,
                              output_old_v_id=True, output_pols_groups=True,
                              output_new_verts_mask=True)
                    # Explicit normals are repeated to avoid the legacy mixed-arity
                    # normal-indexing issue; no masks here.
                    if normals:
                        # Compare against a homogeneous one-face reference instead.
                        args = (vertices, faces[:1], [.2], [.3], [False],
                                [True], normals, [])
                    expected = inset_special_np(*args, **kw)
                    actual = inset_special_np(*args, use_numba=True, **kw)
                    np.testing.assert_allclose(actual[0], expected[0], atol=1e-10)
                    self.assertEqual(actual[1:], expected[1:])


    def test_numba_matrix_parity(self):
        from sverchok.dependencies import numba
        if numba is None:
            self.skipTest("Numba unavailable")
        vertices = np.array([[0., 0., 0.], [2., 0., 0.], [2., 2., 0.],
                             [0., 2., 0.], [0., 1., 2.]])
        faces = [[0, 1, 2, 3], [3, 2, 1, 0], [0, 1, 4], [0, 0, 0]]
        mat = np.array([[.6, .2, .1, .3], [-.1, .8, .2, -.4],
                        [0., .1, 1.2, .7], [0., 0., 0., 1.]])
        for masks in ([False], [True, False, False, False]):
            for matrices in ([mat], [np.eye(4), mat], [mat, np.eye(4), mat, mat]):
                args = (vertices, faces, [0.], [0.], masks,
                        [True, False, True, True], [], matrices)
                kw = dict(offset_mode='MATRIX', output_old_face_id=True,
                          output_old_v_id=True, output_pols_groups=True,
                          output_new_verts_mask=True)
                expected = inset_special_np(*args, **kw)
                actual = inset_special_np(*args, use_numba=True, **kw)
                np.testing.assert_allclose(actual[0], expected[0], atol=1e-10)
                self.assertEqual(actual[1:], expected[1:])


    def test_numpy_vertex_output(self):
        vertices = np.array([[0., 0., 0.], [2., 0., 0.], [2., 2., 0.],
                             [0., 2., 0.], [0., 1., 2.]])
        faces = [[0, 1, 2, 3], [0, 1, 4], [3, 2, 1, 0]]
        for mode in ('CENTER', 'SIDES', 'MATRIX'):
            for backend in (False, True):
                args = (vertices, faces, [.6, 0., .4], [.2], [False],
                        [True, False, True], [], [np.eye(4)])
                kw = dict(offset_mode=mode, zero_mode='FAN',
                          output_old_face_id=True, output_old_v_id=True,
                          output_pols_groups=True, output_new_verts_mask=True,
                          use_numba=backend)
                expected = inset_special_np(*args, **kw)
                actual = inset_special_np(*args, output_numpy_vertices=True, **kw)
                self.assertIsInstance(actual[0], np.ndarray)
                self.assertTrue(actual[0].flags.c_contiguous)
                self.assertFalse(np.shares_memory(actual[0], vertices))
                np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
                self.assertEqual(actual[1:], expected[1:])


    def test_numba_parallel_parity(self):
        from sverchok.dependencies import numba
        if numba is None:
            self.skipTest("Numba unavailable")
        vertices = np.array([[0., 0., 0.], [2., 0., 0.], [2., 2., .2],
                             [0., 2., 0.], [0., 1., 2.]])
        faces = [[0, 1, 2, 3], [0, 1, 4], [3, 2, 1, 0],
                 [0, 3, 4], [0, 1, 2, 3, 4]] * 200
        args = (vertices, faces, [.6, 0., .4, -.1, .2]*200, [.2, -.3],
                [False, True, False, False, False]*200,
                [True, False, True], [], [np.eye(4)])
        previous = numba.get_num_threads()
        try:
            for threads in (1, min(4, numba.config.NUMBA_NUM_THREADS)):
                numba.set_num_threads(threads)
                for mode in ('CENTER', 'SIDES', 'MATRIX'):
                    for metadata in (False, True):
                        kw = dict(offset_mode=mode, zero_mode='FAN',
                                  concave_support=True, proportional=True,
                                  output_old_face_id=metadata, output_old_v_id=metadata,
                                  output_pols_groups=metadata, output_new_verts_mask=metadata,
                                  output_numpy_vertices=True)
                        expected = inset_special_np(*args, use_numba=True, **kw)
                        actual = inset_special_np(*args, use_numba='parallel', **kw)
                        np.testing.assert_array_equal(actual[0], expected[0])
                        self.assertEqual(actual[1:], expected[1:])
        finally:
            numba.set_num_threads(previous)


    def test_auto_selection_and_fallback(self):
        from unittest.mock import patch
        from sverchok.utils.mesh.inset_faces import select_inset_backend
        self.assertIs(select_inset_backend(100000, 4, False), False)
        self.assertIs(select_inset_backend(100000, 1), True)
        self.assertIs(select_inset_backend(19999, 4), True)
        self.assertEqual(select_inset_backend(20000, 4), 'parallel')
        self.assertIs(select_inset_backend(20000, 8), True)
        args = ([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                [[0, 1, 2]], [.5], [.1], [False], [True], [], [])
        expected = inset_special_np(*args)
        with patch('sverchok.dependencies.numba', None):
            self.assertEqual(inset_special_np(*args, use_numba='auto'), expected)
        actual = inset_special_np(*args, use_numba='auto')
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
        self.assertEqual(actual[1:], expected[1:])

    def test_dense_polygon_outputs(self):
        vertices = np.array([[0., 0., 0.], [2., 0., 0.], [2., 2., .2],
                             [0., 2., 0.], [0., 1., 2.]])
        for faces in (np.array([[0, 1, 2, 3], [3, 2, 1, 0]]),
                      [[0, 1, 2, 3], [0, 1, 4]]):
            for rates, zero_mode, ignores, inners in (
                ([.5], 'SKIP', [False], [True]),
                ([0.], 'FAN', [False], [True]),
                ([.5, 0.], 'FAN', [False], [True]),
                ([.5], 'SKIP', [False, True], [False]),
                ([0.], 'SKIP', [False], [True])):
                for backend in (False, True, 'parallel', 'auto'):
                    args = (vertices, faces, rates, [.2], ignores, inners, [], [])
                    kw = dict(use_numba=backend, zero_mode=zero_mode,
                              output_old_face_id=True, output_old_v_id=True,
                              output_pols_groups=True, output_new_verts_mask=True)
                    expected = inset_special_np(*args, **kw)
                    actual = inset_special_np(*args, output_numpy_polygons=True, **kw)
                    np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
                    for i in (1, 2, 3):
                        ref, val = expected[i], actual[i]
                        uniform = bool(ref) and all(len(p) == len(ref[0]) for p in ref)
                        if uniform:
                            self.assertIsInstance(val, np.ndarray)
                            self.assertEqual(val.dtype, np.int64)
                            self.assertTrue(val.flags.c_contiguous)
                            self.assertFalse(np.shares_memory(val, faces) if isinstance(faces, np.ndarray) else False)
                            self.assertEqual(val.tolist(), ref)
                        else:
                            self.assertIsInstance(val, list)
                            self.assertEqual(val, ref)
                    self.assertEqual(actual[4:], expected[4:])


    def test_numpy_direct_array_outputs(self):
        vertices = np.array([[0., 0., 0.], [2., 0., 0.], [2., 2., .2],
                             [0., 2., 0.], [0., 1., 2.]])
        for faces in (np.array([[0, 1, 2, 3], [3, 2, 1, 0]]),
                      [[0, 1, 2, 3], [0, 1, 4]]):
            for mode in ('CENTER', 'SIDES', 'MATRIX'):
                args = (vertices, faces, [.6, .3], [.2], [False],
                        [True], [], [np.eye(4)])
                kw = dict(offset_mode=mode, output_old_face_id=True,
                          output_old_v_id=True, output_pols_groups=True,
                          output_new_verts_mask=True)
                expected = inset_special_np(*args, **kw)
                for v in (False, True):
                    for p in (False, True):
                        actual = inset_special_np(*args, output_numpy_vertices=v,
                                                  output_numpy_polygons=p, **kw)
                        np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
                        self.assertEqual(isinstance(actual[0], np.ndarray), v)
                        for i in (1, 2, 3):
                            value = actual[i]
                            if isinstance(value, np.ndarray):
                                self.assertTrue(p)
                                self.assertEqual(value.tolist(), expected[i])
                            else:
                                self.assertEqual(value, expected[i])
                        self.assertEqual(actual[4:], expected[4:])

    def test_numpy_custom_normals_with_mixed_masks(self):
        vertices = [[0., 0., 0.], [2., 0., 0.], [2., 2., 0.], [0., 2., 0.]]
        faces = [[0, 1, 2], [0, 1, 2, 3], [0, 2, 3], [0, 1, 3]]
        args = (vertices, faces, [.5, .5, 0., .5], [1.],
                [True, False, False, False], [True],
                [[0., 0., 9.], [0., 0., 2.], [0., 0., 3.], [0., 0., 4.]], [])
        result = inset_special_np(*args, zero_mode='FAN')
        np.testing.assert_allclose(np.asarray(result[0])[4:, 2],
                                   [4., 4., 4., 2., 2., 2., 2., 3.])
        from sverchok.dependencies import numba
        if numba is not None:
            compiled = inset_special_np(*args, zero_mode='FAN', use_numba=True)
            np.testing.assert_allclose(compiled[0], result[0], atol=1e-12)
            self.assertEqual(compiled[1:], result[1:])


    def test_numba_degenerate_geometry(self):
        from sverchok.dependencies import numba
        if numba is None:
            self.skipTest("Numba unavailable")
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.],
                             [2., 1., 0.], [0., 1., 0.]])
        faces = [[0, 1, 2, 3, 4], [0, 0, 3, 4], [0, 1, 2], [0, 0, 0]]
        for mode in ('CENTER', 'SIDES', 'MATRIX'):
            for concave in (False, True):
                args = (vertices, faces, [.2, 0., -.1, .3], [.2],
                        [False], [True], [], [np.eye(4)])
                kw = dict(offset_mode=mode, zero_mode='FAN',
                          concave_support=concave, output_old_face_id=True,
                          output_old_v_id=True, output_pols_groups=True,
                          output_new_verts_mask=True)
                # Degenerate Sides inputs can produce NaN in the legacy
                # algorithm. Preserve the behavior rather than silently
                # changing the geometric construction.
                with np.errstate(divide='ignore', invalid='ignore'):
                    expected = inset_special_np(*args, **kw)
                    for backend in (True, 'parallel'):
                        actual = inset_special_np(*args, use_numba=backend, **kw)
                        np.testing.assert_allclose(actual[0], expected[0],
                                                   atol=1e-10, equal_nan=True)
                        self.assertEqual(actual[1:], expected[1:])

    def test_numba_invalid_buffers(self):
        from sverchok.dependencies import numba
        if numba is None:
            self.skipTest("Numba unavailable")
        from sverchok.utils.mesh.inset_faces_numba import inset_center_packed
        verts = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        args = [verts, [[0, 1, 2]], np.array([.5]), np.array([0.]),
                np.array([False]), np.array([True]), np.empty((0, 3)),
                'SKIP', False, False, False, False]
        for pos, invalid in ((0, verts[:, :2]), (2, np.empty(0)),
                             (3, np.empty(0)), (4, np.empty(0, dtype=bool)),
                             (5, np.empty(0, dtype=bool)), (6, np.ones((1, 2)))):
            bad = args.copy()
            bad[pos] = invalid
            with self.assertRaises(ValueError):
                inset_center_packed(*bad)
        with self.assertRaises(ValueError):
            inset_center_packed(*args, matrices=np.zeros((1, 3, 3)))
        for face in ([0, 1, 3], [0, 1, -4]):
            bad = args.copy()
            bad[1] = [face]
            with self.assertRaises(IndexError):
                inset_center_packed(*bad)
