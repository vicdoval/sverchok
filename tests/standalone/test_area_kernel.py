# SPDX-License-Identifier: GPL-3.0-or-later
"""Run: PYTHONPATH=utils/modules python -m unittest discover -s tests/standalone."""
import sys
import unittest
from unittest.mock import patch

import numpy as np
import area_kernel as ak


def reference(vertices, faces):
    # Independent double-precision scalar cross product for ordinary inputs.
    from math import sqrt
    def tri(a, b, c):
        u = [float(b[i]) - float(a[i]) for i in range(3)]
        v = [float(c[i]) - float(a[i]) for i in range(3)]
        x, y, z = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2],
                   u[0]*v[1]-u[1]*v[0])
        return sqrt(x*x+y*y+z*z)/2
    result = []
    for f in faces:
        a, b, c = [vertices[i] for i in f[:3]]
        result.append(tri(a,b,c) + (tri(a,c,vertices[f[3]]) if len(f)==4 else 0))
    return result


class StandaloneAreaTests(unittest.TestCase):
    def backends(self):
        return ('numpy', 'numba', 'numba_parallel') if ak.numba_available() else ('numpy',)

    def test_import_independence(self):
        self.assertNotIn('bpy', sys.modules)
        self.assertNotIn('mathutils', sys.modules)
        self.assertNotIn('sverchok', sys.modules)

    def test_geometry_and_layouts(self):
        rng = np.random.default_rng(42)
        v = rng.normal(size=(200, 3)).astype(np.float32)
        v.setflags(write=False)
        for sides in (3, 4):
            f = rng.integers(0, len(v), size=(1000, sides), dtype=np.int32)
            f[0] = 0
            f[1, 0] = -1
            f.setflags(write=False)
            expected = reference(v, f)
            for backend in self.backends():
                for verts, faces in ((v, f), (v.tolist(), f),
                                     (v, f.tolist()), (v.tolist(), f.tolist()),
                                     (v[::-1], f[::2])):
                    want = expected if verts is v and faces is f else reference(verts, faces)
                    with self.subTest(backend=backend, sides=sides):
                        np.testing.assert_allclose(ak.dense_areas(verts, faces, backend),
                                                   want, rtol=2e-6, atol=2e-6)

    def test_fixed_diagonal_and_empty(self):
        v = [[0,0,0], [1,0,0], [1,1,1], [0,1,0]]
        for backend in self.backends():
            self.assertAlmostEqual(ak.dense_areas(v, [[0,1,2,3]], backend)[0], 2**0.5, places=6)
            self.assertEqual(ak.dense_areas([], [], backend), [])
            self.assertIsInstance(ak.dense_areas(v, [[0,1,2]], backend, True), np.ndarray)

    def test_bounds_and_unsupported(self):
        v = np.eye(3)
        for backend in self.backends():
            for invalid in ([[0,1,3]], [[-4,1,2]],
                            np.array([[0,1,2**64-1]], dtype=np.uint64)):
                with self.assertRaises(IndexError):
                    ak.dense_areas(v, invalid, backend)
        for f in ([[0,1,2], [0,1,2,0]], [[0,1,2,0,1]], [[0.,1.,2.]]):
            with self.assertRaises(ValueError):
                ak.dense_areas(v, f)

    def test_chunk_and_grouping(self):
        v = np.eye(3)
        f = np.tile([[0,1,2]], (65537,1))
        expected = reference(v, f[:1])[0]
        for backend in self.backends():
            np.testing.assert_allclose(ak.dense_areas(v, f, backend, True),
                                       expected, rtol=2e-6)
        self.assertEqual(ak.group_areas([1.,2.,3.,100.], [2,None,2]),
                         ([2.,4.], [None,2]))
        self.assertEqual(ak.group_areas([], [1]), ([], []))

    def test_mixed_dispatch(self):
        v = np.eye(3)
        f = [[0, 1, 2]] * 64
        self.assertIsNotNone(ak.prepare_auto_dense(v, f))
        self.assertIsNone(ak.prepare_auto_dense(v.tolist(), f))
        self.assertIsNone(ak.prepare_auto_dense(v, f[:63]))
        self.assertIsNone(ak.prepare_auto_dense(v, f + [[0, 1, 2, 0]]))
        np.testing.assert_allclose(ak.dense_areas(v, f, 'auto'), reference(v, f))

    def test_cold_and_warm_auto(self):
        v = np.eye(3, dtype=np.float32)
        f = np.tile([[0, 1, 2]], (4096, 1))
        expected = ak.numpy_dense(v, f)
        with patch.object(ak, '_dispatchers', None), patch.object(ak, '_auto_work', 0), \
                patch.object(ak, '_auto_disabled', False), patch.object(ak, 'COLD_WORK', 8192):
            with patch.object(ak, '_load_dispatchers', side_effect=AssertionError('cold import')):
                np.testing.assert_allclose(ak.auto_dense(v, f), expected)
            if ak.numba_available():
                with patch.object(ak, 'numba_available', return_value=True):
                    np.testing.assert_allclose(ak.auto_dense(v, f), expected)
                    self.assertIsNotNone(ak._dispatchers)
                    self.assertTrue(any(fn.signatures for fn in ak._dispatchers))
                    np.testing.assert_allclose(ak.auto_dense(v, f), expected)
            else:
                np.testing.assert_allclose(ak.auto_dense(v, f), expected)
                self.assertTrue(ak._auto_disabled)

    def test_auto_fallback_after_optional_failure(self):
        v = np.eye(3, dtype=np.float32)
        f = np.tile([[0, 1, 2]], (64, 1))
        with patch.object(ak, '_dispatchers', None), patch.object(ak, '_auto_work', 0), \
                patch.object(ak, '_auto_disabled', False), patch.object(ak, 'COLD_WORK', 64), \
                patch.object(ak, 'numba_available', return_value=True), \
                patch.object(ak, '_load_dispatchers', side_effect=RuntimeError('JIT failure')):
            with self.assertWarns(RuntimeWarning):
                np.testing.assert_allclose(ak.auto_dense(v, f), ak.numpy_dense(v, f))
            self.assertTrue(ak._auto_disabled)

    def test_no_numba(self):
        with patch.object(ak, 'numba_available', return_value=False):
            self.assertEqual(ak.dense_areas(np.eye(3), [[0,1,2]], 'auto'),
                             ak.dense_areas(np.eye(3), [[0,1,2]], 'numpy'))
            with self.assertRaises(RuntimeError):
                ak.dense_areas(np.eye(3), [[0,1,2]], 'numba')
