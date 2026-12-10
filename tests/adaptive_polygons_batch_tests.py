# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for packed Adaptive Polygons patch groups."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'utils' / 'mesh'))
from adaptive_polygons import map_patch, triangle_weights, quad_weights
from adaptive_polygons_batch import patch_offsets, map_patch_batch


class AdaptivePolygonsBatchTests(unittest.TestCase):
    def test_patch_offsets_preserve_order_and_empty_patches(self):
        np.testing.assert_array_equal(patch_offsets([4,0,3,7]), [0,4,4,7,14])
        np.testing.assert_array_equal(patch_offsets([]), [0])

    def test_batch_matches_individual_patches(self):
        rng = np.random.default_rng(42)
        donor = rng.normal(size=(11,3))
        src = [[0,0,0],[1,0,0],[0,1,0]]
        for weights in (triangle_weights(donor, src), quad_weights(donor)):
            count = 13
            corners = rng.normal(size=(count, weights.shape[1],3))
            normals = rng.normal(size=corners.shape)
            face_normals = rng.normal(size=(count,3))
            scales = rng.uniform(0,2,count)
            offsets = rng.uniform(-1,1,count)
            for mode in ('face', 'linear', 'unit'):
                with self.subTest(sides=weights.shape[1], mode=mode):
                    mapped = None if mode == 'face' else normals
                    expected = np.array([
                        map_patch(weights, corners[i], donor[:,2]*scales[i]+offsets[i],
                                  None if mapped is None else mapped[i],
                                  face_normals[i], mode == 'unit')
                        for i in range(count)])
                    for budget in (1, 10000000):
                        actual = map_patch_batch(weights, corners, donor[:,2],
                                                 scales, offsets, mapped, face_normals,
                                                 mode == 'unit', temporary_budget=budget)
                        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_caller_owned_buffer_is_reused(self):
        weights = np.array([[1.,0,0]])
        corners = np.arange(18,dtype=float).reshape(2,3,3)
        output = np.empty((2,1,3))
        actual = map_patch_batch(weights, corners, [0.],
                                 face_normals=np.zeros((2,3)), out=output)
        self.assertIs(actual, output)
        np.testing.assert_allclose(actual[:,0], corners[:,0])

    def test_empty_batch(self):
        out = map_patch_batch(np.eye(3), np.empty((0,3,3)), [0,0,0],
                              face_normals=np.empty((0,3)))
        self.assertEqual(out.shape, (0,3,3))

    def test_zero_normals(self):
        weights = np.array([[1.,0,0]])
        corners = np.zeros((2,3,3))
        result = map_patch_batch(weights, corners, [5.], normals=corners,
                                 unit_normals=True)
        np.testing.assert_array_equal(result, np.zeros((2,1,3)))
