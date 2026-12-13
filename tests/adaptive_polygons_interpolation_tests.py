# SPDX-License-Identifier: GPL-3.0-or-later
"""Numerical regressions for the portable Adaptive Polygons kernels."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'utils' / 'mesh'))
from adaptive_polygons import triangle_weights, quad_weights, map_patch


class AdaptivePolygonsInterpolationTests(unittest.TestCase):
    def test_triangle_affine_mapping_and_extrapolation(self):
        src = np.array([[0,0,0], [2,0,0], [0,2,0]], dtype=float)
        donor = np.array([[0,0,4], [1,1,7], [3,0,-1]], dtype=float)
        weights = triangle_weights(donor, src)
        np.testing.assert_allclose(weights, [[1,0,0], [0,.5,.5], [-.5,1.5,0]])
        dst = np.array([[1,2,3], [3,2,4], [1,6,5]])
        actual = map_patch(weights, dst, [0,0,0], face_normal=[0,0,1])
        np.testing.assert_allclose(actual, [[1,2,3], [2,4,4.5], [4,2,4.5]])

    def test_triangle_equal_normals_are_finite(self):
        src = [[0,0,0], [1,0,0], [0,1,0]]
        weights = triangle_weights([[.2,.3,0]], src)
        actual = map_patch(weights, src, [2], normals=[[0,0,1]]*3,
                           unit_normals=True)
        np.testing.assert_allclose(actual, [[.2,.3,2]])

    def test_triangle_coincident_destination_corners(self):
        weights = triangle_weights([[.2,.3,0]], [[0,0,0],[1,0,0],[0,1,0]])
        actual = map_patch(weights, [[2,3,4]]*3, [0], face_normal=[0,0,1])
        np.testing.assert_allclose(actual, [[2,3,4]])

    def test_zero_interpolated_normal(self):
        weights = np.array([[.5,.5,0]])
        actual = map_patch(weights, [[0,0,0],[2,0,0],[0,2,0]], [10],
                           normals=[[1,0,0],[-1,0,0],[0,0,1]], unit_normals=True)
        np.testing.assert_allclose(actual, [[1,0,0]])

    def test_quad_corner_order_and_center(self):
        points = [[-.5,-.5,0], [.5,-.5,0], [.5,.5,0], [-.5,.5,0], [0,0,1]]
        weights = quad_weights(points)
        np.testing.assert_allclose(weights[:4], np.eye(4))
        np.testing.assert_allclose(weights[4], [.25]*4)
        corners = [[0,0,0],[2,0,0],[2,2,4],[0,2,0]]
        actual = map_patch(weights, corners, [0,0,0,0,2], face_normal=[0,0,1])
        np.testing.assert_allclose(actual[:4], corners)
        np.testing.assert_allclose(actual[4], [1,1,3])

    def test_axes_and_width(self):
        src = np.array([[0,0,0],[0,2,0],[0,0,2]], dtype=float)
        np.testing.assert_allclose(triangle_weights([[4,.5,.5]], src, (1,2), 2),
                                   [[0,.5,.5]])
        np.testing.assert_allclose(quad_weights([[.25,99,-.25]], (0,2), 2),
                                   [[0,1,0,0]])

    def test_degenerate_source_reports_error(self):
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            triangle_weights([[0,0,0]], [[0,0,0],[1,0,0],[2,0,0]])

    def test_random_quad_matches_sequential_bilinear_mapping(self):
        rng = np.random.default_rng(42)
        points = rng.uniform(-.7,.7,(200,3))
        corners = rng.normal(size=(4,3))
        normals = rng.normal(size=(4,3))
        width = 1.4
        u, v = (points[:,:2]*width+.5).T
        u, v = u[:,None], v[:,None]
        def lerp(data):
            return ((1-u)*data[0]+u*data[1])*(1-v)+((1-u)*data[3]+u*data[2])*v
        heights = points[:,2]
        actual = map_patch(quad_weights(points, width=width), corners,
                           heights, normals=normals)
        np.testing.assert_allclose(actual, lerp(corners)+lerp(normals)*heights[:,None],
                                   atol=1e-12)

if __name__ == '__main__':
    unittest.main()
