# SPDX-License-Identifier: GPL-3.0-or-later
import sys
import unittest
import numpy as np
if 'bpy' in sys.modules:
    from sverchok.utils.modules.area_scanfill import sweep_triangles, sweep_area
    from sverchok.utils.modules.area_kernel import areas_from_polygons
else:
    from area_scanfill import sweep_triangles, sweep_area
    from area_kernel import areas_from_polygons


class SweepTests(unittest.TestCase):
    def test_simple_planar_contours(self):
        for n in (5,8,12,24):
            theta=np.arange(n)*2*np.pi/n
            for radius in (np.ones(n),np.where(np.arange(n)%2,.45,1.)):
                v=np.column_stack((radius*np.cos(theta),radius*np.sin(theta),np.zeros(n)))
                self.assertEqual(len(sweep_triangles(v)),n-2)
                self.assertAlmostEqual(sweep_area(v),areas_from_polygons(v,[list(range(n))])[0],places=6)

    def test_degenerate_rejected(self):
        with self.assertRaises(ValueError):
            sweep_triangles(np.zeros((5,3)))
