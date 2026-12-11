# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional compiled patch mapping regressions."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'utils' / 'mesh'))
from adaptive_polygons import triangle_weights, quad_weights
from adaptive_polygons_batch import map_patch_batch

try:
    from adaptive_polygons_numba import map_patch_batch_numba
except ImportError:
    map_patch_batch_numba = None


@unittest.skipIf(map_patch_batch_numba is None, 'Numba not installed')
class AdaptivePolygonsNumbaTests(unittest.TestCase):
    def test_compiled_backends_match_numpy(self):
        rng = np.random.default_rng(42)
        donor = rng.normal(size=(17,3))
        for weights in (triangle_weights(donor, [[0,0,0],[1,0,0],[0,1,0]]),
                        quad_weights(donor)):
            corners = rng.normal(size=(19,weights.shape[1],3))
            normals = rng.normal(size=corners.shape)
            normals[0] = 0
            face_normals = rng.normal(size=(19,3))
            scales = rng.uniform(-1,2,19)
            offsets = rng.uniform(-1,1,19)
            for mode in ('FACE','LINEAR','UNIT'):
                mapped = None if mode == 'FACE' else normals
                expected = map_patch_batch(weights,corners,donor[:,2],scales,
                                           offsets,mapped,face_normals,mode=='UNIT')
                for parallel in (False, True):
                    with self.subTest(sides=weights.shape[1], mode=mode, parallel=parallel):
                        out = np.empty_like(expected)
                        actual = map_patch_batch_numba(weights,corners,donor[:,2],scales,
                                                       offsets,mapped,face_normals,
                                                       mode=='UNIT',out=out,parallel=parallel)
                        self.assertIs(actual,out)
                        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)

    def test_standalone_import_does_not_write_production_cache(self):
        import adaptive_polygons_numba as portable
        self.assertFalse(portable._CACHE)

    def test_empty_batch(self):
        out = map_patch_batch_numba(np.eye(3),np.empty((0,3,3)),[0,0,0],
                                   face_normals=np.empty((0,3)))
        self.assertEqual(out.shape,(0,3,3))
