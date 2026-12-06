# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional JIT experiment: exact differential tests, including fallback."""
import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
from test_mesh_bisect_batch_fastpath import cube_grid, equal_result
from test_mesh_bisect_fill_fast import prisms
import mesh_bisect_numpy as core

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import bisect_numba_experiment as jit


@unittest.skipUnless(HAS_NUMBA, 'Numba is an optional CI experiment')
class TestNumbaBisect(unittest.TestCase):
    def compare(self, v, f, point, normal, **kw):
        expected = core.bisect_mesh(v, f, point, normal, **kw)
        with patch.object(core, '_batch_clip_faces', jit.numba_batch_clip):
            actual = core.bisect_mesh(v, f, point, normal, **kw)
        equal_result(self, expected, actual)

    def test_strict_prisms_all_modes(self):
        for count in (8, 32, 128, 512):
            for width in (4, 8):
                v,f = prisms(count,(width,))
                for ci,co,fill in ((False,False,False),(True,False,False),
                                   (False,True,False),(True,False,True),
                                   (False,True,True),(True,True,False)):
                    self.compare(v,f,(0,0,.13),(0,0,1),
                                 clear_inner=ci,clear_outer=co,fill=fill)

    def test_triangles_shuffled_and_reversed(self):
        rng = np.random.default_rng(42)
        v = rng.normal(size=(1024,3))
        f = [rng.choice(len(v),3,replace=False).tolist() for _ in range(1024)]
        for _ in range(8):
            rng.shuffle(f)
            n = rng.normal(size=3)
            for ci,co in ((False,False),(True,False),(False,True)):
                self.compare(v,f,(0,0,.1),n,clear_inner=ci,clear_outer=co)

    def test_axis_and_oblique_cube_cuts(self):
        for size in (2, 10, 21, 40):
            v,f = cube_grid(size)
            tri = [[a,b,c] for a,b,c,d in f] + [[a,c,d] for a,b,c,d in f]
            for rings in (f,tri):
                for n in ((0,0,1),(.3,.4,1)):
                    for ci,co,fill in ((False,False,False),(True,False,True),
                                       (False,True,False)):
                        self.compare(v,rings,(0,0,.137),n,
                                     clear_inner=ci,clear_outer=co,fill=fill)

    def test_invalid_batch_fallback(self):
        v,f = prisms(128,(4,))
        v = np.asarray(v); v[0,2] = 0.
        self.compare(v,f,(0,0,0),(0,0,1))
        v,f = prisms(128,(4,))
        tri = [[a,b,c] for a,b,c,d in f] + [[a,c,d] for a,b,c,d in f]
        tri[2] = [0,0,4]
        self.compare(v,tri,(0,0,0),(0,0,1))
        a,b,c,d = f[2]
        f[2:3] = [[a,b,c],[a,c,d]]
        self.compare(v,f,(0,0,0),(0,0,1))

    def test_compiled_path_is_exercised(self):
        v,f = prisms(128,(4,))
        with patch.object(jit,'clip_strict_rings',wraps=jit.clip_strict_rings) as call:
            self.compare(v,f,(0,0,.13),(0,0,1))
            self.assertEqual(call.call_count,1)
        self.assertTrue(jit.clip_strict_rings.nopython_signatures)


if __name__ == '__main__':
    unittest.main()
