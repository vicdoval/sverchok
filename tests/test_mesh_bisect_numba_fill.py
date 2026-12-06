# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact optional classification and Fill contour regressions."""
import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
from test_mesh_bisect_batch_fastpath import cube_grid, equal_result
from test_mesh_bisect_fill_fast import prisms
import mesh_bisect_numpy as core

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import bisect_numba_fill_experiment as jit


@unittest.skipUnless(HAS_NUMBA, 'Numba is an optional CI experiment')
class TestNumbaClassificationFill(unittest.TestCase):
    def test_face_flags(self):
        rng=np.random.default_rng(42)
        sides=rng.integers(-1,2,size=512,dtype=np.int64)
        for width in (3,4,8,17,50):
            for count in (12,64,1000):
                rings=rng.integers(0,len(sides),size=(count,width))
                for a,b in zip(jit.ORIGINAL_FLAGS(sides,rings),
                               jit.numba_face_flags(sides,rings)):
                    np.testing.assert_array_equal(a,b)

    def test_closed_rings_and_order(self):
        rng=np.random.default_rng(21)
        faces=[]
        for i in range(128):
            width=(3,4,8)[i%3]
            base=sum(map(len,faces))
            faces.append(list(range(base,base+width)))
        signed=np.zeros(sum(map(len,faces)))
        for _ in range(3):
            rng.shuffle(faces)
            expected=jit.ORIGINAL_LOOPS(faces,signed,1e-5)
            self.assertEqual(expected,jit.numba_boundary_loops(faces,signed,1e-5))
        self.assertTrue(jit.walk_closed_loops.nopython_signatures)

    def test_open_nonmanifold_and_self_edge_fallback(self):
        f=[[3*i,3*i+1,3*i+2] for i in range(128)]
        signed=np.zeros(390)
        for extra in ([[0,1,384]],[[0,384,385]],[[384,384,385]],[[0,1,2]]):
            faces=f+extra
            self.assertEqual(jit.ORIGINAL_LOOPS(faces,signed,1e-5),
                             jit.numba_boundary_loops(faces,signed,1e-5))
        # Isolated original vertices can make the graph very sparse.
        sparse=np.zeros(50000)
        self.assertEqual(jit.ORIGINAL_LOOPS(f,sparse,1e-5),
                         jit.numba_boundary_loops(f,sparse,1e-5))

    def test_full_cuts(self):
        for v,f in (cube_grid(2),cube_grid(21),prisms(128,(4,8))):
            for point,normal in (((0,0,.137),(0,0,1)),
                                 ((0,0,.23),(.01,.02,1)),
                                 ((0,0,10),(0,0,1))):
                for ci,co,fill in ((False,False,False),(True,False,False),
                                   (False,True,False),(True,False,True),
                                   (False,True,True),(True,True,False)):
                    kw=dict(clear_inner=ci,clear_outer=co,fill=fill)
                    expected=core.bisect_mesh(v,f,point,normal,**kw)
                    for flags,loops in ((jit.numba_face_flags,jit.ORIGINAL_LOOPS),
                                        (jit.ORIGINAL_FLAGS,jit.numba_boundary_loops),
                                        (jit.numba_face_flags,jit.numba_boundary_loops)):
                        with patch.object(core,'_dense_face_flags',flags), \
                             patch.object(core,'_boundary_loops',loops):
                            equal_result(self,expected,core.bisect_mesh(v,f,point,normal,**kw))

    def test_nested_caps_match_numpy(self):
        v,f=prisms(70,(4,))
        for i in range(len(v)-8,len(v)):
            x,y,z=v[i];v[i]=((x-4*69)*.25,y*.25,z)
        args=(v,f,(0,0,0),(0,0,1))
        kw=dict(clear_inner=True,fill=True)
        expected=core.bisect_mesh(*args,**kw)
        with patch.object(core,'_boundary_loops',jit.numba_boundary_loops):
            equal_result(self,expected,core.bisect_mesh(*args,**kw))

    def test_prepared_multiple_planes(self):
        v,f=prisms(128,(4,8))
        expected=core.PreparedBisectMesh(v,f)
        candidate=core.PreparedBisectMesh(v,f)
        for z in (.1,.2,-.3,10.,-.5):
            args=((0,0,z),(0,0,1))
            kw=dict(clear_inner=True,fill=True)
            a=expected.bisect(*args,**kw)
            with patch.object(core,'_dense_face_flags',jit.numba_face_flags), \
                 patch.object(core,'_boundary_loops',jit.numba_boundary_loops):
                equal_result(self,a,candidate.bisect(*args,**kw))


if __name__=='__main__':
    unittest.main()
