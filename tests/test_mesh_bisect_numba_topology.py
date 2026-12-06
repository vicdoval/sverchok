# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional topology and remap differential tests."""
import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
from test_mesh_bisect_batch_fastpath import cube_grid, equal_result
from test_mesh_bisect_fill_fast import prisms
import mesh_bisect_numpy as core

HAS_NUMBA = importlib.util.find_spec('numba') is not None
if HAS_NUMBA:
    import bisect_numba_topology_experiment as jit


@unittest.skipUnless(HAS_NUMBA, 'Numba is an optional CI experiment')
class TestNumbaTopology(unittest.TestCase):
    def test_packed_edges_exact(self):
        rng = np.random.default_rng(42)
        for width in (3, 4, 8, None):
            faces = [rng.integers(0,113,size=width or int(rng.integers(3,18))).tolist()
                     for _ in range(300)]
            for dense in (False,True) if width else (False,):
                for keep in (False,True):
                    for n in (113,3037000500):
                        kw = dict(array=np.asarray(faces) if dense else None,keep_self=keep)
                        a = jit.ORIGINAL_EDGES(faces,n,**kw)
                        b = jit.numba_face_edges(faces,n,**kw)
                        for x,y in zip(a,b):
                            np.testing.assert_array_equal(x,y)

    def test_remap_exact(self):
        rng = np.random.default_rng(43)
        faces = [rng.integers(0,512,size=int(rng.integers(3,18))).tolist()
                 for _ in range(300)]
        corners = np.asarray([i for f in faces for i in f])
        mapping = rng.permutation(512).astype(np.int64)
        expected = jit.ORIGINAL_REMAP(faces,corners,mapping)
        for func in (jit.numpy_flat_remap,jit.numba_flat_remap):
            self.assertEqual(expected,func(faces,corners,mapping))
            self.assertEqual(func([],np.empty(0,dtype=np.int64),mapping),[])

    def test_full_mesh_modes(self):
        for v,f in (cube_grid(2),cube_grid(21),prisms(128,(4,8))):
            for point,normal in (((0,0,.137),(0,0,1)),
                                 ((0,0,.23),(.01,.02,1)),
                                 ((0,0,10),(0,0,1))):
                for ci,co,fill in ((False,False,False),(True,False,False),
                                   (False,True,False),(True,False,True),
                                   (False,True,True),(True,True,False)):
                    kw=dict(clear_inner=ci,clear_outer=co,fill=fill)
                    expected=core.bisect_mesh(v,f,point,normal,**kw)
                    for edge_func,remap_func in (
                        (jit.numba_face_edges,jit.ORIGINAL_REMAP),
                        (jit.ORIGINAL_EDGES,jit.numba_flat_remap),
                        (jit.ORIGINAL_EDGES,jit.numpy_flat_remap),
                        (jit.numba_face_edges,jit.numba_flat_remap)):
                        with patch.object(core,'_face_edges',edge_func), \
                             patch.object(core,'_remap_face_indices',remap_func):
                            equal_result(self,expected,core.bisect_mesh(v,f,point,normal,**kw))

    def test_self_edges_and_isolated_vertices(self):
        v,f=prisms(128,(4,))
        v.extend([(0,0,0),(0,0,-2),(0,0,2)])
        f.append([0,0,1,1])
        for z in (.13,10):
            for ci,co in ((False,False),(True,False),(False,True)):
                kw=dict(clear_inner=ci,clear_outer=co)
                expected=core.bisect_mesh(v,f,(0,0,z),(0,0,1),**kw)
                with patch.object(core,'_face_edges',jit.numba_face_edges), \
                     patch.object(core,'_remap_face_indices',jit.numba_flat_remap):
                    equal_result(self,expected,core.bisect_mesh(v,f,(0,0,z),(0,0,1),**kw))

    def test_nopython_compiled(self):
        f=[[0,1,2]]*128
        _,corners=jit.numba_face_edges(f,3)
        jit.numba_flat_remap(f,corners,np.arange(3,dtype=np.int64))
        self.assertTrue(jit.packed_edge_keys.nopython_signatures)
        self.assertTrue(jit.gather_remap.nopython_signatures)


if __name__ == '__main__':
    unittest.main()
