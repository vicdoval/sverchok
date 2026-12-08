# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
import os
from time import perf_counter
import numpy as np
from sverchok.utils.pulga_spatial_relations import spatial_pairs, HAS_NUMBA, _cell_pairs_numba
from sverchok.dependencies import scipy


class SpatialRelationsTests(unittest.TestCase):
    def test_exact_pairs(self):
        rng=np.random.default_rng(42)
        for points in (rng.normal(size=(200,3)), np.zeros((300,3)),
                       np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],[1.,0.,0.]]),
                       np.array([[-1e20,0.,0.],[1e20,0.,0.],[1e20,0.,0.]])):
            for radius in (0.,.1,1.,2.,np.inf):
                a,b=np.triu_indices(len(points),1)
                mask=np.linalg.norm(points[a]-points[b],axis=1)<=radius
                expected=np.column_stack((a[mask],b[mask]))
                for jit in (False,True):
                    np.testing.assert_array_equal(spatial_pairs(points,radius,use_numba=jit),expected)
        if os.environ.get('PULGA_REQUIRE_NUMBA') == '1':
            self.assertTrue(HAS_NUMBA)
            self.assertTrue(_cell_pairs_numba.nopython_signatures)

    def test_empty(self):
        self.assertEqual(spatial_pairs(np.empty((0,3)),1.).shape,(0,2))

    def test_benchmark(self):
        rng=np.random.default_rng(83)
        for n in (1000,10000):
            points=rng.uniform(0,n**(1/3),size=(n,3))
            pairs=spatial_pairs(points,.5)
            engines=[('NUMPY',lambda:spatial_pairs(points,.5))]
            if HAS_NUMBA:
                engines.append(('NUMBA',lambda:spatial_pairs(points,.5,use_numba=True)))
            if scipy is not None:
                def query():
                    ref=scipy.spatial.cKDTree(points).query_pairs(.5,output_type='ndarray')
                    return ref[np.lexsort((ref[:,1],ref[:,0]))]
                engines.append(('SCIPY',query))
            for name,run in engines:
                np.testing.assert_array_equal(run(),pairs)
                samples=[]
                for _ in range(5):
                    t=perf_counter()
                    run()
                    samples.append(perf_counter()-t)
                print(f'PULGA spatial n={n} pairs={len(pairs)} engine={name} median={np.median(samples):.6f}s')
