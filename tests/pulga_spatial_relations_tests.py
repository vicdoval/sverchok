# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils.pulga_spatial_relations import spatial_pairs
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
                np.testing.assert_array_equal(spatial_pairs(points,radius),expected)

    def test_empty(self):
        self.assertEqual(spatial_pairs(np.empty((0,3)),1.).shape,(0,2))

    def test_benchmark(self):
        rng=np.random.default_rng(83)
        for n in (1000,10000):
            points=rng.uniform(0,n**(1/3),size=(n,3))
            t=perf_counter()
            pairs=spatial_pairs(points,.5)
            elapsed=perf_counter()-t
            print(f'PULGA spatial hash n={n} pairs={len(pairs)} seconds={elapsed:.6f}')
            if scipy is not None:
                t=perf_counter()
                ref=scipy.spatial.cKDTree(points).query_pairs(.5,output_type='ndarray')
                kd=perf_counter()-t
                ref=ref[np.lexsort((ref[:,1],ref[:,0]))]
                np.testing.assert_array_equal(pairs,ref)
                print(f'PULGA scipy KDTree n={n} seconds={kd:.6f}')
