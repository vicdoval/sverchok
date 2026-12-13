# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable regressions for joined donor topology."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'utils'/'mesh'))
from adaptive_polygons_topology import join_topology, topology_array


class AdaptivePolygonsTopologyTests(unittest.TestCase):
    def test_repeated_donor_offsets_and_chunking(self):
        block = [[0,1,2],[0,2,3]]
        expected = [[0,1,2],[0,2,3],[4,5,6],[4,6,7],[8,9,10],[8,10,11]]
        for budget in (1,10000000):
            result = join_topology([block]*3,[4]*3,True,budget)
            np.testing.assert_array_equal(result,expected)
            self.assertEqual(result.dtype,np.int64)
            self.assertEqual(join_topology([block]*3,[4]*3,False,budget),expected)

    def test_alternating_donors_and_empty_blocks(self):
        a = np.array([[0,1],[1,2]])
        b = [[0,3]]
        result = join_topology([a,[],b,a],[3,2,4,3],True)
        np.testing.assert_array_equal(result,[[0,1],[1,2],[5,8],[9,10],[10,11]])

    def test_mixed_arity_is_list(self):
        result = join_topology([[[0,1,2],[0,1,2,3]],np.array([[0,1,2]])],[4,3],True)
        self.assertEqual(result,[[0,1,2],[0,1,2,3],[4,5,6]])
        self.assertIsInstance(result,list)

    def test_mixed_arity_across_dense_blocks(self):
        result = join_topology([np.array([[0,1,2]]),np.array([[0,1,2,3]])],[3,4],True)
        self.assertEqual(result,[[0,1,2],[3,4,5,6]])

    def test_empty_domain(self):
        self.assertEqual(join_topology([],[],True),[])
        self.assertEqual(join_topology([[],[]],[3,4],True),[])

    def test_bad_block_counts(self):
        with self.assertRaises(ValueError):
            join_topology([[]],[])
        with self.assertRaises(ValueError):
            join_topology([[]],[-1])

    def test_random_reference(self):
        rng = np.random.default_rng(42)
        a = rng.integers(0,8,(3,4))
        b = rng.integers(0,6,(5,4)).tolist()
        blocks = [a,b,a,[],b]*17
        counts = [8,6,8,2,6]*17
        offsets = np.r_[0,np.cumsum(counts)]
        expected = [[int(x)+int(off) for x in row] for block,off in zip(blocks,offsets) for row in block]
        np.testing.assert_array_equal(join_topology(blocks,counts,True),expected)
        self.assertEqual(join_topology(blocks,counts),expected)

    def test_topology_array_preserves_dense_and_ragged(self):
        dense = np.array([[0,1],[1,2]], dtype=np.int64)
        self.assertIs(topology_array(dense), dense)
        self.assertEqual(topology_array([]), [])
        ragged = [[0,1,2],[0,1,2,3]]
        self.assertIs(topology_array(ragged), ragged)
        np.testing.assert_array_equal(topology_array([[0,1],[1,2]]), dense)


if __name__ == '__main__':
    unittest.main()
