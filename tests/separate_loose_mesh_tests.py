# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from pathlib import Path
import sys
import random

# The kernel is intentionally importable outside Blender.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'utils' / 'mesh'))
from separate_loose_mesh import separate_loose_mesh


class SeparateLooseMeshTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(separate_loose_mesh([], [], include_isolated=True), ([], [], []))
        self.assertEqual(separate_loose_mesh([], []), ([], [], []))

    def test_points(self):
        v = [(0, 0, 0), (1, 0, 0)]
        self.assertEqual(separate_loose_mesh(v, [], include_isolated=True),
                         ([[v[0]], [v[1]]], [[], []], [[], []]))

    def test_mixed_and_isolated(self):
        v = [(i, 0, 0) for i in range(8)]
        rows = [[5, 6], [2, 0, 1], [2, 3], [6, 7]]
        original = [row[:] for row in rows]
        vs, es, old = separate_loose_mesh(v, rows, include_isolated=True)
        self.assertEqual(vs, [v[:4], [v[4]], v[5:]])
        self.assertEqual(es, [[[2, 0, 1], [2, 3]], [], [[0, 1], [1, 2]]])
        self.assertEqual(old, [[rows[1], rows[2]], [], [rows[0], rows[3]]])
        self.assertEqual(rows, original)

    def test_legacy_single_component_passthrough(self):
        v = [(i, 0, 0) for i in range(4)]
        e = [(1, 2)]
        vs, es, old = separate_loose_mesh(v, e)
        self.assertIs(vs[0], v)
        self.assertIs(es[0], e)
        self.assertIs(old[0], e)

    def test_invalid_indices(self):
        for rows in ([[-1, 0]], [[0, 2]], [[0, 1.5]]):
            with self.subTest(rows=rows), self.assertRaises((ValueError, TypeError)):
                separate_loose_mesh([(0, 0, 0), (1, 0, 0)], rows)

    def test_empty_rows(self):
        v = [(i, 0, 0) for i in range(2)]
        self.assertEqual(separate_loose_mesh(v, [[], [0, 1], []], include_isolated=True),
                         ([v], [[[0, 1]]], [[[0, 1]]]))

    def test_random_partitions_against_reference(self):
        rng = random.Random(127)
        for count in range(1, 65):
            v = list(range(count))
            rows = [rng.sample(v, rng.randint(2, min(5, count)))
                    for _ in range(count // 2)] if count > 1 else []
            # Independent, deliberately simple reference based on merging sets.
            groups = [{i} for i in v]
            for row in rows:
                connected = [g for g in groups if g.intersection(row)]
                merged = set().union(*connected)
                groups = [g for g in groups if not g.intersection(row)] + [merged]
            expected = sorted((sorted(g) for g in groups), key=lambda g: g[0])
            vs, es, old = separate_loose_mesh(v, rows, include_isolated=True)
            self.assertEqual(vs, expected)
            self.assertEqual(sum(map(len, es)), len(rows))
            for part, local, original in zip(vs, es, old):
                self.assertEqual([[part[i] for i in row] for row in local],
                                 [list(row) for row in original])

    def test_many_parts(self):
        v = list(range(6000))
        e = [[i, i+1] for i in range(0, len(v), 2)]
        vs, es, old = separate_loose_mesh(v, e, include_isolated=True)
        self.assertEqual(len(vs), 3000)
        self.assertEqual(es[-1], [[0, 1]])
        self.assertEqual(old[-1], [e[-1]])


if __name__ == '__main__':
    unittest.main()
