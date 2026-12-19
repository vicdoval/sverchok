# SPDX-License-Identifier: GPL-3.0-or-later
"""Also runs without Blender: PYTHONPATH=utils/modules python -m unittest discover
-s tests -p 'space_colonization_standalone_tests.py'."""
import sys
import unittest
from unittest.mock import patch

import numpy as np

if 'bpy' in sys.modules:
    from sverchok.utils.modules import space_colonization as sc
else:
    import space_colonization as sc


def grow(points, **kwargs):
    opts = dict(branch_length=.1, kill_distance=.07, influence_radius=2,
                max_iterations=30, backend='NUMPY')
    opts.update(kwargs)
    forest = sc.SpaceColonization(points, **opts)
    forest.iterate()
    return forest


class SpaceColonizationStandaloneTests(unittest.TestCase):
    @unittest.skipIf('bpy' in sys.modules, 'Requires standalone Python')
    def test_import_independence(self):
        for module in ('bpy', 'mathutils', 'bmesh', 'sverchok'):
            self.assertNotIn(module, sys.modules)

    def test_straight_and_initial_kill(self):
        obj = grow([[0, 0, 0], [0, 0, .3]])
        np.testing.assert_allclose(obj.vertices(), [[0,0,0],[0,0,.1],[0,0,.2],[0,0,.3]])
        self.assertEqual(obj.parents, [-1,0,1,2])
        self.assertEqual(obj.generations, [0,1,2,3])
        self.assertEqual(obj.stop_reason, 'all_attractors_reached')
        np.testing.assert_allclose(obj.radii(.02), .02)
        self.assertEqual(obj.remaining_attractors().shape, (0, 3))

    def test_degenerate_and_no_growth(self):
        for points, opts in (
            ([[1,0,0],[-1,0,0]], {}),
            ([[1,0,0]], dict(tropism=[(-1,0,0)])),
            ([[3,0,0]], dict(influence_radius=.2)),
        ):
            obj = grow(points, **opts)
            self.assertEqual(obj.stop_reason, 'no_growth')
            self.assertEqual(len(obj.vertices()), 1)
            self.assertEqual(obj.tip_matrices().shape, (0,4,4))
        obj = grow([[0,0,0]], kill_distance=0)
        self.assertEqual(obj.stop_reason, 'all_attractors_reached')
        with self.assertRaises(ValueError):
            grow([[0,0,1]], branch_length=0)
        with self.assertRaises(ValueError):
            grow([[np.nan,0,1]])

    def test_vertical_matrices(self):
        for sign in (-1, 1):
            obj = grow([[0,0,.3*sign]])
            m = obj.tip_matrices()
            self.assertEqual(m.shape, (1,4,4))
            r = m[0,:3,:3]
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(r), 1)
            np.testing.assert_allclose(r[:,0], [0,0,sign])
            np.testing.assert_allclose(m[0,:3,3], obj.vertices()[-1])

    def test_roots_radii_branching_and_cap(self):
        pts = [[.2,0,.8],[-.2,.2,.8],[3,0,.8]]
        roots = [[0,0,0],[3,0,0]]
        for children in (1,2,3):
            obj = grow(pts, roots=roots, max_vertices=12, max_children=children,
                       max_iterations=100)
            self.assertEqual(len(obj.vertices()), 12)
            self.assertEqual(obj.stop_reason, 'max_vertices')
            self.assertEqual(obj.parents[:2], [-1,-1])
            self.assertTrue(all(c <= children for c in obj.children))
            self.assertTrue(all(p < i for i,p in enumerate(obj.parents) if p >= 0))
            count = obj.radii_counts()
            for i,c in enumerate(obj.children):
                self.assertEqual(count[i], 1 if c == 0 else
                                 sum(count[j] for j,p in enumerate(obj.parents) if p == i))
            np.testing.assert_allclose(obj.radii(.03, 3), .03*np.asarray(count)**(1/3))

    def test_backend_parity(self):
        rng = np.random.default_rng(42)
        points = rng.uniform([-1,-1,.3], [1,1,1.8], (400,3))
        opts = dict(max_iterations=50, influence_radius=.6, tropism=[0,0,.15])
        reference = grow(points, **opts)
        backends = ['AUTO']
        if sc._scipy_tree() is not None:
            backends.append('SCIPY')
        if sc.numba_available():
            backends.append('NUMBA')
            if sc._scipy_tree() is not None:
                backends.append('NUMBA_SCIPY')
        for backend in backends:
            for no_scipy in (False, True) if backend == 'NUMBA_SCIPY' else (False,):
                with self.subTest(backend=backend, no_scipy=no_scipy):
                    with patch.object(sc, '_scipy_tree', return_value=None) if no_scipy else patch.object(sc, '_scipy_tree', wraps=sc._scipy_tree):
                        obj = grow(points, backend=backend, **opts)
                    if backend.startswith('NUMBA'):
                        self.assertEqual(obj.backend, 'NUMBA' if no_scipy else backend)

                    self.assertEqual(obj.parents, reference.parents)
                    np.testing.assert_allclose(obj.vertices(), reference.vertices(), atol=1e-12)
                    np.testing.assert_array_equal(obj.epbn, reference.epbn)

    def test_fallback_and_nearest_ties(self):
        with patch.object(sc, '_numba_kernels', return_value=None), patch.object(sc, '_scipy_tree', return_value=None):
            with self.assertWarns(RuntimeWarning):
                obj = grow([[0,0,.3]], backend='NUMBA')
            self.assertEqual(obj.backend, 'NUMPY')
        rng = np.random.default_rng(3)
        p = rng.random((300,3))
        p[0] = p[1] = [0,0,0]
        q = rng.random((300,3))
        q[0] = [0,0,0]
        expected = ((p[None] - q[:,None])**2).sum(axis=2)
        for tree in (None, sc._scipy_tree()):
            d2, ids = sc._nearest(p,q,tree)
            np.testing.assert_array_equal(ids, expected.argmin(axis=1))
            np.testing.assert_allclose(d2, expected.min(axis=1))
