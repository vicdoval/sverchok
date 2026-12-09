# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from unittest.mock import patch

import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.modules import polygon_utils as pu


class AreaKernelTests(unittest.TestCase):
    def test_auto_routes_and_parity(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1],
                      [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
        for f in (np.tile([[0, 1, 2], [0, 2, 3]], (40, 1)),
                  np.tile([[0, 1, 2, 3], [0, 0, 0, 0]], (40, 1))):
            v.setflags(write=False)
            f.setflags(write=False)
            for verts, faces, fast in (
                    (v, f, True), (v.tolist(), f, False),
                    (v, f.tolist(), False), (v.tolist(), f.tolist(), False),
                    (v, f[:1], False), (v, f[:0], False)):
                for summed in (False, True):
                    with patch.object(pu, 'areas_from_polygons_numpy',
                                      wraps=pu.areas_from_polygons_numpy) as kernel:
                        result = pu.areas_from_polygons(verts, faces, summed)
                        self.assertEqual(kernel.called, fast)
                    self.assertIsInstance(result, list)
                    np.testing.assert_allclose(
                        result, pu._areas_from_polygons_legacy(verts, faces, summed),
                        rtol=2e-6, atol=1e-7)

    def test_irregular_faces(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1],
                      [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
        for f in ([[0, 1, 2], [0, 1, 2, 3]], [[0, 1, 2, 3, 4]],
                  np.tile([[0, 1, 2, 3, 4]], (40, 1)),
                  [[0, 1], [], [0, 1, 2]], []):
            with patch.object(pu, 'areas_from_polygons_numpy') as kernel:
                result = pu.areas_from_polygons(v, f)
                kernel.assert_not_called()
            self.assertEqual(result, pu._areas_from_polygons_legacy(v, f))

    def test_chunk_boundary(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0]])
        f = np.tile([[0, 1, 2, 3]], (65537, 1))
        expected = pu._areas_from_polygons_legacy(v, f[:1])[0]
        np.testing.assert_allclose(pu.areas_from_polygons(v, f), expected,
                                   rtol=2e-6)


class AreaNodeTests(EmptyTreeTestCase):
    def test_groups_and_ungrouped(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvAreaNodeMK2')
        v = np.array([[0., 0., 0.], [1., 0., 0.],
                      [1., 1., 1.], [0., 1., 0.]])
        f = np.tile([[0, 1, 2], [0, 2, 3], [0, 0, 0]], (40, 1))
        def link(name):
            src = self.tree.nodes.new('NodeReroute')
            self.tree.links.new(src.outputs[0], node.inputs[name])
        for name in ('vertices', 'polygons', 'groups_id'):
            link(name)
        for out in node.outputs:
            sink = self.tree.nodes.new('NodeReroute')
            self.tree.links.new(out, sink.inputs[0])
        for ids in ([2, None, 1] * 40, [2, None] * 40, [], [2] * 130):
            for summed in (False, True):
                node.sum_faces = summed
                sv_set_socket(node.inputs['groups_id'], [ids])
                sv_set_socket(node.inputs['vertices'], [v.tolist()])
                sv_set_socket(node.inputs['polygons'], [f.tolist()])
                node.process()
                ref = [s.sv_get() for s in node.outputs]
                sv_set_socket(node.inputs['vertices'], [v])
                sv_set_socket(node.inputs['polygons'], [f])
                node.process()
                np.testing.assert_allclose(node.outputs['area'].sv_get(), ref[0],
                                           rtol=2e-6, atol=1e-7)
                self.assertEqual(node.outputs['groups_id'].sv_get(), ref[1])
        # Invalid unused indices must not be evaluated when summing groups.
        node.sum_faces = True
        invalid = f.copy()
        invalid[-1] = [99, 99, 99]
        sv_set_socket(node.inputs['groups_id'], [[0] * (len(f) - 1)])
        sv_set_socket(node.inputs['polygons'], [invalid])
        node.process()
        expected = pu._areas_from_polygons_legacy(v, f[:-1], True)
        np.testing.assert_allclose(node.outputs['area'].sv_get(), [expected],
                                   rtol=2e-6)
