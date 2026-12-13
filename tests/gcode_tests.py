# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from io import StringIO
from math import pi, sqrt

import numpy as np

from sverchok.utils.gcode import Settings, generate


A = [(1, 0, 1), (2, 0, 1)]
B = [(10, 0, 0), (13, 0, 0)]


class GcodeTests(unittest.TestCase):
    def export(self, curves, flow=1, height=0.1, **options):
        stream = StringIO()
        preview = generate(curves, flow, height, Settings(**options), stream)
        self.assertEqual(preview, generate(curves, flow, height, Settings(**options)))
        return preview, stream.getvalue().splitlines()

    def test_continuous_bridge(self):
        preview, lines = self.export([A, B])
        length = 1 + sqrt(65) + 3
        self.assertIn(f'Printed Path: {length:.2f}', preview.info)
        self.assertTrue(lines[-1].endswith(f'E{length * 0.04 / (pi * 0.875**2):.4f}'))
        self.assertEqual(preview.printed, [[1, 0], [2, 1], [3, 2]])
        self.assertEqual(preview.travel, [])

    def test_scaled_close_and_travel(self):
        preview, lines = self.export([A, B], gcode_mode='RETR', close_all=True,
                                     scale_all=2, feed=901, feed_horizontal=1802, feed_vertical=403)
        self.assertIn('Printed Path: 16.00', preview.info)
        self.assertEqual(preview.vertices, [(20, 0, 0), (26, 0, 0), (20, 0, 4),
                                            (2, 0, 4), (2, 0, 2), (4, 0, 2)])
        self.assertEqual(preview.printed, [[1, 0], [1, 0], [5, 4], [5, 4]])
        self.assertEqual(preview.travel, [(2, 0), (3, 2), (4, 3)])
        self.assertEqual(lines[3:10], [
            'G1 X20.0000 Y0.0000 Z0.0000 E0.1996',
            'G0 E-4.8004',
            'G1 X20.0000 Y0.0000 Z4.0000 F403',
            'G1 X2.0000 Y0.0000 Z4.0000 F1802',
            'G1 X2.0000 Y0.0000 Z2.0000 F403',
            'G1 E0.1996',
            'G1 X4.0000 Y0.0000 Z2.0000 E0.2328 F901'])
        self.assertEqual(lines[-1], 'G1 X2.0000 Y0.0000 Z2.0000 E0.2661')

    def test_sort_stable_with_ragged_curves(self):
        curves = [A, B, [(5, 0, 0), (6, 0, 0), (7, 0, 0)]]
        preview, lines = self.export(curves, [[1], [2], [1, 2, 3]], [[.2], [.1], [.3]],
                                     gcode_mode='RETR')
        self.assertEqual(lines[2], 'G1 X13.0000 Y0.0000 Z0.0000 E0.0998')
        self.assertEqual([preview.vertices[k][0] for k in (0, 4, 9)], [10, 5, 1])
        self.assertIn('Extruded Volume: 0.92', preview.info)
        self.assertIs(curves[0], A)

    def test_close_uses_destination_parameters(self):
        p, _ = self.export([A], [[2, 1]], [[.3, .1]], gcode_mode='RETR', close_all=True)
        self.assertIn('Extruded Volume: 0.28', p.info)

    def test_preload_does_not_change_deposited_amount(self):
        p, lines = self.export([A, B], gcode_mode='RETR', auto_sort=False, push=3, pull=1)
        self.assertIn('Extruded Filament: 0.07', p.info)
        self.assertIn('Extruded Volume: 0.16', p.info)
        self.assertIn('E2.0665 F1000', lines[-1])

    def test_empty_and_singleton(self):
        p, lines = self.export([[], A[:1], [], B], gcode_mode='RETR', auto_sort=False, close_all=True)
        self.assertEqual(p.travel, [(1, 0), (2, 1), (3, 2)])
        self.assertEqual(len(lines), 9)
        self.assertEqual(generate([[]], 1, .1, Settings()).vertices, [])
        with self.assertRaisesRegex(ValueError, 'No vertices'):
            self.export([])

    def test_outputs_independent(self):
        for mode in ('CONT', 'RETR'):
            settings = Settings(gcode_mode=mode, close_all=True)
            expected = generate([A, B], 1, .1, settings)
            for mask in range(8):
                p = generate([A, B], 1, .1, settings, want_vertices=mask & 1,
                             want_printed=mask & 2, want_travel=mask & 4)
                self.assertEqual(expected.info, p.info)
                for k in range(3):
                    self.assertEqual(p[k+1], expected[k+1] if mask & (1 << k) else [])

    def test_sections_and_arrays(self):
        for section, area in [('SQUR', .04), ('CRCL', pi*.05**2), ('BOTH', .04+pi*.05**2)]:
            p, lines = self.export(np.array([A]), np.array([[1.]]), [[[.1, .1]]], nozzle_section=section)
            self.assertTrue(lines[-1].endswith(f'E{area / (pi * .875**2):.4f}'))
            self.assertEqual(p.vertices, A)

    def test_invalid_inputs(self):
        for kwargs, error in [({'flow': [[1], [2]]}, 'Flow Mult'), ({'filament': 0}, 'Filament'),
                              ({'height': [[1, 2, 3]]}, 'curve 0'), ({'flow': [[float('nan')]]}, 'curve 0'),
                              ({'scale_all': float('inf')}, 'Scale')]:
            with self.assertRaisesRegex(ValueError, error):
                self.export([A], **kwargs)
        with self.assertRaisesRegex(ValueError, 'vertex 1'):
            self.export([[A[0], (1, 2, float('inf'))]])

    def test_bad_text_input(self):
        with self.assertRaisesRegex(ValueError, 'numeric'):
            self.export([A], flow=[['bad']])

    def test_closed_paths_do_not_add_zero_length_moves(self):
        p, lines = self.export([A + [A[0]]], gcode_mode='RETR', close_all=True)
        self.assertEqual(len(lines), 4)
        self.assertEqual(p.printed, [[1, 0], [2, 1]])
