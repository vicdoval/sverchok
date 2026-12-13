# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy

from sverchok.utils.testing import NodeProcessTestCase


class GcodeNodeTests(NodeProcessTestCase):
    node_bl_idname = 'SvExportGcodeNode'
    connect_output_sockets = ['Info', 'Printed Edges']

    def setUp(self):
        super().setUp()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dest = Path(directory.name) / 'test.gcode'
        self.dest.write_bytes(b'original')
        self.node.folder = str(self.dest)
        source = self.tree.nodes.new('SvLineNodeMK4')
        self.tree.links.new(source.outputs['Verts'], self.node.inputs['Vertices'])
        self.node.inputs['Vertices'].sv_set([[(1, 0, 1), (2, 0, 1)]])

    def test_preview_and_button(self):
        self.node.process()
        self.assertEqual(self.dest.read_bytes(), b'original')
        self.assertIn('Printed Path: 1.00', self.get_output_data('Info'))
        self.assertEqual(self.get_output_data('Printed Edges'), [[[1, 0]]])
        self.node.export_gcode()
        self.assertIn('X2.0000 Y0.0000 Z1.0000 E0.0166', self.dest.read_text())

    def test_automatic_export_with_custom_code(self):
        code = bpy.data.texts.new('GcodeTest')
        self.addCleanup(bpy.data.texts.remove, code)
        code.write('; test')
        self.node.start_code = self.node.end_code = code.name
        self.node.auto_export = True
        self.node.process()
        self.node.auto_export = False
        lines = self.dest.read_text().splitlines()
        self.assertEqual(lines[0], '; test')
        self.assertEqual(lines[-1], '; test')

    def test_missing_text(self):
        self.node.end_code = 'missing-test-footer.gcode'
        with self.assertRaisesRegex(ValueError, 'End G-code'):
            self.node.export_gcode()
        self.assertEqual(self.dest.read_bytes(), b'original')

    def test_failed_export_after_first_motion(self):
        self.node.inputs['Vertices'].sv_set([[(0, 0, 0), (1, float('nan'), 0)]])
        with self.assertRaisesRegex(ValueError, 'vertex 1'):
            self.node.export_gcode()
        self.assertEqual(self.dest.read_bytes(), b'original')
        self.assertEqual(list(self.dest.parent.iterdir()), [self.dest])

    def test_export_without_output_links_and_legacy_sockets(self):
        for link in list(self.tree.links):
            if link.from_node == self.node:
                self.tree.links.remove(link)
        self.node.inputs['Layer Height'].prop_name = ''
        self.node.inputs['Flow Mult'].prop_name = ''
        self.node.flow_mult = 2.0
        self.node.export_gcode()
        self.assertIn('X2.0000 Y0.0000 Z1.0000 E0.0333', self.dest.read_text())
