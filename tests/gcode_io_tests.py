# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sverchok.utils.gcode_io import atomic_output, output_path


class GcodeIOTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dest = Path(directory.name) / 'model.gcode'
        self.dest.write_bytes(b'old\x00\xff')

    def test_write_and_close_before_replacing(self):
        with atomic_output(self.dest) as stream:
            self.assertEqual(self.dest.parent, Path(stream.name).parent)
            stream.write('G92 E0\n')
            self.assertEqual(self.dest.read_bytes(), b'old\x00\xff')
        self.assertTrue(stream.closed)
        self.assertEqual(self.dest.read_text(), 'G92 E0\n')
        self.assertEqual(list(self.dest.parent.iterdir()), [self.dest])

    def test_footer_error(self):
        with self.assertRaisesRegex(OSError, 'footer'):
            with atomic_output(self.dest) as stream:
                stream.write('partial')
                raise OSError('footer')
        self.assertEqual(self.dest.read_bytes(), b'old\x00\xff')
        self.assertEqual(list(self.dest.parent.iterdir()), [self.dest])

    def test_failed_replace(self):
        with patch('sverchok.utils.gcode_io.os.replace', side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                with atomic_output(self.dest) as stream:
                    stream.write('new')
        self.assertEqual(self.dest.read_bytes(), b'old\x00\xff')
        self.assertEqual(list(self.dest.parent.iterdir()), [self.dest])

    def test_paths(self):
        def resolve(path):
            return path.replace('//', '/project/')

        self.assertEqual(output_path('', '/project/m.2.blend', resolve), '/project/m.2.gcode')
        self.assertEqual(output_path('/a.gcode/b', '', resolve), '/a.gcode/b.gcode')
        self.assertEqual(output_path('/a.GCODE', '', resolve), '/a.GCODE')
        for bad in ('', '//relative', str(self.dest.parent), '/x/'):
            with self.assertRaises(ValueError):
                output_path(bad, '', resolve)
