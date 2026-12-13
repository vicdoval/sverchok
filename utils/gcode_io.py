# SPDX-License-Identifier: GPL-3.0-or-later
"""File handling for the Export G-code node."""

import os
from contextlib import contextmanager
from tempfile import NamedTemporaryFile


def output_path(filename, blend_file, abspath):
    """Resolve Blender paths without treating an unsaved project as a directory."""
    if not filename:
        if not blend_file:
            raise ValueError("Choose a G-code file or save the Blender project first")
        filename = '//' + os.path.splitext(os.path.basename(blend_file))[0]
    if filename.startswith('//') and not blend_file:
        raise ValueError("Choose an absolute G-code path for an unsaved project")
    if filename.endswith(('/', '\\')):
        raise ValueError("Choose a file name, not a directory")
    path = abspath(filename)
    if os.path.isdir(path):
        raise ValueError(f"G-code destination is a directory: {path}")
    if not path.lower().endswith('.gcode'):
        path += '.gcode'
    return path


@contextmanager
def atomic_output(path):
    """Replace the destination only after writing and closing the whole file."""
    stream = NamedTemporaryFile(mode='w', encoding='utf-8', dir=os.path.dirname(path),
                                suffix='.tmp', delete=False)
    try:
        with stream:
            yield stream
        os.replace(stream.name, path)
    except BaseException:
        try:
            os.unlink(stream.name)
        except FileNotFoundError:
            pass
        raise
