#!/usr/bin/env python3
"""Apply the experimental Sverchok Mesh Socket prototype to a clean checkout.
Target: nortikin/sverchok master 4c88b074 (strict source anchors).
No commit, push or automatic changes to existing saved node trees.
"""
# SPDX-License-Identifier: GPL-3.0-or-later
import argparse
import os
from pathlib import Path
import subprocess
import sys

NEW_FILES = {'utils/mesh/sv_mesh_core/mesh.py': '# SPDX-License-Identifier: GPL-3.0-or-later\n'
                                    '"""Portable, immutable mesh values for Sverchok sockets."""\n'
                                    'from dataclasses import dataclass\n'
                                    'import numpy as np\n'
                                    '\n'
                                    'from .buffers import RaggedArray\n'
                                    '\n'
                                    '\n'
                                    'def _frozen_array(array):\n'
                                    '    # A read-only view over immutable bytes: even setflags(write=True) '
                                    'fails.\n'
                                    '    a = np.ascontiguousarray(array)\n'
                                    '    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)\n'
                                    '\n'
                                    '\n'
                                    'def _matrix(value, width, dtype, name, integer=False):\n'
                                    '    array = np.asarray(value)\n'
                                    '    if array.shape == (0,):\n'
                                    '        array = array.reshape(0, width)\n'
                                    '    if array.ndim != 2 or array.shape[1] != width:\n'
                                    "        raise ValueError(f'{name} must have shape (N, {width})')\n"
                                    "    if integer and array.size and array.dtype.kind not in 'iu':\n"
                                    "        raise ValueError(f'{name} must contain integer indices')\n"
                                    "    if not integer and array.dtype.kind not in 'fiu':\n"
                                    "        raise ValueError(f'{name} must contain real coordinates')\n"
                                    '    return np.asarray(array, dtype=dtype)\n'
                                    '\n'
                                    '\n'
                                    'def _faces(rows):\n'
                                    '    if isinstance(rows, RaggedArray):\n'
                                    '        ragged = rows\n'
                                    '    else:\n'
                                    '        if isinstance(rows, np.ndarray) and rows.ndim == 2:\n'
                                    "            if rows.size and rows.dtype.kind not in 'iu':\n"
                                    "                raise ValueError('Faces must contain integer index "
                                    "sequences')\n"
                                    '        else:\n'
                                    '            for row in rows:\n'
                                    '                a = np.asarray(row)\n'
                                    "                if a.ndim != 1 or a.dtype.kind not in 'iu':\n"
                                    "                    raise ValueError('Faces must contain integer index "
                                    "sequences')\n"
                                    '        ragged = RaggedArray.from_rows(rows)\n'
                                    '    if np.any(np.diff(ragged.offsets) < 3):\n'
                                    "        raise ValueError('Each face must contain at least three "
                                    "indices')\n"
                                    '    return RaggedArray(_frozen_array(ragged.indices), '
                                    '_frozen_array(ragged.offsets))\n'
                                    '\n'
                                    '\n'
                                    'def _check_indices(indices, count, name):\n'
                                    '    if indices.size and (indices.min() < 0 or indices.max() >= count):\n'
                                    "        raise ValueError(f'{name} contain indices outside the vertex "
                                    "range')\n"
                                    '\n'
                                    '\n'
                                    '@dataclass(frozen=True, eq=False, init=False)\n'
                                    'class SvMesh:\n'
                                    '    """One mesh, not a batch. Edges are explicit; none are inferred '
                                    'from faces.\n'
                                    '\n'
                                    '    Buffers are owned by the value and immutable. No Blender imports. '
                                    'Equality\n'
                                    '    is by identity; compare components explicitly for geometric '
                                    'equality.\n'
                                    '    """\n'
                                    '    vertices: np.ndarray\n'
                                    '    edges: np.ndarray\n'
                                    '    faces: RaggedArray\n'
                                    '\n'
                                    '    def __init__(self, vertices, edges=(), faces=()):\n'
                                    "        v = _matrix(vertices, 3, np.float64, 'Vertices')\n"
                                    "        e = _matrix(edges, 2, np.intp, 'Edges', integer=True)\n"
                                    '        f = _faces(faces)\n'
                                    "        _check_indices(e, len(v), 'Edges')\n"
                                    "        _check_indices(f.indices, len(v), 'Faces')\n"
                                    "        object.__setattr__(self, 'vertices', _frozen_array(v))\n"
                                    "        object.__setattr__(self, 'edges', _frozen_array(e))\n"
                                    "        object.__setattr__(self, 'faces', f)\n"
                                    '\n'
                                    '    def with_vertices(self, vertices):\n'
                                    "        v = _matrix(vertices, 3, np.float64, 'Vertices')\n"
                                    '        if len(v) != len(self.vertices):\n'
                                    "            raise ValueError('with_vertices requires the same vertex "
                                    "count')\n"
                                    '        result = object.__new__(type(self))\n'
                                    "        object.__setattr__(result, 'vertices', _frozen_array(v))\n"
                                    "        object.__setattr__(result, 'edges', self.edges)\n"
                                    "        object.__setattr__(result, 'faces', self.faces)\n"
                                    '        return result\n'
                                    '\n'
                                    '    def to_pydata(self):\n'
                                    '        return self.vertices.tolist(), self.edges.tolist(), '
                                    'self.faces.to_list()\n'
                                    '\n'
                                    '    def __repr__(self):\n'
                                    "        return (f'<SvMesh: {len(self.vertices)} vertices, "
                                    "{len(self.edges)} edges, '\n"
                                    "                f'{len(self.faces)} faces>')\n"
                                    '\n'
                                    '\n'
                                    'def map_meshes(data, func):\n'
                                    '    """Map mesh leaves without flattening groups (including empty '
                                    'groups)."""\n'
                                    '    if isinstance(data, SvMesh):\n'
                                    '        return func(data)\n'
                                    '    if isinstance(data, (list, tuple)):\n'
                                    '        return [map_meshes(item, func) for item in data]\n'
                                    "    raise TypeError(f'Expected SvMesh or a list of meshes, got "
                                    "{type(data).__name__}')\n"
                                    '\n'
                                    '\n'
                                    'def mesh_component(data, component):\n'
                                    '    """Legacy outputs are independent Python lists, not shared NumPy '
                                    'buffers."""\n'
                                    '    def extract(mesh):\n'
                                    "        if component == 'VERTICES':\n"
                                    '            return mesh.vertices.tolist()\n'
                                    "        if component == 'EDGES':\n"
                                    '            return mesh.edges.tolist()\n'
                                    "        if component == 'FACES':\n"
                                    '            return mesh.faces.to_list()\n'
                                    "        if component == 'FACES_OR_EDGES':\n"
                                    '            return mesh.faces.to_list() if len(mesh.faces) else '
                                    'mesh.edges.tolist()\n'
                                    "        raise ValueError(f'Unknown mesh component: {component}')\n"
                                    '    return map_meshes(data, extract)\n'
                                    '\n'
                                    '\n'
                                    'def _vertex_leaf(value):\n'
                                    '    if isinstance(value, np.ndarray):\n'
                                    '        return value.ndim == 2 and value.shape[1] == 3\n'
                                    '    if not isinstance(value, (tuple, list)):\n'
                                    "        raise TypeError('Expected vertex lists or NumPy arrays')\n"
                                    '    if not value:\n'
                                    '        return True\n'
                                    '    for row in value:\n'
                                    '        if not isinstance(row, (tuple, list, np.ndarray)) or len(row) '
                                    '!= 3:\n'
                                    '            return False\n'
                                    '        if not all(isinstance(x, (int, float, np.integer, np.floating)) '
                                    'for x in row):\n'
                                    '            return False\n'
                                    '    return True\n'
                                    '\n'
                                    '\n'
                                    'def compose_meshes(vertices, edges=None, faces=None):\n'
                                    '    """Compose matched object trees. None means omitted topology, not a '
                                    'list.\n'
                                    '\n'
                                    '    Explicit inputs must have identical object/group counts. An empty '
                                    'list at\n'
                                    '    object level represents an empty mesh; a completely empty root is '
                                    'no data.\n'
                                    '    """\n'
                                    '    def visit(v, e, f):\n'
                                    '        if _vertex_leaf(v):\n'
                                    '            return SvMesh(v, () if e is None else e, () if f is None '
                                    'else f)\n'
                                    '        return group(v, e, f)\n'
                                    '\n'
                                    '    def group(v, e, f):\n'
                                    '        if not isinstance(v, (list, tuple, np.ndarray)):\n'
                                    "            raise TypeError('Expected a group of vertex lists')\n"
                                    "        for name, value in (('Edges', e), ('Faces', f)):\n"
                                    '            if value is not None and (not isinstance(value, (list, '
                                    'tuple, np.ndarray))\n'
                                    '                                      or len(value) != len(v)):\n'
                                    "                raise ValueError(f'{name} must match the vertex "
                                    "object/group count')\n"
                                    '        return [visit(item, None if e is None else e[i], None if f is '
                                    'None else f[i])\n'
                                    '                for i, item in enumerate(v)]\n'
                                    '    return group(vertices, edges, faces)\n',
 'core/mesh_socket_conversions.py': '# SPDX-License-Identifier: GPL-3.0-or-later\n'
                                    '"""Conservative semantic bridge from mesh values to legacy sockets."""\n'
                                    'import re\n'
                                    '\n'
                                    'from sverchok.core.sv_custom_exceptions import '
                                    'ImplicitConversionProhibited\n'
                                    'from sverchok.utils.mesh.sv_mesh_core.mesh import map_meshes, '
                                    'mesh_component\n'
                                    '\n'
                                    "MESH_SOCKET = 'SvMeshSocket'\n"
                                    '\n'
                                    '# Exact aliases and controlled suffixes only. Never match EdgeMask, '
                                    'FaceData,\n'
                                    '# Vert Init Index, normals, or numeric inputs by a substring.\n'
                                    '_COMPONENT_NAMES = {\n'
                                    "    'vertices': 'VERTICES', 'verts': 'VERTICES', 'vers': 'VERTICES',\n"
                                    "    'edges': 'EDGES', 'edgs': 'EDGES',\n"
                                    "    'faces': 'FACES', 'polygons': 'FACES', 'polys': 'FACES', 'pols': "
                                    "'FACES',\n"
                                    '}\n'
                                    "_SUFFIXES = ('a', 'b', 'cutter', 'crop', 'nested', 'recipient', "
                                    "'donor')\n"
                                    '\n'
                                    '\n'
                                    'def component_for_socket(socket):\n'
                                    "    explicit = getattr(socket, 'mesh_component', 'AUTO')\n"
                                    "    if explicit != 'AUTO':\n"
                                    '        return explicit\n'
                                    '    kind = socket.bl_idname\n'
                                    '    node = socket.node.bl_idname\n'
                                    '    name = socket.name.strip().casefold()\n'
                                    "    if kind == 'SvStringsSocket':\n"
                                    "        if name in {'edg_pol', 'poly egde', 'edges/polygons', "
                                    "'edges/faces'}:\n"
                                    "            return 'FACES_OR_EDGES'\n"
                                    "        if node == 'ListJoinNode' and "
                                    "re.fullmatch(r'data(?:\\s*\\d+)?', name):\n"
                                    "            return 'MESH'\n"
                                    "        if node == 'SvListItemNode' and name == 'data':\n"
                                    "            return 'MESH'\n"
                                    '    # Target Verts / Target Edges were found in Distance to Edges.\n'
                                    "    if name.startswith('target '):\n"
                                    '        name = name[7:]\n'
                                    '    for alias, component in _COMPONENT_NAMES.items():\n'
                                    "        if name == alias or any(name in (alias + suffix, alias + ' ' + "
                                    'suffix)\n'
                                    '                                for suffix in _SUFFIXES) or '
                                    "re.fullmatch(alias + r'\\d+', name):\n"
                                    "            if component == 'VERTICES' and kind == 'SvVerticesSocket':\n"
                                    '                return component\n'
                                    "            if component != 'VERTICES' and kind == 'SvStringsSocket':\n"
                                    '                return component\n'
                                    "    return 'NONE'\n"
                                    '\n'
                                    '\n'
                                    'def convert_mesh_output(to_sock, source_data):\n'
                                    '    component = component_for_socket(to_sock)\n'
                                    "    if component == 'MESH' and to_sock.bl_idname == 'SvStringsSocket':\n"
                                    '        # Preserve identity of mesh leaves, copy only the outer '
                                    'containers.\n'
                                    '        return map_meshes(source_data, lambda mesh: mesh)\n'
                                    "    if ((component == 'VERTICES' and to_sock.bl_idname in "
                                    "{'SvVerticesSocket', 'SvStringsSocket'})\n"
                                    "            or (component in {'EDGES', 'FACES', 'FACES_OR_EDGES'}\n"
                                    "                and to_sock.bl_idname == 'SvStringsSocket')):\n"
                                    '        return mesh_component(source_data, component)\n'
                                    '    raise ImplicitConversionProhibited(to_sock, msg=(\n'
                                    "        f'Mesh cannot be converted automatically to {to_sock.name!r}. "
                                    "'\n"
                                    "        'Choose a Mesh Component in the socket menu or use Mesh "
                                    "Decompose.'))\n"
                                    '\n'
                                    '\n'
                                    'def convert_to_mesh(to_sock, from_sock, source_data):\n'
                                    '    # Generic list nodes can carry actual mesh values. Do not silently '
                                    'compose\n'
                                    '    # vertices or numbers into meshes. Validate every leaf, not just '
                                    'the first.\n'
                                    "    if from_sock.bl_idname == 'SvStringsSocket':\n"
                                    '        try:\n'
                                    '            return map_meshes(source_data, lambda mesh: mesh)\n'
                                    '        except TypeError:\n'
                                    '            pass\n'
                                    "    raise ImplicitConversionProhibited(to_sock, msg='Expected mesh "
                                    "values; use Mesh Compose.')\n",
 'nodes/modifier_change/mesh_compose.py': '# SPDX-License-Identifier: GPL-3.0-or-later\n'
                                          'import bpy\n'
                                          'from sverchok.node_tree import SverchCustomTreeNode\n'
                                          'from sverchok.utils.mesh.sv_mesh_core.mesh import compose_meshes\n'
                                          '\n'
                                          '\n'
                                          'class SvMeshComposeNode(SverchCustomTreeNode, bpy.types.Node):\n'
                                          '    """Compose vertices, optional edges and faces into mesh '
                                          'values."""\n'
                                          "    bl_idname = 'SvMeshComposeNode'\n"
                                          "    bl_label = 'Mesh Compose'\n"
                                          "    bl_icon = 'MESH_DATA'\n"
                                          '\n'
                                          '    def sv_init(self, context):\n'
                                          "        self.inputs.new('SvVerticesSocket', 'Vertices')\n"
                                          "        self.inputs.new('SvStringsSocket', 'Edges')\n"
                                          "        self.inputs.new('SvStringsSocket', 'Faces')\n"
                                          "        self.outputs.new('SvMeshSocket', 'Mesh')\n"
                                          '\n'
                                          '    def process(self):\n'
                                          "        if not self.outputs['Mesh'].is_linked:\n"
                                          '            return\n'
                                          "        vertices = self.inputs['Vertices'].sv_get(deepcopy=False, "
                                          'default=[])\n'
                                          "        edges = self.inputs['Edges'].sv_get(deepcopy=False, "
                                          'default=None)\n'
                                          "        faces = self.inputs['Faces'].sv_get(deepcopy=False, "
                                          'default=None)\n'
                                          "        self.outputs['Mesh'].sv_set(compose_meshes(vertices, "
                                          'edges, faces))\n'
                                          '\n'
                                          '\n'
                                          'register, unregister = '
                                          'bpy.utils.register_classes_factory([SvMeshComposeNode])\n',
 'nodes/modifier_change/mesh_decompose.py': '# SPDX-License-Identifier: GPL-3.0-or-later\n'
                                            'import bpy\n'
                                            'from sverchok.node_tree import SverchCustomTreeNode\n'
                                            'from sverchok.utils.mesh.sv_mesh_core.mesh import '
                                            'mesh_component\n'
                                            '\n'
                                            '\n'
                                            'class SvMeshDecomposeNode(SverchCustomTreeNode, '
                                            'bpy.types.Node):\n'
                                            '    """Extract legacy components from mesh values without '
                                            'changing groups."""\n'
                                            "    bl_idname = 'SvMeshDecomposeNode'\n"
                                            "    bl_label = 'Mesh Decompose'\n"
                                            "    bl_icon = 'MESH_DATA'\n"
                                            '\n'
                                            '    def sv_init(self, context):\n'
                                            "        self.inputs.new('SvMeshSocket', 'Mesh')\n"
                                            "        self.outputs.new('SvVerticesSocket', 'Vertices')\n"
                                            "        self.outputs.new('SvStringsSocket', 'Edges')\n"
                                            "        self.outputs.new('SvStringsSocket', 'Faces')\n"
                                            '\n'
                                            '    def process(self):\n'
                                            '        if not any(s.is_linked for s in self.outputs):\n'
                                            '            return\n'
                                            "        meshes = self.inputs['Mesh'].sv_get(deepcopy=False, "
                                            'default=[])\n'
                                            '        for socket in self.outputs:\n'
                                            '            if socket.is_linked:\n'
                                            '                socket.sv_set(mesh_component(meshes, '
                                            'socket.name.upper()))\n'
                                            '\n'
                                            '\n'
                                            'register, unregister = '
                                            'bpy.utils.register_classes_factory([SvMeshDecomposeNode])\n',
 'tests/test_sv_mesh_core.py': '# SPDX-License-Identifier: GPL-3.0-or-later\n'
                               '"""Portable mesh prototype tests: python3 tests/test_sv_mesh_core.py."""\n'
                               'from pathlib import Path\n'
                               'import sys\n'
                               'import unittest\n'
                               'import numpy as np\n'
                               '\n'
                               "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'utils' / "
                               "'mesh'))\n"
                               'from sv_mesh_core.mesh import SvMesh, compose_meshes, mesh_component\n'
                               '\n'
                               '\n'
                               'class MeshCoreTests(unittest.TestCase):\n'
                               '    def setUp(self):\n'
                               '        self.v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])\n'
                               '        self.e = [[0, 1], [1, 2]]\n'
                               '        self.f = [[0, 1, 2], [0, 1, 2, 3]]\n'
                               '        self.mesh = SvMesh(self.v, self.e, self.f)\n'
                               '\n'
                               '    def test_roundtrip(self):\n'
                               '        self.assertEqual(self.mesh.to_pydata(), (self.v.tolist(), self.e, '
                               'self.f))\n'
                               '        self.assertEqual(self.mesh.faces.offsets.tolist(), [0, 3, 7])\n'
                               '\n'
                               '    def test_immutable(self):\n'
                               '        self.v[0, 0] = 9\n'
                               '        self.e[0][0] = 3\n'
                               '        self.f[0][0] = 3\n'
                               '        self.assertEqual(self.mesh.vertices[0, 0], 0)\n'
                               '        self.assertEqual(self.mesh.edges[0, 0], 0)\n'
                               '        self.assertEqual(self.mesh.faces.indices[0], 0)\n'
                               '        for array in (self.mesh.vertices, self.mesh.edges, '
                               'self.mesh.faces.indices,\n'
                               '                      self.mesh.faces.offsets):\n'
                               '            with self.assertRaises(ValueError):\n'
                               '                array.setflags(write=True)\n'
                               '\n'
                               '    def test_copy_on_transform(self):\n'
                               '        other = self.mesh.with_vertices(self.mesh.vertices + 2)\n'
                               '        self.assertIs(other.edges, self.mesh.edges)\n'
                               '        self.assertIs(other.faces, self.mesh.faces)\n'
                               '        self.assertEqual(other.vertices[0, 0], 2)\n'
                               '        self.assertEqual(self.mesh.vertices[0, 0], 0)\n'
                               '        with self.assertRaises(ValueError):\n'
                               '            self.mesh.with_vertices([])\n'
                               '\n'
                               '    def test_empty_and_wire(self):\n'
                               '        self.assertEqual(SvMesh([]).to_pydata(), ([], [], []))\n'
                               '        self.assertEqual(mesh_component([SvMesh(self.v, self.e)], '
                               "'FACES_OR_EDGES'), [self.e])\n"
                               "        self.assertEqual(mesh_component([self.mesh], 'FACES_OR_EDGES'), "
                               '[self.f])\n'
                               '        self.assertEqual(mesh_component([SvMesh(self.v, faces=self.f)], '
                               "'EDGES'), [[]])\n"
                               '\n'
                               '    def test_bad_topology(self):\n'
                               '        for e, f in (([[0, 5]], []), ([[0, -1]], []), ([[0.2, 1]], []),\n'
                               '                     ([], [[0, 1]]), ([], [[0, 1, 8]]), ([], [[0, 1, '
                               '2.5]])):\n'
                               '            with self.subTest(e=e, f=f), self.assertRaises(ValueError):\n'
                               '                SvMesh(self.v, e, f)\n'
                               '\n'
                               '    def test_nested_and_isolated(self):\n'
                               '        meshes = compose_meshes([[self.v], [self.v, self.v]], [[self.e], '
                               '[self.e, self.e]],\n'
                               '                                [[self.f], [self.f, self.f]])\n'
                               '        self.assertEqual([len(x) for x in meshes], [1, 2])\n'
                               "        result = mesh_component(meshes, 'FACES')\n"
                               '        result[0][0][0][0] = 99\n'
                               "        self.assertEqual(mesh_component(meshes, 'FACES')[0][0], self.f)\n"
                               "        self.assertEqual(mesh_component([[], [self.mesh]], 'EDGES'), [[], "
                               '[self.e]])\n'
                               '\n'
                               '    def test_compose_strict_matching(self):\n'
                               '        with self.assertRaises(ValueError):\n'
                               '            compose_meshes([self.v, self.v], [self.e])\n'
                               '        self.assertEqual(len(compose_meshes([[]])), 1)\n'
                               '        self.assertEqual(compose_meshes([]), [])\n'
                               '\n'
                               '\n'
                               "if __name__ == '__main__':\n"
                               '    unittest.main()\n',
 'tests/mesh_socket_tests.py': '# SPDX-License-Identifier: GPL-3.0-or-later\n'
                               'from types import SimpleNamespace\n'
                               'from sverchok.core.update_system import prepare_input_data\n'
                               'from sverchok.core.mesh_socket_conversions import component_for_socket\n'
                               'from sverchok.core.sv_custom_exceptions import ImplicitConversionProhibited\n'
                               'from sverchok.utils.testing import EmptyTreeTestCase\n'
                               'from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh, mesh_component\n'
                               '\n'
                               '\n'
                               'class MeshSocketTests(EmptyTreeTestCase):\n'
                               '    def create(self, type_name):\n'
                               '        return self.tree.nodes.new(type_name)\n'
                               '\n'
                               '    def box(self):\n'
                               "        box = self.create('SvBoxNodeMk2')\n"
                               "        box.mesh_output_mode = 'MESH'\n"
                               '        return box\n'
                               '\n'
                               '    def transfer(self, output, input_socket):\n'
                               '        if not input_socket.is_linked:\n'
                               '            self.tree.links.new(output, input_socket)\n'
                               '        prepare_input_data([output], [input_socket])\n'
                               '        return input_socket.sv_get(deepcopy=False)\n'
                               '\n'
                               '    def test_box_legacy_viewer_and_modes(self):\n'
                               '        box = self.box()\n'
                               "        viewer = self.create('SvMeshViewer')\n"
                               "        mesh_socket = box.outputs['Mesh']\n"
                               '        self.assertFalse(mesh_socket.hide)\n'
                               "        self.assertTrue(box.outputs['Vers'].hide)\n"
                               "        for name in ('vertices', 'edges', 'faces'):\n"
                               '            self.tree.links.new(mesh_socket, viewer.inputs[name])\n'
                               '        box.process()\n'
                               '        mesh = mesh_socket.sv_get()[0]\n'
                               '        self.assertIsInstance(mesh, SvMesh)\n'
                               '        self.assertEqual((len(mesh.vertices), len(mesh.edges), '
                               'len(mesh.faces)), (8, 12, 6))\n'
                               "        for name, component in (('vertices', 'VERTICES'), ('edges', "
                               "'EDGES'), ('faces', 'FACES')):\n"
                               '            self.assertEqual(self.transfer(mesh_socket, '
                               'viewer.inputs[name]), mesh_component([mesh], component))\n'
                               "        box.mesh_output_mode = 'COMPONENTS'\n"
                               '        self.assertTrue(mesh_socket.is_linked)\n'
                               '        self.assertFalse(mesh_socket.hide)\n'
                               "        self.assertFalse(box.outputs['Vers'].hide)\n"
                               "        box.mesh_output_mode = 'BOTH'\n"
                               "        self.assertFalse(box.outputs['Edgs'].hide)\n"
                               '\n'
                               '    def test_compose_decompose_and_nested(self):\n'
                               '        box = self.box()\n'
                               "        box.mesh_output_mode = 'BOTH'\n"
                               "        compose = self.create('SvMeshComposeNode')\n"
                               "        decompose = self.create('SvMeshDecomposeNode')\n"
                               "        viewer = self.create('SvMeshViewer')\n"
                               "        for src, dst in (('Vers', 'Vertices'), ('Edgs', 'Edges'), ('Pols', "
                               "'Faces')):\n"
                               '            self.tree.links.new(box.outputs[src], compose.inputs[dst])\n'
                               "        self.tree.links.new(compose.outputs['Mesh'], "
                               "decompose.inputs['Mesh'])\n"
                               "        self.tree.links.new(decompose.outputs['Faces'], "
                               "viewer.inputs['faces'])\n"
                               "        for mode in ('FLAT', 'NONE', 'JOIN'):\n"
                               '            box.correct_output = mode\n'
                               '            box.process()\n'
                               "            for src, dst in (('Vers', 'Vertices'), ('Edgs', 'Edges'), "
                               "('Pols', 'Faces')):\n"
                               '                self.transfer(box.outputs[src], compose.inputs[dst])\n'
                               '            compose.process()\n'
                               "            meshes = self.transfer(compose.outputs['Mesh'], "
                               "decompose.inputs['Mesh'])\n"
                               '            decompose.process()\n'
                               "            self.assertEqual(decompose.outputs['Faces'].sv_get(), "
                               "mesh_component(meshes, 'FACES'))\n"
                               '\n'
                               '    def test_reject_numeric_and_manual_override(self):\n'
                               '        box = self.box()\n'
                               "        viewer = self.create('SvMeshViewer')\n"
                               "        target = viewer.inputs['material_idx']\n"
                               "        self.tree.links.new(box.outputs['Mesh'], target)\n"
                               "        box.outputs['Mesh'].sv_set([SvMesh([[0, 0, 0]])])\n"
                               '        with self.assertRaises(ImplicitConversionProhibited):\n'
                               "            self.transfer(box.outputs['Mesh'], target)\n"
                               '        # Explicit semantic override also covers otherwise unrecognised '
                               'sockets.\n'
                               "        target.mesh_component = 'FACES'\n"
                               "        self.assertEqual(self.transfer(box.outputs['Mesh'], target), [[]])\n"
                               '\n'
                               '    def test_aliases_and_semantics(self):\n'
                               '        for kind, name, expected in (\n'
                               "                ('SvVerticesSocket', 'Verts A', 'VERTICES'),\n"
                               "                ('SvVerticesSocket', 'Vers', 'VERTICES'),\n"
                               "                ('SvStringsSocket', 'Polys A', 'FACES'),\n"
                               "                ('SvStringsSocket', 'Faces Cutter', 'FACES'),\n"
                               "                ('SvStringsSocket', 'EdgesA', 'EDGES'),\n"
                               "                ('SvStringsSocket', 'edges0', 'EDGES'),\n"
                               "                ('SvStringsSocket', 'edg_pol', 'FACES_OR_EDGES'),\n"
                               "                ('SvStringsSocket', 'EdgeMask', 'NONE'),\n"
                               "                ('SvStringsSocket', 'FaceData', 'NONE'),\n"
                               "                ('SvStringsSocket', 'Distance', 'NONE'),\n"
                               "                ('SvVerticesSocket', 'Direction', 'NONE')):\n"
                               '            with self.subTest(name=name):\n'
                               '                sock = SimpleNamespace(bl_idname=kind, name=name, '
                               "mesh_component='AUTO',\n"
                               '                                       '
                               "node=SimpleNamespace(bl_idname='TestNode'))\n"
                               '                self.assertEqual(component_for_socket(sock), expected)\n'
                               '\n'
                               '    def test_list_join(self):\n'
                               '        a, b = self.box(), self.box()\n'
                               "        join = self.create('ListJoinNode')\n"
                               "        out = self.create('SvMeshDecomposeNode')\n"
                               "        self.tree.links.new(a.outputs['Mesh'], join.inputs[0])\n"
                               '        join.sv_update()\n'
                               "        self.tree.links.new(b.outputs['Mesh'], join.inputs[1])\n"
                               '        join.sv_update()\n'
                               '        self.tree.links.new(join.outputs[0], out.inputs[0])\n'
                               '        a.process()\n'
                               '        b.process()\n'
                               "        self.transfer(a.outputs['Mesh'], join.inputs[0])\n"
                               "        self.transfer(b.outputs['Mesh'], join.inputs[1])\n"
                               '        join.process()\n'
                               '        result = self.transfer(join.outputs[0], out.inputs[0])\n'
                               '        self.assertEqual(len(result), 2)\n'
                               "        self.assertIs(result[0], a.outputs['Mesh'].sv_get()[0])\n"
                               "        self.assertIs(result[1], b.outputs['Mesh'].sv_get()[0])\n",
 'docs/nodes/modifier_change/mesh_compose.rst': 'Mesh Compose\n'
                                                '============\n'
                                                '\n'
                                                'Experimental node: combines legacy geometry components into '
                                                'a single Mesh socket.\n'
                                                'Each mesh is a value independent of Blender objects. '
                                                'Polygon sizes may vary.\n'
                                                '\n'
                                                'Inputs\n'
                                                '------\n'
                                                '\n'
                                                '* **Vertices**: Vertex coordinates, grouped by object.\n'
                                                '* **Edges**: Optional explicit edge indices.\n'
                                                '* **Faces**: Optional polygon indices, with at least three '
                                                'indices per face.\n'
                                                '\n'
                                                'Linked inputs must have matching object and group counts. '
                                                'No implicit list\n'
                                                'matching or automatic edge generation is performed. If only '
                                                'faces are supplied,\n'
                                                'the edge component is empty. Supply both inputs to preserve '
                                                'loose edges.\n'
                                                '\n'
                                                'Output\n'
                                                '------\n'
                                                '\n'
                                                '* **Mesh**: A list of mesh values, preserving object '
                                                'groups.\n'
                                                '\n'
                                                'Connect the Mesh output to a compatible Vertices, Edges or '
                                                'Faces input to\n'
                                                'extract that component automatically. Use '
                                                ':doc:`mesh_decompose` for explicit\n'
                                                'conversion. See the Box node for its experimental Mesh '
                                                'output mode.\n',
 'docs/nodes/modifier_change/mesh_decompose.rst': 'Mesh Decompose\n'
                                                  '==============\n'
                                                  '\n'
                                                  'Experimental node: extracts components from a Mesh '
                                                  'socket. Mesh objects remain\n'
                                                  'unchanged and the output lists can be modified '
                                                  'independently.\n'
                                                  '\n'
                                                  'Input\n'
                                                  '-----\n'
                                                  '\n'
                                                  '* **Mesh**: A list of mesh values (possibly nested).\n'
                                                  '\n'
                                                  'Outputs\n'
                                                  '-------\n'
                                                  '\n'
                                                  '* **Vertices**: Vertex coordinates.\n'
                                                  '* **Edges**: Explicit edge indices.\n'
                                                  '* **Faces**: Polygon indices.\n'
                                                  '\n'
                                                  'Object grouping is preserved. These outputs are ordinary '
                                                  'Sverchok Python lists.\n'
                                                  'The node does not infer missing edges or change topology. '
                                                  'See :doc:`mesh_compose`.\n'}

def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def replace(text, old, new, path):
    if text.count(old) != 1:
        raise RuntimeError(f'{path}: expected exactly one matching source block: {old[:120]!r}')
    return text.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--branch', default='feat/mesh-socket')
    parser.add_argument('--check', action='store_true', help='Validate edits without writing or creating a branch')
    parser.add_argument('--current-branch', action='store_true', help='Apply on the current clean branch instead of creating one')
    args = parser.parse_args()
    root = Path(git('rev-parse', '--show-toplevel'))
    os.chdir(root)
    if not (root / 'core/socket_conversions.py').exists() or not (root / 'nodes/generator/box_mk2.py').exists():
        raise RuntimeError('Run from a Sverchok repository.')
    if git('status', '--porcelain'):
        raise RuntimeError('Working tree is not clean. Commit or stash your changes first. Keep this script outside the repository.')
    edits = {}

    def edit(path, old, new):
        if path not in edits:
            edits[path] = (root / path).read_text(encoding='utf-8')
        edits[path] = replace(edits[path], old, new, path)

    for path, content in NEW_FILES.items():
        if (root / path).exists():
            raise RuntimeError(f'File already exists: {path}')
        edits[path] = content

    path = 'core/socket_conversions.py'
    edit(path, 'from sverchok.core.sv_custom_exceptions import ImplicitConversionProhibited\n',
         'from sverchok.core.sv_custom_exceptions import ImplicitConversionProhibited\n'
         'from sverchok.core.mesh_socket_conversions import (\n'
         '    MESH_SOCKET, convert_mesh_output, convert_to_mesh)\n')
    edit(path, '        # apply default conversion\n',
         '        # Mesh conversions depend on the receiving socket semantics.\n'
         '        if from_sock.bl_idname == MESH_SOCKET:\n'
         '            return convert_mesh_output(to_sock, source_data)\n'
         '        if to_sock.bl_idname == MESH_SOCKET:\n'
         '            return convert_to_mesh(to_sock, from_sock, source_data)\n\n'
         '        # apply default conversion\n')

    path = 'core/sockets.py'
    edit(path, 'from sverchok.utils.surface import SvSurface\n',
         'from sverchok.utils.surface import SvSurface\n'
         'from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh\n')
    edit(path, '    label: StringProperty()  # It will be drawn instead of name if given\n',
         '''    label: StringProperty()  # It will be drawn instead of name if given
    mesh_component: EnumProperty(
        name='Mesh Component',
        description='Component to extract from a connected Mesh socket',
        items=[('AUTO', 'Automatic', 'Infer from the receiving socket'),
               ('VERTICES', 'Vertices', 'Extract vertex coordinates'),
               ('EDGES', 'Edges', 'Extract explicit edge indices'),
               ('FACES', 'Faces', 'Extract polygon indices'),
               ('FACES_OR_EDGES', 'Faces or Edges', 'Prefer faces when present'),
               ('MESH', 'Mesh', 'Pass mesh values through a generic data socket'),
               ('NONE', 'None', 'Do not convert mesh data')],
        default='AUTO', update=process_from_socket)

    def _has_mesh_component_menu(self):
        other = self.other if not self.is_output and self.is_linked else None
        return (self.bl_idname in {'SvStringsSocket', 'SvVerticesSocket'}
                and other is not None and other.bl_idname == 'SvMeshSocket')

    def has_menu(self, context):
        return super().has_menu(context) or self._has_mesh_component_menu()

    def draw_menu_items(self, context, layout):
        super().draw_menu_items(context, layout)
        if self._has_mesh_component_menu():
            layout.prop(self, 'mesh_component')
''')
    # SvStringsSocket overrides draw_menu_items without calling super().
    edit(path, "        if self.can_wrap():\n            layout.prop(self, 'use_wrap')\n\n    def do_flat_topology(self, data):\n",
         "        if self.can_wrap():\n            layout.prop(self, 'use_wrap')\n"
         "        if self._has_mesh_component_menu():\n            layout.prop(self, 'mesh_component')\n\n"
         "    def do_flat_topology(self, data):\n")
    edit(path, 'STANDARD_TYPES = SIMPLE_DATA_TYPES + (SvCurve, SvSurface)\n',
         'STANDARD_TYPES = SIMPLE_DATA_TYPES + (SvCurve, SvSurface, SvMesh)\n')
    edit(path, 'class SvSurfaceSocket(NodeSocket, SvSocketCommon):\n',
         '''class SvMeshSocket(NodeSocket, SvSocketCommon):
    """Immutable mesh values, possibly grouped into nested lists."""
    bl_idname = 'SvMeshSocket'
    bl_label = 'Mesh Socket'
    color = (0.18, 0.65, 0.45, 1.0)

    def do_flatten(self, data):
        return flatten_data(data, 1, data_types=(SvMesh,))

    def do_graft(self, data):
        return graft_data(data, item_level=0, data_types=(SvMesh,))


class SvSurfaceSocket(NodeSocket, SvSocketCommon):
''')
    edit(path, '    SvSurfaceSocket, SvCurveSocket, SvScalarFieldSocket, SvVectorFieldSocket,\n',
         '    SvMeshSocket, SvSurfaceSocket, SvCurveSocket, SvScalarFieldSocket, SvVectorFieldSocket,\n')

    path = 'nodes/generator/box_mk2.py'
    edit(path, 'from sverchok.utils.modules.matrix_utils import matrix_apply_np\n',
         'from sverchok.utils.modules.matrix_utils import matrix_apply_np\n'
         'from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh\n')
    edit(path, "socket_names = ['Vertices', 'Edges', 'Polygons']\n",
         "socket_names = ['Vertices', 'Edges', 'Polygons']\n\n"
         "component_outputs = ('Vers', 'Edgs', 'Pols')\n\n"
         "def update_mesh_output_mode(node, context):\n"
         "    node.sync_mesh_outputs()\n"
         "    updateNode(node, context)\n")
    edit(path, '    def sv_init(self, context):\n',
         '''    mesh_output_mode: EnumProperty(
        name='Geometry Output',
        description='Choose which geometry sockets are visible',
        items=[('COMPONENTS', 'Components', 'Traditional Sverchok geometry sockets'),
               ('MESH', 'Mesh', 'One mesh socket'),
               ('BOTH', 'Both', 'Mesh and individual components')],
        default='COMPONENTS', update=update_mesh_output_mode)

    def sync_mesh_outputs(self):
        # Old .blend files may not have the new socket yet. Add it lazily
        # only when a mesh mode is requested; keep legacy socket identities.
        if 'Mesh' not in self.outputs and self.mesh_output_mode != 'COMPONENTS':
            self.outputs.new('SvMeshSocket', 'Mesh')
        for socket in self.outputs:
            wanted = (self.mesh_output_mode != 'COMPONENTS' if socket.name == 'Mesh'
                      else self.mesh_output_mode != 'MESH')
            # Never remove links or hide sockets that still have connections.
            hide = not wanted and not socket.is_linked
            if socket.hide != hide:
                socket.hide = hide

    def sv_update(self):
        self.sync_mesh_outputs()

    def sv_init(self, context):
''')
    edit(path, '        self.outputs.new(\'SvStringsSocket\', "Pols")\n',
         '        self.outputs.new(\'SvStringsSocket\', "Pols")\n'
         "        self.outputs.new('SvMeshSocket', 'Mesh').hide = True\n")
    edit(path, '        layout.prop(self, "origin", expand=True)\n',
         '        layout.prop(self, "origin", expand=True)\n'
         '        layout.prop(self, "mesh_output_mode")\n')
    edit(path, '        layout.prop_menu_enum(self, "origin", text="Origin")\n',
         '        layout.prop_menu_enum(self, "origin", text="Origin")\n'
         '        layout.prop_menu_enum(self, "mesh_output_mode", text="Geometry Output")\n')
    edit(path, '        flags = [s.is_linked for s in outputs]\n',
         '''        mesh_socket = outputs.get('Mesh')
        mesh_linked = mesh_socket is not None and mesh_socket.is_linked
        flags = [mesh_linked or outputs[name].is_linked for name in component_outputs]
        meshes_out = []
        legacy_linked = any(outputs[n].is_linked for n in component_outputs)
''')
    # The existing component code path remains unchanged. Construct mesh values
    # only if linked, before conversion to legacy Python lists.
    edit(path, "            if self.correct_output == 'FLAT':\n",
         '''            if mesh_linked and self.correct_output != 'JOIN':
                group = [SvMesh(v, e, p) for v, e, p in zip(v_obj, e_obj, p_obj)]
                if self.correct_output == 'FLAT':
                    meshes_out.extend(group)
                else:
                    meshes_out.append(group)

            if self.correct_output == 'FLAT':
''')
    edit(path, '                    v_obj, e_obj, p_obj = mesh_join_np(v_obj, e_obj, p_obj)\n',
         '                    v_obj, e_obj, p_obj = mesh_join_np(v_obj, e_obj, p_obj)\n'
         '                    if mesh_linked:\n'
         '                        meshes_out.append(SvMesh(v_obj, e_obj, p_obj))\n')
    edit(path, "        outputs['Pols'].sv_set(pols_out)\n",
         "        outputs['Pols'].sv_set(pols_out)\n"
         "        if mesh_linked:\n"
         "            mesh_socket.sv_set(meshes_out)\n")
    # Avoid building unused Python list geometry in Mesh-only mode: no component
    # output is read by downstream nodes, but keep the historical cache behavior
    # when any legacy output is actually linked.
    edit(path, "            if self.correct_output == 'FLAT':\n                extend_lists(\n",
         "            if self.correct_output == 'FLAT':\n"
         "                if mesh_linked and not legacy_linked:\n"
         "                    continue\n"
         "                extend_lists(\n")
    edit(path, '                append_lists(\n                    numpy_check([v_obj, e_obj, p_obj], output_numpy),\n',
         '                if mesh_linked and not legacy_linked:\n'
         '                    continue\n'
         '                append_lists(\n                    numpy_check([v_obj, e_obj, p_obj], output_numpy),\n')

    for path, spaces in [('menus/full_by_data_type.yaml', 8), ('menus/full_by_operations.yaml', 12)]:
        anchor = ' ' * spaces + '- SvMeshJoinNodeMK3\n'
        edit(path, anchor, anchor + ' ' * spaces + '- SvMeshComposeNode\n' + ' ' * spaces + '- SvMeshDecomposeNode\n')

    path = 'docs/nodes/generator/box_mk2.rst'
    edit(path, '**Simplify Output**:', '''**Geometry Output** (experimental): Components preserves the original sockets;
Mesh exposes a single geometry socket; Both exposes both representations.
Existing links remain connected and their sockets remain visible. In Mesh mode,
connect the Mesh output directly to a legacy Vertices, Edges or Faces input to
extract that component, or use :doc:`/nodes/modifier_change/mesh_decompose`.
The Mesh output preserves the selected object grouping and is independent of
Output NumPy settings. Legacy component conversions produce Python lists.

**Simplify Output**:''')

    # Verify all generated Python source before creating a branch or writing.
    for path, content in edits.items():
        if path.endswith('.py'):
            compile(content, path, 'exec')
    if args.check:
        print(f'Validated {len(edits)} file edits; no files or branches changed.')
        return
    if not args.current_branch:
        subprocess.run(['git', 'switch', '-c', args.branch], check=True)
    for path, content in edits.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8')
        print('Updated:', path)
    subprocess.run(['git', 'diff', '--check'], check=True)
    print('\nApplied mesh socket prototype; no commit or push was made.')
    print('Run: python3 tests/test_sv_mesh_core.py')
    print('Restart Blender and run the MeshSocketTests integration tests.')
    subprocess.run(['git', 'status', '--short'], check=True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
