# SPDX-License-Identifier: GPL-3.0-or-later
"""Integration coverage for shipped Adaptive Polygons examples."""
import unittest
from pathlib import Path
import copy

import bpy
import numpy as np
import sverchok
from sverchok.core.update_system import UpdateTree
from sverchok.utils.sv_json_import import JSONImporter


EXAMPLES = (
    'Design/Adaptive_Voronoi_panel.json',
    'Design/Adaptive_per_face.json',
    'Introduction/Adaptive_Spread.json',
)


class AdaptivePolygonsExampleTests(unittest.TestCase):
    def setUp(self):
        self.tree = bpy.data.node_groups.new('Adaptive Polygons example CI',
                                            'SverchCustomTreeType')
        self.tree.sv_process = False
        self.original_objects = set(bpy.data.objects)
        self.original_texts = set(bpy.data.texts)

    def tearDown(self):
        bpy.data.node_groups.remove(self.tree)
        for obj in list(bpy.data.objects):
            if obj not in self.original_objects:
                bpy.data.objects.remove(obj, do_unlink=True)
        for text in list(bpy.data.texts):
            if text not in self.original_texts:
                bpy.data.texts.remove(text)

    def load_example(self, relative_path):
        self.tree.nodes.clear()
        path = Path(sverchok.__file__).resolve().parent / 'json_examples' / relative_path
        importer = JSONImporter.init_from_path(str(path))
        importer.import_into_tree(self.tree)
        self.assertFalse(importer.has_fails, importer.fail_massage)
        nodes = [n for n in self.tree.nodes if n.bl_idname == 'SvAdaptivePolygonsNodeMk3']
        self.assertTrue(nodes)
        # Evaluate the upstream graph and the Adaptive node, without creating
        # viewer objects or requiring optional scene materials.
        targets = set(nodes)
        pending = list(nodes)
        while pending:
            node = pending.pop()
            for socket in node.inputs:
                for link in socket.links:
                    source = link.from_node
                    if source not in targets:
                        targets.add(source)
                        pending.append(source)
        for n in list(self.tree.nodes):
            if n not in targets:
                self.tree.nodes.remove(n)
        for node in nodes:
            for name in ('Vertices','Edges','Polygons','FaceData',
                         'VertRecptIdx','EdgeRecptIdx','FaceRecptIdx'):
                sink = self.tree.nodes.new('NodeReroute')
                self.tree.links.new(node.outputs[name], sink.inputs[0])
        UpdateTree.reset_tree(self.tree)
        list(UpdateTree.main_update(self.tree))
        self.assertFalse([(n.name, n.get('US_error')) for n in targets
                          if n.get('US_error')])
        return nodes

    def snapshot(self, node):
        result = {name: copy.deepcopy(node.outputs[name].sv_get(deepcopy=False))
                  for name in ('Vertices','Edges','Polygons','FaceData',
                               'VertRecptIdx','EdgeRecptIdx','FaceRecptIdx')}
        self.assertGreater(sum(map(len, result['Vertices'])), 0)
        self.assertGreater(sum(map(len, result['Polygons'])), 0)
        for verts, edges, faces in zip(result['Vertices'],result['Edges'],result['Polygons']):
            coords = np.asarray(verts)
            self.assertEqual(coords.shape, (len(verts),3))
            self.assertTrue(np.isfinite(coords).all())
            for domain in (edges,faces):
                for row in domain:
                    self.assertTrue(all(0 <= i < len(verts) for i in row))
        return result

    def test_examples_import_and_backend_parity(self):
        for path in EXAMPLES:
            with self.subTest(example=path):
                for node in self.load_example(path):
                    # Validate the original saved configuration, including weld.
                    self.snapshot(node)
                    # Compare all pre-weld domains: welding can renumber or
                    # merge vertices differently near a distance threshold.
                    node.remove_doubles = False
                    node.output_numpy = False
                    node.output_numpy_topology = False
                    node.implementation = 'Mathutils'
                    node.process()
                    reference = self.snapshot(node)
                    for backend in ('NumPy','Auto'):
                        node.implementation = backend
                        node.process()
                        actual = self.snapshot(node)
                        self.assertEqual(len(actual['Vertices']),len(reference['Vertices']))
                        for a,b in zip(actual['Vertices'],reference['Vertices']):
                            np.testing.assert_allclose(a,b,atol=2e-5,rtol=2e-6)
                        for name in reference:
                            if name != 'Vertices':
                                self.assertEqual(actual[name],reference[name])
