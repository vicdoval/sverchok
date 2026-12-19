# SPDX-License-Identifier: GPL-3.0-or-later
"""Native node adapter tests; run in Blender using Sverchok's test runner."""
import numpy as np
from unittest.mock import patch

from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.modules.space_colonization import SpaceColonization
from sverchok.utils.testing import EmptyTreeTestCase


class SpaceColonizationNodeTests(EmptyTreeTestCase):
    def make_node(self, outputs):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvSpaceColonizationNode')
        for name in ('Attractors', 'Root Points'):
            src = self.tree.nodes.new('NodeReroute')
            self.tree.links.new(src.outputs[0], node.inputs[name])
        for name in outputs:
            sink = self.tree.nodes.new('NodeReroute')
            self.tree.links.new(node.outputs[name], sink.inputs[0])
        node.implementation = 'NUMPY'
        node.branch_length = .1
        node.kill_distance = .07
        return node

    def test_grouping_and_matrix_socket(self):
        names = ('Vertices', 'Edges', 'Parent Index', 'Generation', 'Radii',
                 'Tips Mask', 'Tip Matrices', 'Stop Reason', 'Remaining Attractors')
        node = self.make_node(names)
        clouds = [[[0,0,.3]], [], [[3,0,.3]]]
        roots = [[[0,0,0]], [[0,0,0]], [[3,0,0]]]
        sv_set_socket(node.inputs['Attractors'], clouds)
        sv_set_socket(node.inputs['Root Points'], roots)
        for numpy_output in (False, True):
            node.output_numpy = numpy_output
            node.process()
            verts = node.outputs['Vertices'].sv_get()
            self.assertEqual(len(verts), 3)
            np.testing.assert_allclose(verts[0], [[0,0,0],[0,0,.1],[0,0,.2],[0,0,.3]], atol=1e-6)
            self.assertEqual(len(verts[1]), 0)
            np.testing.assert_allclose(verts[2], [[3,0,0],[3,0,.1],[3,0,.2],[3,0,.3]], atol=1e-6)
            parents = node.outputs['Parent Index'].sv_get()
            np.testing.assert_array_equal(parents[0], [-1,0,1,2])
            self.assertEqual(node.outputs['Stop Reason'].sv_get(),
                             [['all_attractors_reached'],['empty_input'],['all_attractors_reached']])
            mats = node.outputs['Tip Matrices'].sv_get()
            self.assertEqual(len(mats), 2)
            for m in mats:
                self.assertAlmostEqual(m.determinant(), 1, places=6)
            self.assertEqual(isinstance(verts[0], np.ndarray), numpy_output)

    def test_matching_and_lazy_outputs(self):
        node = self.make_node(['Vertices'])
        sv_set_socket(node.inputs['Attractors'], [[[0,0,.3]], [[0,0,.4]]])
        sv_set_socket(node.inputs['Root Points'], [[[0,0,0]]])
        with patch.object(SpaceColonization, 'tip_matrices', side_effect=AssertionError), \
                patch.object(SpaceColonization, 'radii', side_effect=AssertionError):
            for mode, count in (('SHORT',1),('REPEAT',2),('CYCLE',2)):
                node.list_match = mode
                node.process()
                self.assertEqual(len(node.outputs['Vertices'].sv_get()), count)
