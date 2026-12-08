# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.modules.polygon_utils import areas_from_polygons, areas_from_polygons_numpy


class AreaNumpyTests(EmptyTreeTestCase):
    def test_kernel_parity(self):
        v = [[0,0,0],[1,0,0],[1,1,1],[0,1,0],[-1,0,0]]
        for f in ([[0,1,2],[0,2,3]], [[0,1,2,3],[0,0,0,0]],
                  [[0,1,2],[0,1,2,3]], [[0,1,2,3,4]], []):
            np.testing.assert_allclose(areas_from_polygons_numpy(v,f),
                                       areas_from_polygons(v,f),rtol=2e-6,atol=1e-7)
        f = np.array([[0,1,2,3]])
        coords = np.array(v,dtype=np.float64)
        coords.setflags(write=False)
        f.setflags(write=False)
        np.testing.assert_allclose(areas_from_polygons_numpy(coords,f),
                                   areas_from_polygons(v,f),rtol=2e-6)

    def test_grouped_and_ungrouped(self):
        self.tree.sv_process = False
        for numpy in (False,True):
            node = self.tree.nodes.new('SvAreaNodeMK2')
            v = [[0,0,0],[1,0,0],[1,1,1],[0,1,0]]
            f = [[0,1,2],[0,2,3],[0,0,0]]
            if numpy:
                v,f = np.asarray(v),np.asarray(f)
            def link(name,data):
                src = self.tree.nodes.new('NodeReroute')
                self.tree.links.new(src.outputs[0],node.inputs[name])
                sv_set_socket(node.inputs[name],data)
            link('vertices',[v])
            link('polygons',[f])
            link('groups_id',[[2,None]])  # deliberately shorter than faces
            for out in node.outputs:
                sink = self.tree.nodes.new('NodeReroute')
                self.tree.links.new(out,sink.inputs[0])
            for grouped in (False,True):
                node.sum_faces = grouped
                node.use_numpy = False
                node.process()
                ref = [s.sv_get() for s in node.outputs]
                node.use_numpy = True
                node.process()
                np.testing.assert_allclose(node.outputs['area'].sv_get(),ref[0],rtol=2e-6)
                self.assertEqual(node.outputs['groups_id'].sv_get(),ref[1])
            node.sum_faces = True
            sv_set_socket(node.inputs['polygons'],[[[0,1,2],[0,2,3],[99,99,99]]])
            node.use_numpy = False
            node.process()
            ref = node.outputs['area'].sv_get()
            node.use_numpy = True
            node.process()
            np.testing.assert_allclose(node.outputs['area'].sv_get(),ref,rtol=2e-6)
