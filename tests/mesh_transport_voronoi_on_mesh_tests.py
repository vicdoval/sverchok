# SPDX-License-Identifier: GPL-3.0-or-later
"""Voronoi On Mesh retains its site data and original index domains."""
import unittest
import copy
from mathutils import Matrix
from sverchok.dependencies import scipy
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.mesh_transport import SvMesh
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect
from sverchok.tests.mesh_boolean_fixtures import box_grid


@unittest.skipIf(scipy is None,'SciPy required')
class MeshTransportVoronoiOnMeshTests(EmptyTreeTestCase):
    def source(self,node,name,data):
        src = self.tree.nodes.new('NodeReroute')
        connect(self.tree,src,src.outputs[0].name,node,name)
        sv_set_socket(node.inputs[name],data)

    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_cells_and_site_alignment(self):
        self.tree.sv_process = False
        v,f = box_grid(n=1)
        v = v.tolist()
        mesh = SvMesh(v,[],f)
        original = copy.deepcopy((v,f))
        sites = [[-.3,-.25,-.2],[.3,.25,.2],[-.2,.3,.2],[.2,-.3,.3],[.05,.1,-.35]]
        for mode in ('VOLUME','SURFACE'):
            for join in ('KEEP','SPLIT_SITES'):
                results = []
                for native in (False,True):
                    node = self.tree.nodes.new('SvVoronoiOnMeshNodeMK5')
                    node.voronoi_mode = mode
                    node.results_objects_join_mode = 'RESULTS_OBJECTS_JOIN_MODE_'+join
                    node.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
                    node.mesh_output_mode = 'BOTH' if native else 'COMPONENTS'
                    if native:
                        self.source(node,'Mesh',[mesh])
                        self.sink(node,'Mesh')
                    else:
                        self.source(node,'vertices',[v])
                        self.source(node,'polygons',[f])
                    self.source(node,'voronoi_sites',[sites])
                    names = ('vertices','edges','polygons','sites_idx','matrices',
                             'verticesOuterMasks','edgesOuterMasks','polygonsOuterMasks')
                    for name in names:
                        self.sink(node,name)
                    node.process()
                    data = {name:node.outputs[name].sv_get() for name in names}
                    results.append(data)
                    self.assertGreater(len(data['vertices']),0)
                    if native:
                        out = node.outputs['Mesh'].sv_get()
                        self.assertEqual(len(out),len(data['vertices']))
                        for i,m in enumerate(out):
                            for component,name in zip((m.vertices,m.edges,m.faces),names):
                                self.assertIs(component,data[name][i])
                            for row in (*m.edges,*m.faces):
                                self.assertTrue(all(0 <= j < len(m.vertices) for j in row))
                            for component,name in ((m.vertices,'verticesOuterMasks'),
                                                   (m.edges,'edgesOuterMasks'),
                                                   (m.faces,'polygonsOuterMasks')):
                                self.assertEqual(len(component),len(data[name][i]))
                def canonical(data):
                    records = []
                    for i,verts in enumerate(data['vertices']):
                        coords = [tuple(round(float(x),5) for x in v) for v in verts]
                        edges = sorted((tuple(sorted(coords[j] for j in row)), mask)
                                       for row,mask in zip(data['edges'][i],data['edgesOuterMasks'][i]))
                        faces = sorted((tuple(sorted(coords[j] for j in row)),mask)
                                       for row,mask in zip(data['polygons'][i],data['polygonsOuterMasks'][i]))
                        records.append((sorted(zip(coords,data['verticesOuterMasks'][i])),edges,faces))
                    return sorted(records)
                self.assertEqual(canonical(results[0]),canonical(results[1]))
                self.assertEqual(results[0]['sites_idx'],results[1]['sites_idx'])
                self.assertEqual(results[0]['matrices'],results[1]['matrices'])
                self.assertEqual((v,f),original)
