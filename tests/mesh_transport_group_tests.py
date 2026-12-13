# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh group interface, shared data and JSON dependency round trip."""
import json
import bpy
import numpy as np
from sverchok.core.update_system import SearchTree
from sverchok.core.group_update_system import GroupUpdateTree
from sverchok.utils.sv_json_export import JSONExporter
from sverchok.utils.sv_json_import import JSONImporter
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportGroupTests(EmptyTreeTestCase):
    def make_subtree(self):
        tree = bpy.data.node_groups.new('Mesh transport group','SvGroupTree')
        self.addCleanup(self.remove_subtree,tree)
        with tree.init_tree():
            for direction in ('INPUT','OUTPUT'):
                if bpy.app.version >= (4,0):
                    tree.interface.new_socket(name='Mesh',in_out=direction,socket_type='SvMeshSocket')
                else:
                    sockets = tree.inputs if direction == 'INPUT' else tree.outputs
                    sockets.new('SvMeshSocket','Mesh')
            inp = tree.nodes.new('NodeGroupInput')
            out = tree.nodes.new('NodeGroupOutput')
            move = tree.nodes.new('SvMoveNodeMk3')
            move.mesh_input_mode = 'MESH'
            move.mesh_output_mode = 'MESH'
            move.movement_vectors = (0,0,2)
            connect(tree,inp,'Mesh',move,'Mesh')
            connect(tree,move,'Mesh',out,'Mesh')
        return tree

    def remove_subtree(self,tree):
        GroupUpdateTree.reset_tree(tree)
        bpy.data.node_groups.remove(tree,do_unlink=True)

    def build(self,tree):
        tree.sv_process = False
        plane = tree.nodes.new('SvPlaneNodeMk3')
        plane.name = 'Source'
        plane.mesh_output_mode = 'MESH'
        group = tree.nodes.new('SvGroupTreeNode')
        group.name = 'Group'
        group.group_tree = self.make_subtree()
        group.sv_update()
        self.assertEqual(group.inputs['Mesh'].bl_idname,'SvMeshSocket')
        self.assertEqual(group.outputs['Mesh'].bl_idname,'SvMeshSocket')
        decompose = tree.nodes.new('SvMeshDecomposeNode')
        decompose.name = 'Result'
        connect(tree,plane,'Mesh',group,'Mesh')
        connect(tree,group,'Mesh',decompose,'Mesh')
        sink = tree.nodes.new('NodeReroute')
        connect(tree,decompose,'Vertices',sink,sink.inputs[0].name)

    def check(self,tree):
        search = SearchTree(tree)
        for node in search.sort_nodes(set(tree.nodes)):
            search.update_node(node,suppress=False)
        plane,group,decompose = (tree.nodes[n] for n in ('Source','Group','Result'))
        a = plane.outputs['Mesh'].sv_get()[0]
        b = group.outputs['Mesh'].sv_get()[0]
        self.assertIs(a.edges,b.edges)
        self.assertIs(a.faces,b.faces)
        np.testing.assert_allclose(b.vertices,np.asarray(a.vertices)+[0,0,2])
        self.assertIs(b.vertices,decompose.outputs['Vertices'].sv_get()[0])

    def test_group_interface_and_evaluation(self):
        self.build(self.tree)
        self.check(self.tree)

    def test_group_json_roundtrip(self):
        self.build(self.tree)
        payload = json.loads(json.dumps(JSONExporter.get_tree_structure(self.tree)))
        before = set(bpy.data.node_groups)
        try:
            with self.temporary_node_tree('Imported Mesh group') as restored:
                importer = JSONImporter(payload)
                importer.import_into_tree(restored,print_log=False)
                self.assertFalse(importer.has_fails,importer.fail_massage)
                self.check(restored)
        finally:
            for tree in set(bpy.data.node_groups)-before:
                if tree.bl_idname == 'SvGroupTree':
                    self.remove_subtree(tree)
