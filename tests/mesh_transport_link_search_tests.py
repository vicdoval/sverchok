# SPDX-License-Identifier: GPL-3.0-or-later
"""Native Mesh link search must expose only compatible, opt-in variants."""
import unittest
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.utils.sv_link_search import (
    SocketInfo, connection_score, configure_node, find_socket, is_mesh_variant,
)
from sverchok.ui.sv_link_search import collect_node_type


class MeshTransportLinkSearchTests(EmptyTreeTestCase):
    def test_explicit_mesh_boundaries(self):
        mesh_out = SocketInfo('Mesh','SvMeshSocket',True)
        mesh_in = SocketInfo('Mesh','SvMeshSocket',False)
        generic_in = SocketInfo('Data','SvStringsSocket',False,semantic='generic')
        generic_out = SocketInfo('Data','SvStringsSocket',True,semantic='generic',generic_output=True)
        self.assertEqual(connection_score(mesh_out,mesh_in),0)
        self.assertIsNone(connection_score(mesh_out,generic_in))
        self.assertIsNone(connection_score(generic_out,mesh_in))

    def test_native_variants_create_visible_sockets(self):
        self.tree.sv_process = False
        for kind,expected in (
                ('SvPlaneNodeMk3',{('Mesh',True)}),
                ('SvMoveNodeMk3',{('Mesh',False),('Mesh',True)}),
                ('SvBBoxNodeMk3',{('Mesh',False),('Mesh',True)}),
                ('SvMergeByDistanceNumpyNode',{('Mesh',False),('Mesh',True)})):
            with self.subTest(kind=kind):
                entries = collect_node_type(kind)
                native = [entry for entry in entries if is_mesh_variant(entry.settings)]
                self.assertEqual({(entry.socket.name,entry.socket.is_output) for entry in native},expected)
                self.assertTrue(all(entry.socket.socket_type=='SvMeshSocket' for entry in native))
                self.assertTrue(any(not is_mesh_variant(entry.settings) for entry in entries))
                node = self.tree.nodes.new(kind)
                for entry in native:
                    configure_node(node,entry.settings)
                    sock = find_socket(node,entry.socket)
                    self.assertIsNotNone(sock)
                    self.assertFalse(sock.hide)

    def test_analyzer_operation_and_mesh_mode(self):
        entries = collect_node_type('SvComponentAnalyzerNode')
        mesh_entries = [entry for entry in entries if entry.socket.socket_type=='SvMeshSocket']
        self.assertTrue(mesh_entries)
        for entry in mesh_entries:
            settings = dict(entry.settings)
            self.assertEqual(settings['mesh_input_mode'],'MESH')
            self.assertIn('mode',settings)
            self.assertTrue(any(key.endswith('_mode') and key!='mesh_input_mode' for key in settings))
