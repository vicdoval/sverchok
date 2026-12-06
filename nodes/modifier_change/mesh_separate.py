# ##### BEGIN GPL LICENSE BLOCK #####
#
#  This program is free software; you can redistribute it and/or
#  modify it under the terms of the GNU General Public License
#  as published by the Free Software Foundation; either version 2
#  of the License, or (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program; if not, write to the Free Software Foundation,
#  Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
#
# ##### END GPL LICENSE BLOCK #####

import collections

import bpy

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import zip_long_repeat
from sverchok.utils.nodes_mixins.sockets_config import ModifierLiteNode
from sverchok.utils.mesh.separate_loose_mesh import separate_loose_mesh
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh
from sverchok.utils.nodes_mixins.mesh_socket import (
    SvMeshSocketMixin, mesh_input_mode_property, mesh_output_mode_property)


class SvSeparateMeshNode(SvMeshSocketMixin, ModifierLiteNode, SverchCustomTreeNode, bpy.types.Node):
    '''Separate Loose mesh parts'''
    bl_idname = 'SvSeparateMeshNode'
    bl_label = 'Separate Loose Parts'
    bl_icon = 'OUTLINER_OB_EMPTY'
    sv_icon = 'SV_SEPARATE_LOOSE_PARTS'

    mesh_component_inputs = ('Vertices', 'Poly Egde')
    mesh_component_outputs = ('Vertices', 'Poly Egde')
    mesh_input_mode: mesh_input_mode_property()
    mesh_output_mode: mesh_output_mode_property()

    def sv_update(self):
        self.sync_mesh_inputs()
        self.sync_mesh_outputs()
        super().sv_update()

    def draw_buttons_ext(self, context, layout):
        layout.prop(self, 'mesh_input_mode')
        layout.prop(self, 'mesh_output_mode')

    def rclick_menu(self, context, layout):
        layout.prop_menu_enum(self, 'mesh_input_mode', text='Geometry Input')
        layout.prop_menu_enum(self, 'mesh_output_mode', text='Geometry Output')

    @property
    def sv_internal_links(self):
        links = super().sv_internal_links
        if 'Mesh' in self.inputs and 'Mesh' in self.outputs:
            links.append((self.inputs['Mesh'], self.outputs['Mesh']))
        return links

    def sv_init(self, context):
        self.inputs.new('SvVerticesSocket', 'Vertices')
        self.inputs.new('SvStringsSocket', 'Poly Egde')

        self.outputs.new('SvVerticesSocket', 'Vertices')
        self.outputs.new('SvStringsSocket', 'Poly Egde')
        self.init_mesh_input()
        self.init_mesh_output()

    def process(self):
        if not any(s.is_linked for s in self.outputs):
            return
        if self.uses_mesh_input():
            # The combined legacy socket also accepts mixed edge/face rows.
            # Do not discard explicit edges when a mesh contains faces.
            geometry = ((mesh.vertices.tolist(), mesh.edges.tolist() + mesh.faces.to_list())
                        for mesh in self.iter_input_meshes())
        else:
            verts = self.inputs['Vertices'].sv_get(deepcopy=False)
            poly = self.inputs['Poly Egde'].sv_get(deepcopy=False, default=[[]])
            geometry = zip_long_repeat(verts, poly or [[]])

        verts_out = []
        poly_edge_out = []
        meshes_out = []
        mesh_linked = self.mesh_output_linked()
        for ve, pe in geometry:
            vo, po, _ = separate_loose_mesh(ve, pe, include_isolated=True)
            verts_out.extend(vo)
            poly_edge_out.extend(po)
            if mesh_linked:
                meshes_out.extend(SvMesh(v, [row for row in rows if len(row) == 2],
                                         [row for row in rows if len(row) >= 3])
                                  for v, rows in zip(vo, po))

        self.outputs['Vertices'].sv_set(verts_out)
        self.outputs['Poly Egde'].sv_set(poly_edge_out)
        if mesh_linked:
            self.outputs['Mesh'].sv_set(meshes_out)


def register():
    bpy.utils.register_class(SvSeparateMeshNode)


def unregister():
    bpy.utils.unregister_class(SvSeparateMeshNode)
