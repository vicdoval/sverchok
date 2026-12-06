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

from itertools import chain

import bpy
from sverchok.node_tree import SverchCustomTreeNode
from sverchok.utils.nodes_mixins.mesh_socket import (
    SvMeshSocketMixin, mesh_output_mode_property, mesh_input_mode_property)
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh
from sverchok.data_structure import zip_long_repeat
from sverchok.utils.nodes_mixins.sockets_config import ModifierLiteNode


class SvDeleteLooseNode(SvMeshSocketMixin, ModifierLiteNode, SverchCustomTreeNode, bpy.types.Node):
    '''Delete vertices not used in face or edge'''

    bl_idname = 'SvDeleteLooseNode'
    bl_label = 'Delete Loose'
    sv_icon = 'SV_DELETE_LOOSE'

    mesh_component_outputs = ('Vertices', 'PolyEdge')
    mesh_output_mode: mesh_output_mode_property()
    mesh_component_inputs = ('Vertices', 'PolyEdge')
    mesh_input_mode: mesh_input_mode_property()

    def sv_update(self):
        self.sync_mesh_inputs()
        self.sync_mesh_outputs()
        super().sv_update()

    @property
    def sv_internal_links(self):
        links = super().sv_internal_links
        if 'Mesh' in self.inputs and 'Mesh' in self.outputs:
            links.append((self.inputs['Mesh'], self.outputs['Mesh']))
        return links

    def sv_init(self, context):
        self.inputs.new('SvVerticesSocket', 'Vertices')
        self.inputs.new('SvStringsSocket', 'PolyEdge')

        self.outputs.new('SvVerticesSocket', 'Vertices')
        self.outputs.new('SvStringsSocket', 'PolyEdge')
        self.outputs.new('SvStringsSocket', 'VertsMask')
        self.init_mesh_input()
        self.init_mesh_output()

    def draw_buttons_ext(self, context, layout):
        layout.prop(self, 'mesh_input_mode')
        layout.prop(self, 'mesh_output_mode')

    def rclick_menu(self, context, layout):
        layout.prop_menu_enum(self, 'mesh_input_mode', text='Geometry Input')
        layout.prop_menu_enum(self, 'mesh_output_mode', text='Geometry Output')

    def process(self):
        
        # older versions of this node do not have a vertsmask socket. This upgrades them silently
        if not self.outputs.get('VertsMask'):
            self.outputs.new('SvStringsSocket', 'VertsMask')
        
        use_mesh = self.uses_mesh_input()
        if not (use_mesh or all(self.inputs[name].is_linked for name in self.mesh_component_inputs)):
            return
        if not any(s.is_linked for s in self.outputs):
            return
        if use_mesh:
            verts, poly_edge = [], []
            for mesh in self.iter_input_meshes():
                verts.append(mesh.vertices.tolist())
                poly_edge.append(mesh.edges.tolist() + mesh.faces.to_list())
        else:
            verts = self.inputs['Vertices'].sv_get(deepcopy=False)
            poly_edge = self.inputs['PolyEdge'].sv_get(deepcopy=False)
        verts_out = []
        verts_mask_out = []
        poly_edge_out = []
        if len(poly_edge) and len(poly_edge[0]) and len(poly_edge[0][0]) == 2:
            self.outputs['PolyEdge'].label = "Edges"
        else:
            self.outputs['PolyEdge'].label = "Polygons"

        for ve, pe in (zip_long_repeat(verts, poly_edge) if len(verts) and len(poly_edge) else []):

            indx = set(chain.from_iterable(pe))
            verts_out.append([v for i, v in enumerate(ve) if i in indx])
            verts_mask_out.append([True if i in indx else False for i, v in enumerate(ve)])
            v_index = dict([(j, i) for i, j in enumerate(sorted(indx))])
            poly_edge_out.append([list(map(lambda n:v_index[n], p)) for p in pe])

        if self.outputs['Vertices'].is_linked:
            self.outputs['Vertices'].sv_set(verts_out)
        self.outputs['PolyEdge'].sv_set(poly_edge_out)
        if self.mesh_output_linked():
            self.outputs['Mesh'].sv_set([SvMesh(v, [r for r in rows if len(r) == 2],
                                                 [r for r in rows if len(r) >= 3])
                                         for v, rows in zip(verts_out, poly_edge_out)])
        if self.outputs['VertsMask'].is_linked:
            self.outputs['VertsMask'].sv_set(verts_mask_out)


def register():
    bpy.utils.register_class(SvDeleteLooseNode)


def unregister():
    bpy.utils.unregister_class(SvDeleteLooseNode)
