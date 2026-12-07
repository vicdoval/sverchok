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

import bpy
from bpy.props import FloatProperty, BoolProperty
import bmesh

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import updateNode, Vector_generate, repeat_last
from sverchok.utils.sv_bmesh_utils import bmesh_from_pydata, pydata_from_bmesh
from sverchok.utils.nodes_mixins.sockets_config import ModifierNode
from sverchok.utils.nodes_mixins.mesh_socket import (
    SvMeshSocketMixin, mesh_input_mode_property, mesh_output_mode_property)


def wireframe(vertices, faces, t, self):
    if not faces or not vertices:
        return False

    if len(faces[0]) == 2:
        return False

    bm = bmesh_from_pydata(vertices, [], faces, normal_update=True)
    bmesh.ops.wireframe(
        bm, faces=bm.faces[:],
        thickness=t,
        offset=self.offset,
        use_replace=self.replace,
        use_boundary=self.boundary,
        use_even_offset=self.even_offset,
        use_relative_offset=self.relative_offset)

    result = pydata_from_bmesh(bm)
    bm.free()
    return result


class SvWireframeNode(SvMeshSocketMixin, ModifierNode, SverchCustomTreeNode, bpy.types.Node):
    '''wf Wireframe Modif.'''
    bl_idname = 'SvWireframeNode'
    bl_label = 'Wireframe'
    bl_icon = 'MOD_WIREFRAME'

    thickness: FloatProperty(
        name='thickness', description='The depth or size of the wireframes',
        default=0.01, min=0.0, update=updateNode)

    offset: FloatProperty(
        name='offset', description='offset',
        default=0.01, min=0.0, update=updateNode)

    replace: BoolProperty(
        name='replace', description='Replace original',
        default=True, update=updateNode)

    even_offset: BoolProperty(
        name='even_offset', description='Maintain thickness by adjusting for sharp corners',
        default=True, update=updateNode)

    relative_offset: BoolProperty(
        name='relative_offset', description='Longer edges will be thicker',
        default=False, update=updateNode)

    boundary: BoolProperty(
        name='boundary', description='Creates wireframes on mesh island boundaries',
        default=True, update=updateNode)

    mesh_component_inputs = ('vertices', 'polygons')
    mesh_component_outputs = ('vertices', 'edges', 'polygons')
    mesh_input_mode: mesh_input_mode_property()
    mesh_output_mode: mesh_output_mode_property()

    def sv_update(self):
        self.sync_mesh_inputs()
        self.sync_mesh_outputs()
        super().sv_update()

    def sv_init(self, context):
        self.inputs.new('SvStringsSocket', 'thickness').prop_name = 'thickness'
        self.inputs.new('SvStringsSocket', 'Offset').prop_name = 'offset'
        self.inputs.new('SvVerticesSocket', 'vertices')
        self.inputs.new('SvStringsSocket', 'polygons')

        self.outputs.new('SvVerticesSocket', 'vertices')
        self.outputs.new('SvStringsSocket', 'edges')
        self.outputs.new('SvStringsSocket', 'polygons')
        self.init_mesh_input()
        self.init_mesh_output()

    @property
    def sv_internal_links(self):
        links = [(self.inputs['vertices'], self.outputs[0]),
                 (self.inputs['polygons'], self.outputs[2])]
        if 'Mesh' in self.inputs and 'Mesh' in self.outputs:
            links.append((self.inputs['Mesh'], self.outputs['Mesh']))
        return links

    def draw_buttons(self, context, layout):
        layout.prop(self, 'boundary', text="Boundary")
        layout.prop(self, 'even_offset', text="Offset even")
        layout.prop(self, 'relative_offset', text="Offset relative")
        layout.prop(self, 'replace', text="Replace")

    def draw_buttons_ext(self, context, layout):
        layout.prop(self, 'mesh_input_mode')
        layout.prop(self, 'mesh_output_mode')

    def rclick_menu(self, context, layout):
        layout.prop_menu_enum(self, 'mesh_input_mode', text='Geometry Input')
        layout.prop_menu_enum(self, 'mesh_output_mode', text='Geometry Output')

    def process(self):
        inputs, outputs = self.inputs, self.outputs

        use_mesh = self.uses_mesh_input()
        if not (use_mesh or all(inputs[name].is_linked for name in self.mesh_component_inputs)):
            return
        poly_or_edge_linked = (outputs['edges'].is_linked or outputs['polygons'].is_linked)
        if not (self.mesh_output_linked() or (outputs['vertices'].is_linked and poly_or_edge_linked)):
            return

        if use_mesh:
            vertices, _, polys = self.mesh_input_pydata()
            verts = Vector_generate(vertices)
        else:
            verts = Vector_generate(inputs['vertices'].sv_get())
            polys = inputs['polygons'].sv_get()
        thickness = inputs['thickness'].sv_get()[0]

        verts_out = []
        edges_out = []
        polys_out = []
        for v, p, t in zip(verts, polys, repeat_last(thickness)):
            res = wireframe(v, p, t, self)
            if not res:
                # The kernel is face-based; unsupported objects have no
                # wireframe geometry. Keep object alignment in both modes.
                res = ([], [], [])

            verts_out.append(res[0])
            edges_out.append(res[1])
            polys_out.append(res[2])

        self.write_geometry_components(verts_out, edges_out, polys_out)


def register():
    bpy.utils.register_class(SvWireframeNode)


def unregister():
    bpy.utils.unregister_class(SvWireframeNode)
