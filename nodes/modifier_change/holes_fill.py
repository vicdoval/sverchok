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
from bpy.props import IntProperty
import bmesh

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import updateNode, dataCorrect, zip_long_repeat
from sverchok.utils.sv_bmesh_utils import bmesh_from_pydata, pydata_from_bmesh
from sverchok.utils.nodes_mixins.sockets_config import ModifierNode
from sverchok.utils.nodes_mixins.mesh_socket import (
    SvMeshSocketMixin, mesh_input_mode_property, mesh_output_mode_property)


def fill_holes(vertices, edges, s, correct_normals):

    if not len(edges):
        return vertices, [], []
    if not len(vertices):
        return False

    if len(edges[0]) != 2:
        return False

    bm = bmesh_from_pydata(vertices, edges, [])

    bmesh.ops.holes_fill(bm, edges=bm.edges[:], sides=s)
    if correct_normals:
        bm.normal_update()
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    verts, edges, faces = pydata_from_bmesh(bm)
    bm.clear() #remember to clear geometry before return
    bm.free()
    return (verts, edges, faces)


class SvFillHolesNodeMK2(SvMeshSocketMixin, ModifierNode, SverchCustomTreeNode, bpy.types.Node):
    '''Fills holes'''
    bl_idname = 'SvFillsHoleNodeMK2'
    bl_label = 'Fill Holes'
    bl_icon = 'OUTLINER_OB_EMPTY'
    sv_icon = 'SV_FILL_HOLES'

    sides: IntProperty(
        name='Sides',
        description='Number of sides that will be collapsed to polygon',
        min=3,
        default=4,
        update=updateNode,
    )
    
    correct_normals : bpy.props.BoolProperty(
        name = "Correct normals",
        default = True,
        description="Make sure that all normals of generated meshes point outside",
        update = updateNode,
    )
    
    invert_normals: bpy.props.BoolProperty(
        name="Invert normals",
        description="Invert normals after Correct Normals",
        default=False,
        update=updateNode,
    )

    mesh_component_inputs = ('vertices', 'edges')
    mesh_component_outputs = ('vertices', 'edges', 'polygons')
    mesh_input_mode: mesh_input_mode_property()
    mesh_output_mode: mesh_output_mode_property()

    def sv_update(self):
        self.sync_mesh_inputs()
        self.sync_mesh_outputs()
        super().sv_update()

    def sv_init(self, context):
        self.inputs.new('SvVerticesSocket', 'vertices')
        self.inputs.new('SvStringsSocket', 'edges')
        self.inputs.new('SvStringsSocket', 'Sides').prop_name = 'sides'

        self.outputs.new('SvVerticesSocket', 'vertices')
        self.outputs.new('SvStringsSocket', 'edges')
        self.outputs.new('SvStringsSocket', 'polygons')
        self.init_mesh_input()
        self.init_mesh_output()

    @property
    def sv_internal_links(self):
        links = [(self.inputs[0], self.outputs[0]), (self.inputs[1], self.outputs[1])]
        if 'Mesh' in self.inputs and 'Mesh' in self.outputs:
            links.append((self.inputs['Mesh'], self.outputs['Mesh']))
        return links
    
    def draw_buttons(self, context, layout):
        box = layout.box()
        box.prop(self, "correct_normals",)
        box.prop(self, "invert_normals",)
        pass

    def draw_buttons_ext(self, context, layout):
        layout.prop(self, 'mesh_input_mode')
        layout.prop(self, 'mesh_output_mode')
        box = layout
        box.prop(self, "correct_normals",)
        box.prop(self, "invert_normals",)
        pass

    def rclick_menu(self, context, layout):
        layout.prop_menu_enum(self, 'mesh_input_mode', text='Geometry Input')
        layout.prop_menu_enum(self, 'mesh_output_mode', text='Geometry Output')

    def process(self):

        use_mesh = self.uses_mesh_input()
        if not (use_mesh or all(self.inputs[name].is_linked for name in self.mesh_component_inputs)):
            return
        if use_mesh:
            verts, edges, _ = self.mesh_input_pydata()
            if not verts:
                self.write_geometry_components([], [], [])
                return
        else:
            verts = dataCorrect(self.inputs['vertices'].sv_get(deepcopy=False))
            edges = dataCorrect(self.inputs['edges'].sv_get(deepcopy=False))
        sides = self.inputs['Sides'].sv_get(deepcopy=False)[0]
        verts_out = []
        edges_out = []
        polys_out = []

        for v, e, s in zip_long_repeat(verts, edges, sides):
            res = fill_holes(v, e, int(s), self.correct_normals)
            if not res:
                return
            new_verts, new_edges, new_faces = res

            if self.invert_normals:
                new_faces = [list(reversed(face)) for face in new_faces]

            verts_out.append(new_verts)
            edges_out.append(new_edges)
            polys_out.append(new_faces)

        self.write_geometry_components(verts_out, edges_out, polys_out)
        pass

classes = [SvFillHolesNodeMK2]
register, unregister = bpy.utils.register_classes_factory(classes)