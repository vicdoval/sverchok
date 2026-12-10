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
# from mathutils import Vector
from bpy.props import EnumProperty, BoolProperty

from sverchok.utils.nodes_mixins.mesh_transport import SvMeshTransportMixin, mesh_input_mode_property, mesh_output_mode_property
from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import updateNode, repeat_last_for_length
from sverchok.data_structure import match_long_repeat as mlrepeat
from sverchok.utils.sv_bmesh_utils import bmesh_from_pydata
from sverchok.utils.nodes_mixins.sockets_config import ModifierNode


def flip_from_mask(mask, geom, reverse):
    """
    this mode expects a mask list with an element corresponding to each polygon
    """
    verts, edges, faces = geom
    mask_matched = repeat_last_for_length(mask, len(faces))
    b_faces = []
    for m, face in zip(mask_matched, faces):
        mask_val = bool(m) if not reverse else not bool(m)
        b_faces.append(face if mask_val else face[::-1])

    return verts, edges, b_faces


def flip_to_match_1st(geom, reverse):
    """
    this mode expects all faces to be coplanar, else you need to manually generate a flip mask.
    """
    verts, edges, faces = geom
    b_faces = []
    bm = bmesh_from_pydata(verts, faces=faces, normal_update=True)
    bm.faces.ensure_lookup_table()
    Direction = bm.faces[0].normal
    for face in bm.faces:
        close = (face.normal - Direction).length < 0.004
        flip = close if not reverse else not close
        poly = [i.index for i in face.verts]
        b_faces.append(poly if flip else poly[::-1])

    bm.free()
    return verts, edges, b_faces


class SvFlipNormalsNode(SvMeshTransportMixin, ModifierNode, SverchCustomTreeNode, bpy.types.Node):
    ''' Flip face normals '''
    bl_idname = 'SvFlipNormalsNode'
    bl_label = 'Flip Normals'
    bl_icon = 'OUTLINER_OB_EMPTY'
    sv_icon = 'SV_FLIP_NORMALS'

    mode_options = [(mode, mode, '', idx) for idx, mode in enumerate(['mask', 'match'])]

    selected_mode: EnumProperty(
        items=mode_options, description="offers flip options", default="match", update=updateNode)

    reverse: BoolProperty(update=updateNode)


    mesh_component_inputs = ('Vertices', 'Edges', 'Polygons')
    mesh_component_outputs = ('Vertices', 'Edges', 'Polygons')
    mesh_input_mode: mesh_input_mode_property()
    mesh_output_mode: mesh_output_mode_property()

    def sv_init(self, context):
        self.inputs.new('SvVerticesSocket', "Vertices")
        self.inputs.new('SvStringsSocket', 'Edges')
        self.inputs.new('SvStringsSocket', 'Polygons')
        self.inputs.new('SvStringsSocket', 'Mask')

        self.outputs.new('SvVerticesSocket', 'Vertices')
        self.outputs.new('SvStringsSocket', 'Edges')
        self.outputs.new('SvStringsSocket', 'Polygons')
        self.init_mesh_input()
        self.init_mesh_output()

    def draw_buttons(self, context, layout):
        r = layout.row(align=True)
        r1 = r.split(factor=0.35)
        r1.prop(self, 'reverse', text='reverse', toggle=True)
        r2 = r1.split().row()
        r2.prop(self, "selected_mode", expand=True)

    def draw_buttons_ext(self, context, layout):
        self.draw_geometry_modes(layout)
        self.draw_buttons(context, layout)

    def process(self):

        if not (self.mesh_output_linked() or any(self.outputs[idx].is_linked for idx in range(3))):
            return

        vertices_s, edges_s, faces_s = self.read_geometry(defaults=([[]], [[]], [[]]), flatten=True)
        if self.uses_mesh_input() and not vertices_s:
            for socket in self.outputs:
                if socket.is_linked:
                    socket.sv_set([])
            return

        geom = [[], [], []]

        if self.selected_mode == 'mask':
            mask_s = self.inputs['Mask'].sv_get(default=[[True]], deepcopy=False)
            for *single_geom, mask in zip(*mlrepeat([vertices_s, edges_s, faces_s, mask_s])):
                for idx, d in enumerate(flip_from_mask(mask, single_geom, self.reverse)):
                    geom[idx].append(d)

        elif self.selected_mode == 'match':
            for single_geom in zip(*mlrepeat([vertices_s, edges_s, faces_s])):
                for idx, d in enumerate(flip_to_match_1st(single_geom, self.reverse)):
                    geom[idx].append(d)

        self.set_output(geom)


    def set_output(self, geom):
        self.publish_geometry(*geom)


def register():
    bpy.utils.register_class(SvFlipNormalsNode)


def unregister():
    bpy.utils.unregister_class(SvFlipNormalsNode)
