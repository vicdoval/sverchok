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
from bpy.props import EnumProperty, FloatProperty, FloatVectorProperty, BoolProperty
import numpy as np
from sverchok.utils.nodes_mixins.mesh_transport import SvMeshTransportMixin, mesh_input_mode_property, mesh_output_mode_property
from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import updateNode, list_match_func, numpy_list_match_modes, numpy_list_match_func
from sverchok.utils.sv_itertools import recurse_f_level_control


def move_meshes(params, constant, matching_f):
    '''
    params are verts, movement vectors, strength
    - verts and  movement vectors should be list as [[[float, float, float],],] (Level 3)
    - Strength should be list as [[float, float, ..], [float, ..], ..] (Level 2)
    desired_levels = [3, 3, 2]
    constant are the function options (data that does not need to be matched)
    matching_f stands for list matching formula to use
    '''
    result = []
    match_mode, output_numpy = constant
    params = matching_f(params)

    local_match = numpy_list_match_func[match_mode]

    for props in zip(*params):
        verts, move_verts, strength = local_match([np.array(p) for p in props])
        verts_out = verts + move_verts * strength[:, np.newaxis]
        result.append(verts_out if output_numpy else verts_out.tolist())

    return result


class SvMoveNodeMk3(SvMeshTransportMixin, SverchCustomTreeNode, bpy.types.Node):
    """
    Triggers: Moves Vertices
    Tooltip: Moves vectors based in another vector set and a multipier factor

    """

    bl_idname = 'SvMoveNodeMk3'
    bl_label = 'Move'
    bl_icon = 'ORIENTATION_VIEW'
    sv_icon = 'SV_MOVE'


    movement_vectors: FloatVectorProperty(
        name='Movement Vect.', description='Base movement vector',
        size=3, default=(0, 0, 0),
        update=updateNode)

    strength: FloatProperty(
        name='Strength', description='Multiplyer of the movement vector',
        default=1.0, update=updateNode)

    list_match: EnumProperty(
        name="List Match",
        description="Behavior on different list lengths",
        items=numpy_list_match_modes, default="REPEAT",
        update=updateNode)

    output_numpy: BoolProperty(
        name='Output NumPy',
        description='Output NumPy arrays',
        default=False, update=updateNode)

    mesh_component_inputs = ('Vertices', None, None)
    mesh_input_mode: mesh_input_mode_property()
    mesh_component_outputs = ('Vertices', None, None)
    mesh_output_mode: mesh_output_mode_property()

    def sv_init(self, context):

        self.inputs.new('SvVerticesSocket', 'Vertices')
        self.inputs.new('SvVerticesSocket', 'Movement Vectors').prop_name = 'movement_vectors'
        self.inputs.new('SvStringsSocket', 'Strength').prop_name = 'strength'


        self.outputs.new('SvVerticesSocket', 'Vertices')
        self.init_mesh_input()
        self.init_mesh_output()


    def draw_buttons_ext(self, context, layout):
        self.draw_geometry_modes(layout)
        '''draw buttons on the N-panel'''
        layout.prop(self, 'output_numpy')
        layout.prop(self, 'list_match', expand=False)

    def rclick_menu(self, context, layout):
        layout.prop(self, 'output_numpy')
        layout.prop_menu_enum(self, "list_match", text="List Match")

    def migrate_from(self, old_node):
        self.strength = old_node.mult_

    def process(self):
        inputs, outputs = self.inputs, self.outputs

        if not any(s.is_linked for s in outputs):
            return

        result = []

        params = [si.sv_get(default=[[]], deepcopy=False)
                  for si in inputs if si.name != 'Mesh' and
                  not (si.name == 'Vertices' and self.uses_mesh_input())]

        matching_f = list_match_func[self.list_match]
        desired_levels = [3, 3, 2]
        ops = [self.list_match, self.output_numpy]

        if self.uses_mesh_input():
            self.deform_meshes(params, ops, move_meshes, matching_f, desired_levels)
        else:
            result = recurse_f_level_control(params, ops, move_meshes, matching_f, desired_levels)
            self.publish_geometry(result, None, None)

classes = [SvMoveNodeMk3]
register, unregister = bpy.utils.register_classes_factory(classes)
