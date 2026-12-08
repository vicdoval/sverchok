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

from math import radians

from mathutils import Vector, Matrix

import bpy
from bpy.props import StringProperty, EnumProperty, FloatVectorProperty

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.utils.nodes_mixins.mesh_socket import SvMeshSocketMixin, mesh_input_mode_property, mesh_output_mode_property
from sverchok.utils.mesh.sv_mesh_core.adapters import pack_components
from sverchok.data_structure import updateNode, match_long_repeat, zip_long_repeat

def mirror_vertex(vertices, vert_as):
    vert = []
    for i, vert_a in zip_long_repeat(vertices, vert_as):
        v = Vector(i)
        a = Vector(vert_a)
        vert.append((v + 2 * (a - v))[:])
    return vert

def mirror_axis_two_points(vertices, vert_as, vert_bs):
    vert = []
    for i, vert_a, vert_b in zip_long_repeat(vertices, vert_as, vert_bs):
        a = Vector(vert_a)
        b = Vector(vert_b)
        c = b - a
        v = Vector(i)
        #  Intersection point in vector A-B from point V
        pq = v - a
        w2 = pq - ((pq.dot(c) / c.length_squared) * c)
        x = v - w2

        mat = Matrix.Translation(2 * (v - w2 - v))
        mat_rot = Matrix.Rotation(radians(360), 4, c)
        vert.append(((mat @ mat_rot) @ v)[:])
    return vert

def mirror_axis_point_and_direction(vertices, verts, directions):
    vert_bs = [Vector(vert) + Vector(direction) for vert, direction in zip_long_repeat(verts, directions)]
    return mirror_axis_two_points(vertices, verts, vert_bs)

def mirror_plane_matrix(vertices, matrixes):
    vert = []
    if isinstance(matrixes, Matrix):
        matrixes = [matrixes]
    for i, matrix in zip_long_repeat(vertices, matrixes):
        eul = matrix.to_euler()
        normal = Vector((0.0, 0.0, 1.0))
        normal.rotate(eul)
        trans = Matrix.Translation(matrix.to_translation())
        transminus = Matrix.Translation(matrix.to_translation()*-1)
        v = transminus @ Vector(i)
        r = v.reflect(normal)
        vert.append((trans @ r)[:])
    return vert

def mirror_plane_point_and_normal(vertices, points, normals):
    vert = []
    for i, point, normal in zip_long_repeat(vertices, points, normals):
        center = Vector(point)
        n = Vector(normal)
        v = Vector(i)
        r = (v - center).reflect(n) + center
        vert.append(r[:])
    return vert

def mirror_axis_coordinate(vertex, axis):
    x,y,z = vertex
    if axis == 'X':
        return x, -y, -z
    elif axis == 'Y':
        return -x, y, -z
    elif axis == 'Z':
        return -x, -y, z

def mirror_plane_coordinate(vertex, plane):
    x, y, z = vertex
    if plane == 'XY':
        return x, y, -z
    elif plane == 'XZ':
        return x, -y, z
    elif plane == 'YZ':
        return -x, y, z

class SvMirrorNodeMk2(SvMeshSocketMixin, SverchCustomTreeNode, bpy.types.Node):
    '''
    Triggers: mirror
    Tooltip: Mirror vertices around a point, axis or a plane
    '''
    bl_idname = 'SvMirrorNodeMk2'
    bl_label = 'Mirror Mk2'
    bl_icon = 'MOD_MIRROR'

    def mode_change(self, context):
        mode = self.mode

        self.inputs['Vert A'].hide_safe = (mode not in ['VERTEX', 'AXIS2P', 'AXISPD', 'PLANE_N'])
        self.inputs['Vert B'].hide_safe = (mode != 'AXIS2P')
        self.inputs['Plane'].hide_safe = (mode != 'PLANE_M')
        self.inputs['Normal'].hide_safe = (mode != 'PLANE_N')
        self.inputs['Direction'].hide_safe = (mode != 'AXISPD')

        updateNode(self, context)

    modes = [
        ("VERTEX", "Vertex", "Mirror around vertex", 1),
        ("AXIS2P", "Axis by 2 points", "Mirror around axis defined by two points", 2),
        ("COORDINATE_AXIS", "Coordinate Axis", "Mirror around coordinate axis (X, Y, Z)", 3),
        ("AXISPD", "Axis by point and direction", "Mirror around axis defined by a point and a direction", 4),
        ("PLANE_M", "Plane by matrix", "Mirror around a plane defined by a matrix", 5),
        ("PLANE_N", "Plane by normal and point", "Mirror around a plane defined by a normal and a point", 6),
        ("COORDINATE_PLANE", "Coordinate plane", "Mirror around coordinate plane (XY, YZ, XZ)", 7)
    ]

    mode : EnumProperty(name="Mode", description="mode",
                          default='VERTEX', items=modes,
                          update=mode_change)

    axes = [
            ("X", "X", "X axis", 0),
            ("Y", "Y", "Y axis", 1),
            ("Z", "Z", "Z axis", 2)
        ]

    axis : EnumProperty(name = "Axis", description = "Coordinate axis to mirror around",
                        default = 'Z', items = axes,
                        update = updateNode)

    planes = [
            ("XY", "XY", "XY plane", 0),
            ("YZ", "YZ", "YZ plane", 1),
            ("XZ", "XZ", "XZ plane", 2)
        ]

    plane : EnumProperty(name = "Plane", description = "Coordinate plane to mirror around",
                        default = 'XY', items = planes,
                        update = updateNode)

    vert_a : FloatVectorProperty(
            name = "A",
            description = "Vertex A",
            default = (0.0, 0.0, 0.0),
            precision = 3,
            update = updateNode)

    vert_b : FloatVectorProperty(
            name = "B",
            description = "Vertex B",
            default = (0.1, 0.0, 0.0),
            precision = 3,
            update = updateNode)

    normal : FloatVectorProperty(
            name = "Normal",
            description = "Plane normal",
            default = (0.0, 0.0, 0.1),
            precision = 3,
            update = updateNode)

    direction : FloatVectorProperty(
            name = "Direction",
            description = "Axis direction",
            default = (0.0, 0.0, 0.1),
            precision = 3,
            update = updateNode)

    mesh_component_inputs = ('Vertices',)
    mesh_component_outputs = ('Vertices',)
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

    def sv_init(self, context):
        self.inputs.new('SvVerticesSocket', "Vertices")
        self.inputs.new('SvVerticesSocket', "Vert A").prop_name = 'vert_a'
        self.inputs.new('SvVerticesSocket', "Vert B").prop_name = 'vert_b'
        self.inputs.new('SvMatrixSocket', "Plane")
        self.inputs.new('SvVerticesSocket', "Normal").prop_name = 'normal'
        self.inputs.new('SvVerticesSocket', "Direction").prop_name = 'direction'
        self.outputs.new('SvVerticesSocket', "Vertices")
        self.init_mesh_input()
        self.init_mesh_output()
        self.mode_change(context)

    def draw_buttons(self, context, layout):
        layout.prop(self, "mode", text='')
        if self.mode == 'COORDINATE_AXIS':
            layout.prop(self, "axis", expand=True)
        elif self.mode == 'COORDINATE_PLANE':
            layout.prop(self, "plane", expand=True)

    def process(self):
        if not any(s.is_linked for s in self.outputs):
            return

        native = self.uses_mesh_input()
        meshes = list(self.iter_input_meshes()) if native else []
        vertices = [m.vertices.tolist() for m in meshes] if native else self.inputs['Vertices'].sv_get(default=[])
        if native and not meshes:
            self.outputs['Mesh'].sv_set([])
            self.outputs['Vertices'].sv_set([])
            return
        vert_A = self.inputs['Vert A'].sv_get(default=[[[0.0, 0.0, 0.0]]])
        vert_B = self.inputs['Vert B'].sv_get(default=[[[1.0, 0.0, 0.0]]])
        plane = self.inputs['Plane'].sv_get(default=[[Matrix()]])
        normal = self.inputs['Normal'].sv_get(default=[[[0.0, 0.0, 1.0]]])
        direction = self.inputs['Direction'].sv_get(default=[[[0.0, 0.0, 1.0]]])

        # Include mesh references in object matching so every result keeps
        # its own topology even when parameters replicate input objects.
        source = meshes if native else vertices
        def apply(func, *args):
            params = match_long_repeat([source, *args])
            points = []
            result = []
            for item, *arguments in zip(*params):
                v = item.vertices.tolist() if native else item
                transformed = func(v, *arguments) if len(v) else v
                points.append(transformed)
                if native:
                    if len(transformed) != len(v):
                        raise ValueError('Mirror changed vertex count; use Components for vertex replication')
                    result.append(item.with_vertices(transformed))
            return points, result

        if self.mode == 'VERTEX':
            points, result = apply(mirror_vertex, vert_A)
        elif self.mode == 'AXIS2P':
            points, result = apply(mirror_axis_two_points, vert_A, vert_B)
        elif self.mode == 'AXISPD':
            points, result = apply(mirror_axis_point_and_direction, vert_A, direction)
        elif self.mode == 'PLANE_M':
            points, result = apply(mirror_plane_matrix, plane)
        elif self.mode == 'PLANE_N':
            points, result = apply(mirror_plane_point_and_normal, vert_A, normal)
        elif self.mode == 'COORDINATE_AXIS':
            points, result = apply(lambda vs: [mirror_axis_coordinate(v, self.axis) for v in vs])
        else:
            points, result = apply(lambda vs: [mirror_plane_coordinate(v, self.plane) for v in vs])
        if self.mesh_output_linked():
            self.outputs['Mesh'].sv_set(result if native else pack_components(points))
        self.outputs['Vertices'].sv_set(points)


def register():
    bpy.utils.register_class(SvMirrorNodeMk2)


def unregister():
    bpy.utils.unregister_class(SvMirrorNodeMk2)

