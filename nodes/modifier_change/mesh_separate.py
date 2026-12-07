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
from bpy.props import EnumProperty, BoolProperty

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import zip_long_repeat, updateNode
from sverchok.utils.nodes_mixins.sockets_config import ModifierNode
from sverchok.utils.mesh.separate_loose_mesh_mk2 import separate_mesh_selected, resolve_backend


class SvSeparateMeshNodeMk2(ModifierNode, SverchCustomTreeNode, bpy.types.Node):
    """Separate Loose mesh parts"""
    bl_idname = 'SvSeparateMeshNodeMk2'
    bl_label = 'Separate Loose Parts'
    bl_icon = 'OUTLINER_OB_EMPTY'
    sv_icon = 'SV_SEPARATE_LOOSE_PARTS'

    backend: EnumProperty(
        name='Backend',
        items=[('PYTHON', 'Python', 'Union/find without optional dependencies'),
               ('NUMPY', 'NumPy', 'Vectorized connected components'),
               ('NUMBA', 'Numba', 'Compiled union/find, Python fallback if unavailable')],
        default='NUMPY', update=updateNode)

    numpy_output: BoolProperty(
        name='NumPy Output', description='Output independent NumPy arrays for geometry and indices; ragged polygons remain lists',
        default=False, update=updateNode)

    def sv_init(self, context):
        for sockets in (self.inputs, self.outputs):
            sockets.new('SvVerticesSocket', 'Vertices')
            sockets.new('SvStringsSocket', 'Edges')
            sockets.new('SvStringsSocket', 'Polygons')
        for name in ('Vertex Indices', 'Edge Indices', 'Polygon Indices', 'Mesh Index'):
            self.outputs.new('SvStringsSocket', name)

    def draw_buttons(self, context, layout):
        layout.prop(self, 'backend', text='')
        if self.backend != 'PYTHON' and resolve_backend(self.backend) != self.backend:
            layout.label(text='Using Python fallback')

    def draw_buttons_ext(self, context, layout):
        layout.prop(self, 'numpy_output')

    def process(self):
        linked = tuple(s.is_linked for s in self.outputs)
        if not any(linked):
            return
        vertices = self.inputs['Vertices'].sv_get(deepcopy=False, default=[])
        edges = self.inputs['Edges'].sv_get(deepcopy=False, default=[[]])
        polygons = self.inputs['Polygons'].sv_get(deepcopy=False, default=[[]])
        result = [[] for _ in self.outputs]
        if len(vertices):
            backend = resolve_backend(self.backend)
            for mesh_index, (v, e, p) in enumerate(zip_long_repeat(
                    vertices, edges if len(edges) else [[]],
                    polygons if len(polygons) else [[]])):
                parts, count = separate_mesh_selected(
                    v, e, p, backend=backend, outputs=linked[:6],
                    numpy_output=self.numpy_output)
                for out, data in zip(result, parts):
                    out.extend(data)
                if linked[-1]:
                    result[-1].extend([[mesh_index] for _ in range(count)])
        for socket, data in zip(self.outputs, result):
            if socket.is_linked:
                socket.sv_set(data)


def register():
    bpy.utils.register_class(SvSeparateMeshNodeMk2)


def unregister():
    bpy.utils.unregister_class(SvSeparateMeshNodeMk2)
