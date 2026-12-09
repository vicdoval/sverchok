# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
from sverchok.node_tree import SverchCustomTreeNode
from sverchok.utils.mesh.mesh_transport import component_tree


class SvMeshDecomposeNode(SverchCustomTreeNode,bpy.types.Node):
    """Extract the original geometry components."""
    bl_idname = 'SvMeshDecomposeNode'
    bl_label = 'Mesh Decompose'
    bl_icon = 'MESH_DATA'

    def sv_init(self,context):
        self.inputs.new('SvMeshSocket','Mesh')
        self.outputs.new('SvVerticesSocket','Vertices')
        self.outputs.new('SvStringsSocket','Edges')
        self.outputs.new('SvStringsSocket','Faces')

    def process(self):
        data = self.inputs['Mesh'].sv_get(default=[],deepcopy=False)
        for socket in self.outputs:
            if socket.is_linked:
                socket.sv_set(component_tree(data,socket.name.lower()))


register,unregister = bpy.utils.register_classes_factory([SvMeshDecomposeNode])
