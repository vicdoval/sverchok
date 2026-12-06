# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
from sverchok.node_tree import SverchCustomTreeNode
from sverchok.utils.mesh.sv_mesh_core.mesh import mesh_component


class SvMeshDecomposeNode(SverchCustomTreeNode, bpy.types.Node):
    """Extract legacy components from mesh values without changing groups."""
    bl_idname = 'SvMeshDecomposeNode'
    bl_label = 'Mesh Decompose'
    bl_icon = 'MESH_DATA'

    def sv_init(self, context):
        self.inputs.new('SvMeshSocket', 'Mesh')
        self.outputs.new('SvVerticesSocket', 'Vertices')
        self.outputs.new('SvStringsSocket', 'Edges')
        self.outputs.new('SvStringsSocket', 'Faces')

    def process(self):
        if not any(s.is_linked for s in self.outputs):
            return
        meshes = self.inputs['Mesh'].sv_get(deepcopy=False, default=[])
        for socket in self.outputs:
            if socket.is_linked:
                socket.sv_set(mesh_component(meshes, socket.name.upper()))


register, unregister = bpy.utils.register_classes_factory([SvMeshDecomposeNode])
