# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
from sverchok.node_tree import SverchCustomTreeNode
from sverchok.utils.mesh.sv_mesh_core.mesh import compose_meshes


class SvMeshComposeNode(SverchCustomTreeNode, bpy.types.Node):
    """Compose vertices, optional edges and faces into mesh values."""
    bl_idname = 'SvMeshComposeNode'
    bl_label = 'Mesh Compose'
    bl_icon = 'MESH_DATA'

    def sv_init(self, context):
        self.inputs.new('SvVerticesSocket', 'Vertices')
        self.inputs.new('SvStringsSocket', 'Edges')
        self.inputs.new('SvStringsSocket', 'Faces')
        self.outputs.new('SvMeshSocket', 'Mesh')

    def process(self):
        if not self.outputs['Mesh'].is_linked:
            return
        vertices = self.inputs['Vertices'].sv_get(deepcopy=False, default=[])
        edges = self.inputs['Edges'].sv_get(deepcopy=False, default=None)
        faces = self.inputs['Faces'].sv_get(deepcopy=False, default=None)
        self.outputs['Mesh'].sv_set(compose_meshes(vertices, edges, faces))


register, unregister = bpy.utils.register_classes_factory([SvMeshComposeNode])
