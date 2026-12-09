# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
from sverchok.node_tree import SverchCustomTreeNode
from sverchok.utils.mesh.mesh_transport import compose_meshes


class SvMeshComposeNode(SverchCustomTreeNode,bpy.types.Node):
    """Wrap existing geometry components."""
    bl_idname = 'SvMeshComposeNode'
    bl_label = 'Mesh Compose'
    bl_icon = 'MESH_DATA'

    def sv_init(self,context):
        self.inputs.new('SvVerticesSocket','Vertices')
        self.inputs.new('SvStringsSocket','Edges')
        self.inputs.new('SvStringsSocket','Faces')
        self.outputs.new('SvMeshSocket','Mesh')

    def process(self):
        if self.outputs['Mesh'].is_linked:
            v,e,f = (self.inputs[name].sv_get(default=default,deepcopy=False)
                     for name,default in (('Vertices',[]),('Edges',None),('Faces',None)))
            self.outputs['Mesh'].sv_set(compose_meshes(v,e,f))


register,unregister = bpy.utils.register_classes_factory([SvMeshComposeNode])
