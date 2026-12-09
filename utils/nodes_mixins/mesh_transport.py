# SPDX-License-Identifier: GPL-3.0-or-later
"""Small, opt-in adapter. No component representation changes."""
from bpy.props import EnumProperty
from sverchok.data_structure import updateNode
from sverchok.utils.mesh.mesh_transport import compose_meshes, component_tree, map_meshes
from sverchok.utils.sv_itertools import recurse_f_level_control

_ROLES = ('vertices','edges','faces')


def _update_input(node,context):
    node._sync_geometry(node.inputs,node.mesh_component_inputs,node.mesh_input_mode)
    updateNode(node,context)


def _update_output(node,context):
    node._sync_geometry(node.outputs,node.mesh_component_outputs,node.mesh_output_mode)
    updateNode(node,context)


def mesh_input_mode_property():
    return EnumProperty(name='Geometry Input',items=[
        ('COMPONENTS','Components','Traditional sockets'),
        ('MESH','Mesh','One geometry socket')],
        default='COMPONENTS',update=_update_input)


def mesh_output_mode_property():
    return EnumProperty(name='Geometry Output',items=[
        ('COMPONENTS','Components','Traditional sockets'),
        ('MESH','Mesh','One geometry socket'),
        ('BOTH','Both','Both representations')],
        default='COMPONENTS',update=_update_output)


class SvMeshTransportMixin:
    mesh_component_inputs = ()
    mesh_component_outputs = ()

    @staticmethod
    def _sync_geometry(sockets,names,mode):
        if 'Mesh' not in sockets and mode != 'COMPONENTS':
            sockets.new('SvMeshSocket','Mesh')
        for name in (*[n for n in names if n is not None],'Mesh'):
            socket = sockets.get(name)
            if socket is not None:
                visible = mode != 'COMPONENTS' if name == 'Mesh' else mode != 'MESH'
                hide = not visible and not socket.is_linked
                if socket.hide != hide:
                    socket.hide = hide

    def init_mesh_input(self):
        self.inputs.new('SvMeshSocket','Mesh').hide = True

    def init_mesh_output(self):
        self.outputs.new('SvMeshSocket','Mesh').hide = True

    def sv_update(self):
        if self.mesh_component_inputs:
            self._sync_geometry(self.inputs,self.mesh_component_inputs,self.mesh_input_mode)
        if self.mesh_component_outputs:
            self._sync_geometry(self.outputs,self.mesh_component_outputs,self.mesh_output_mode)
        super().sv_update()

    def uses_mesh_input(self):
        socket = self.inputs.get('Mesh')
        return bool(socket is not None and socket.is_linked and
                    (self.mesh_input_mode == 'MESH' or not any(
                        self.inputs[name].is_linked for name in self.mesh_component_inputs if name)))

    def mesh_output_linked(self):
        socket = self.outputs.get('Mesh')
        return bool(socket is not None and socket.is_linked)

    def read_mesh_components(self,*,flatten=False):
        data = self.inputs['Mesh'].sv_get(default=[],deepcopy=False)
        return {name:component_tree(data,role,flatten=flatten)
                for name,role in zip(self.mesh_component_inputs,_ROLES) if name}

    def read_geometry(self,*,defaults=([],[],[]),flatten=False):
        if self.uses_mesh_input():
            components = self.read_mesh_components(flatten=flatten)
            return tuple(components[name] if name else None for name in self.mesh_component_inputs)
        return tuple(self.inputs[name].sv_get(default=default,deepcopy=False) if name else None
                     for name,default in zip(self.mesh_component_inputs,defaults))

    def publish_geometry(self,vertices,edges,faces):
        if self.mesh_output_linked():
            self.outputs['Mesh'].sv_set(compose_meshes(vertices,edges,faces))
        for name,value in zip(self.mesh_component_outputs,(vertices,edges,faces)):
            if name:
                self.outputs[name].sv_set(value)

    def deform_meshes(self,params,options,kernel,matching,levels):
        meshes = self.inputs['Mesh'].sv_get(default=[],deepcopy=False)
        # Reuse the same recursive matcher. Mesh leaves are atomic at level 1.
        def apply(values,constant,match):
            aligned = match(values)
            source = aligned[0]
            if not len(source):
                return []
            result = kernel([[mesh.vertices for mesh in source],*aligned[1:]],constant,
                            lambda args: args)
            return [mesh.with_vertices(vertices) for mesh,vertices in zip(source,result)]
        result = recurse_f_level_control([meshes,*params],options,apply,matching,[1,*levels[1:]]) if meshes else []
        if self.mesh_output_linked():
            self.outputs['Mesh'].sv_set(result)
        if self.outputs['Vertices'].is_linked:
            self.outputs['Vertices'].sv_set(component_tree(result,'vertices'))

    @property
    def sv_internal_links(self):
        links = list(super().sv_internal_links)
        if 'Mesh' in self.inputs and 'Mesh' in self.outputs:
            links.append((self.inputs['Mesh'],self.outputs['Mesh']))
        return links

    def draw_geometry_modes(self,layout):
        if self.mesh_component_inputs:
            layout.prop(self,'mesh_input_mode')
        if self.mesh_component_outputs:
            layout.prop(self,'mesh_output_mode')
