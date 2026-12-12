# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-operand adapter for Boolean nodes. Kernels receive their usual V/F."""
from bpy.props import EnumProperty
from sverchok.data_structure import updateNode
from sverchok.utils.mesh.mesh_transport import iter_meshes
from sverchok.utils.nodes_mixins.mesh_transport import SvMeshTransportMixin


def update_boolean_input(node, context):
    node.sync_boolean_inputs()
    updateNode(node, context)


def boolean_input_mode_property():
    return EnumProperty(name='Geometry Input', items=[
        ('COMPONENTS','Components','Traditional vertex and face inputs'),
        ('MESH','Mesh','One Mesh socket per operand')],
        default='COMPONENTS',update=update_boolean_input)


class SvBooleanMeshTransportMixin(SvMeshTransportMixin):
    boolean_vertex_name = 'Verts'
    boolean_face_name = 'Polys'

    def operand_names(self, suffix):
        return (f'{self.boolean_vertex_name} {suffix}',
                f'{self.boolean_face_name} {suffix}', f'Mesh {suffix}')

    def sync_boolean_inputs(self):
        for suffix in ('A','B','Nested'):
            vname, fname, mname = self.operand_names(suffix)
            active = self.nest_objs == (suffix == 'Nested')
            mesh = self.inputs.get(mname)
            if mesh is None and self.mesh_input_mode == 'MESH':
                mesh = self.inputs.new('SvMeshSocket',mname)
            for name in (vname,fname):
                socket = self.inputs.get(name)
                if socket is not None:
                    socket.hide = (not active or self.mesh_input_mode == 'MESH') and not socket.is_linked
            if mesh is not None:
                mesh.hide = (not active or self.mesh_input_mode != 'MESH') and not mesh.is_linked

    def sv_update(self):
        super().sv_update()
        if self.mesh_input_mode == 'MESH' or 'Mesh A' in self.inputs:
            self.sync_boolean_inputs()

    def draw_boolean_modes(self, layout):
        layout.prop(self,'mesh_input_mode')
        self.draw_geometry_modes(layout)

    def read_operand(self, suffix, default=...):
        vname, fname, mname = self.operand_names(suffix)
        mesh = self.inputs.get(mname)
        if mesh is not None and mesh.is_linked and (
                self.mesh_input_mode == 'MESH' or not (
                    self.inputs[vname].is_linked or self.inputs[fname].is_linked)):
            values = list(iter_meshes(mesh.sv_get(default=[],deepcopy=False)))
            return [m.vertices for m in values], [m.faces for m in values]
        if default is ...:
            return self.inputs[vname].sv_get(), self.inputs[fname].sv_get()
        return self.inputs[vname].sv_get(default=default), self.inputs[fname].sv_get(default=default)

    def nested_mesh_links(self, links):
        if 'Mesh Nested' in self.inputs and 'Mesh' in self.outputs:
            return [*links,(self.inputs['Mesh Nested'],self.outputs['Mesh'])]
        return links
