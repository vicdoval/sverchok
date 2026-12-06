# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared UI and input selection for hybrid geometry nodes.

Concrete nodes declare their RNA properties using these factories so the
properties are visible to Blender and Sverchok's JSON serializer.
"""
from bpy.props import EnumProperty

from sverchok.data_structure import updateNode
from sverchok.utils.mesh.sv_mesh_core.adapters import iter_meshes, mesh_components, pack_components


# Branch development default. RNA defaults remain COMPONENTS so old .blend
# nodes with unset properties retain their original layout.
NEW_NODE_GEOMETRY_MODE = 'MESH'


def _update_output(node, context):
    node.sync_mesh_outputs()
    updateNode(node, context)


def _update_input(node, context):
    node.sync_mesh_inputs()
    updateNode(node, context)


def mesh_output_mode_property():
    return EnumProperty(
        name='Geometry Output',
        description='Choose which geometry sockets are visible',
        items=[('COMPONENTS', 'Components', 'Traditional Sverchok geometry sockets'),
               ('MESH', 'Mesh', 'One mesh socket'),
               ('BOTH', 'Both', 'Mesh and individual components')],
        default='COMPONENTS', update=_update_output)


def mesh_input_mode_property():
    return EnumProperty(
        name='Geometry Input',
        description='Select the preferred geometry representation',
        items=[('COMPONENTS', 'Components', 'Individual geometry components'),
               ('MESH', 'Mesh', 'One mesh socket')],
        default='COMPONENTS', update=_update_input)


def _sync_sockets(sockets, component_names, mode):
    # Old saved nodes may not contain Mesh. Never change legacy identities,
    # ordering, or links. Non-geometry sockets are outside this policy.
    if 'Mesh' not in sockets and mode != 'COMPONENTS':
        sockets.new('SvMeshSocket', 'Mesh')
    for name in (*component_names, 'Mesh'):
        socket = sockets.get(name)
        if socket is None:
            continue
        wanted = mode != 'COMPONENTS' if name == 'Mesh' else mode != 'MESH'
        hide = not wanted and not socket.is_linked
        if socket.hide != hide:
            socket.hide = hide


class SvMeshSocketMixin:
    mesh_component_inputs = ()
    mesh_component_outputs = ()

    def init_mesh_input(self):
        self.inputs.new('SvMeshSocket', 'Mesh').hide = True
        self.mesh_input_mode = NEW_NODE_GEOMETRY_MODE
        self.sync_mesh_inputs()

    def init_mesh_output(self):
        self.outputs.new('SvMeshSocket', 'Mesh').hide = True
        self.mesh_output_mode = NEW_NODE_GEOMETRY_MODE
        self.sync_mesh_outputs()

    def sync_mesh_inputs(self):
        _sync_sockets(self.inputs, self.mesh_component_inputs, self.mesh_input_mode)

    def sync_mesh_outputs(self):
        _sync_sockets(self.outputs, self.mesh_component_outputs, self.mesh_output_mode)

    def mesh_output_linked(self):
        socket = self.outputs.get('Mesh')
        return socket is not None and socket.is_linked

    def uses_mesh_input(self):
        socket = self.inputs.get('Mesh')
        if socket is None or not socket.is_linked:
            return False
        # If both representations are linked, the selected mode wins.
        # If the preferred representation is disconnected, retain the
        # connected geometry rather than silently dropping it.
        return (self.mesh_input_mode == 'MESH'
                or not any(self.inputs[name].is_linked
                           for name in self.mesh_component_inputs if name in self.inputs))

    def iter_input_meshes(self):
        yield from iter_meshes(self.inputs['Mesh'].sv_get(deepcopy=False, default=[]))

    def mesh_input_pydata(self):
        return mesh_components(self.inputs['Mesh'].sv_get(deepcopy=False, default=[]),
                               flatten=True)

    def read_geometry_components(self, *, defaults=None, deepcopy=False,
                                 representation='PYDATA', flatten=False):
        """Read Mesh or legacy V/E/F in the format expected by a kernel.

        Legacy inputs retain their original types, nesting and copy policy.
        The representation and flatten options apply only to Mesh inputs.
        """
        if self.uses_mesh_input():
            return mesh_components(self.inputs['Mesh'].sv_get(deepcopy=False, default=[]),
                                   representation=representation, flatten=flatten)
        if defaults is None:
            defaults = ([], [], [])
        return tuple(self.inputs[name].sv_get(default=default, deepcopy=deepcopy)
                     for name, default in zip(self.mesh_component_inputs, defaults))

    def write_geometry_components(self, vertices, edges, faces, *, omitted_empty=False):
        """Publish the same kernel result in both interfaces if requested."""
        if self.mesh_output_linked():
            self.outputs['Mesh'].sv_set(pack_components(vertices, edges, faces,
                                                       omitted_empty=omitted_empty))
        for name, data in zip(self.mesh_component_outputs, (vertices, edges, faces)):
            self.outputs[name].sv_set(data)
