# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative semantic bridge from mesh values to legacy sockets."""
import re

from sverchok.core.sv_custom_exceptions import ImplicitConversionProhibited
from sverchok.utils.mesh.sv_mesh_core.mesh import map_meshes, mesh_component

MESH_SOCKET = 'SvMeshSocket'

# Vector sockets always receive coordinates by type. Only generic data
# sockets need semantic names; never infer EdgeMask, FaceData or numeric inputs.
_COMPONENT_NAMES = {
    'edges': 'EDGES', 'edgs': 'EDGES',
    'faces': 'FACES', 'polygons': 'FACES', 'polys': 'FACES', 'pols': 'FACES',
}
_SUFFIXES = ('a', 'b', 'cutter', 'crop', 'nested', 'recipient', 'donor')


def component_for_socket(socket):
    explicit = getattr(socket, 'mesh_component', 'AUTO')
    if explicit != 'AUTO':
        return explicit
    kind = socket.bl_idname
    if kind == 'SvVerticesSocket':
        return 'VERTICES'
    node = socket.node.bl_idname
    name = socket.name.strip().casefold()
    if kind == 'SvStringsSocket':
        if name in {'edg_pol', 'poly egde', 'edges/polygons', 'edges/faces'}:
            return 'FACES_OR_EDGES'
        if node == 'ListJoinNode' and re.fullmatch(r'data(?:\s*\d+)?', name):
            return 'MESH'
        # Switch data lanes carry opaque values, never extract components.
        if node == 'SvSwitchNodeMK2' and re.fullmatch(r'[ab]_\d+', name):
            return 'MESH'
        # Only the data inputs of audited generic list nodes are lenient.
        # Indices, masks, counts, switch state and geometry data stay strict.
        if node in {'SvListItemNode', 'SvListSplitNode', 'ListReverseNode',
                    'ListRepeaterNode', 'ListSliceNode', 'MaskListNode',
                    'ListLengthNode'} and name == 'data':
            return 'MESH'
    # Target Verts / Target Edges were found in Distance to Edges.
    if name.startswith('target '):
        name = name[7:]
    for alias, component in _COMPONENT_NAMES.items():
        if name == alias or any(name in (alias + suffix, alias + ' ' + suffix)
                                for suffix in _SUFFIXES) or re.fullmatch(alias + r'\d+', name):
            if kind == 'SvStringsSocket':
                return component
    return 'NONE'


def convert_mesh_output(to_sock, source_data):
    component = component_for_socket(to_sock)
    if component == 'MESH' and to_sock.bl_idname == 'SvStringsSocket':
        # Preserve identity of mesh leaves, copy only the outer containers.
        return map_meshes(source_data, lambda mesh: mesh)
    if ((component == 'VERTICES' and to_sock.bl_idname in {'SvVerticesSocket', 'SvStringsSocket'})
            or (component in {'EDGES', 'FACES', 'FACES_OR_EDGES'}
                and to_sock.bl_idname == 'SvStringsSocket')):
        return mesh_component(source_data, component)
    raise ImplicitConversionProhibited(to_sock, msg=(
        f'Mesh cannot be converted automatically to {to_sock.name!r}. '
        'Choose a Mesh Component in the socket menu or use Mesh Decompose.'))


def convert_to_mesh(to_sock, from_sock, source_data):
    # Generic list nodes can carry actual mesh values. Do not silently compose
    # vertices or numbers into meshes. Validate every leaf, not just the first.
    if from_sock.bl_idname == 'SvStringsSocket':
        try:
            return map_meshes(source_data, lambda mesh: mesh)
        except TypeError:
            pass
    raise ImplicitConversionProhibited(to_sock, msg='Expected mesh values; use Mesh Compose.')
