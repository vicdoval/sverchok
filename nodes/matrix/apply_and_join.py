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

from typing import List, Tuple
from dataclasses import dataclass

import numpy as np

import bpy
from bpy.props import BoolProperty, EnumProperty
from mathutils import Matrix

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import updateNode
from sverchok.utils.mesh_functions import apply_matrix_to_vertices_py
from sverchok.utils.vectorize import vectorize, devectorize, SvVerts, SvEdges, SvPolys
from sverchok.utils.modules.matrix_utils import matrix_apply_np
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh
from sverchok.utils.nodes_mixins.mesh_socket import (
    SvMeshSocketMixin, mesh_input_mode_property, mesh_output_mode_property)


def apply_matrices(
        *,
        vertices: SvVerts,
        edges: SvEdges,
        polygons: SvPolys,
        matrices: List[Matrix],
        implementation: str = 'Python') -> Tuple[SvVerts, SvEdges, SvPolys]:
    """several matrices can be applied to a mesh
    in this case each matrix will populate geometry inside object"""

    if not matrices or (vertices is None or not len(vertices)):
        return vertices, edges, polygons

    if implementation == 'NumPy':
        vertices = np.asarray(vertices, dtype=np.float32)

    _apply_matrices = matrix_apply_np if isinstance(vertices, np.ndarray) else apply_matrix_to_vertices_py

    sub_vertices = []
    sub_edges = [edges] * len(matrices) if edges is not None and len(edges) else None
    sub_polygons = [polygons] * len(matrices) if polygons is not None and len(polygons) else None
    for matrix in matrices:
        sub_vertices.append(_apply_matrices(vertices, matrix))

    out_vertices, out_edges, out_polygons = join_meshes(vertices=sub_vertices, edges=sub_edges, polygons=sub_polygons)
    return out_vertices, out_edges, out_polygons


def apply_matrix(
        *,
        vertices: SvVerts,
        edges: SvEdges,
        polygons: SvPolys,
        matrix: Matrix,
        implementation: str = 'Python') -> Tuple[SvVerts, SvEdges, SvPolys]:
    """several matrices can be applied to a mesh
    in this case each matrix will populate geometry inside object"""

    if not matrix or (vertices is None or not len(vertices)):
        return vertices, edges, polygons

    if implementation == 'NumPy':
        vertices = np.asarray(vertices, dtype=np.float32)

    _apply_matrices = matrix_apply_np if isinstance(vertices, np.ndarray) else apply_matrix_to_vertices_py

    new_vertices = _apply_matrices(vertices, matrix)

    return new_vertices, edges, polygons


def join_meshes(*, vertices: List[SvVerts], edges: List[SvEdges], polygons: List[SvPolys]):
    joined_vertices = []
    joined_edges = []
    joined_polygons = []

    if not vertices:
        return joined_vertices, joined_edges, joined_polygons
    else:
        if isinstance(vertices[0], np.ndarray):
            joined_vertices = np.concatenate(vertices)
        else:
            joined_vertices = [v for vs in vertices for v in vs]

    if edges is not None and len(edges):
        vertexes_number = 0
        for i, es in enumerate(edges):
            if es is not None and len(es):
                if isinstance(es, np.ndarray):
                    joined_edges.extend((es + vertexes_number).tolist())
                else:
                    joined_edges.extend([(e[0] + vertexes_number, e[1] + vertexes_number) for e in es])
            # Point-only and wire objects still occupy vertex indices.
            vertexes_number += len(vertices[i])

    if polygons is not None and len(polygons):
        vertexes_number = 0
        for i, ps in enumerate(polygons):
            if ps is not None and len(ps):
                if isinstance(ps, np.ndarray):
                    joined_polygons.extend((ps + vertexes_number).tolist())
                else:
                    joined_polygons.extend([[i + vertexes_number for i in p] for p in ps])
            vertexes_number += len(vertices[i])

    return joined_vertices, joined_edges, joined_polygons


@dataclass
class _MeshResult:
    """Adapter result: original topology or newly generated components.

    Kept atomic during list matching so optional topology cannot be
    accidentally repeated from an adjacent mesh by the legacy walker.
    """
    vertices: object
    source: SvMesh = None
    edges: object = None
    faces: object = None

    def components(self):
        if self.source is not None:
            return self.vertices, self.source.edges.tolist(), self.source.faces.to_list()
        return self.vertices, self.edges, self.faces

    def mesh(self):
        if self.source is not None:
            return self.source.with_vertices(self.vertices)
        return SvMesh(self.vertices, self.edges, self.faces)


def _map_results(data, function):
    if isinstance(data, _MeshResult):
        return function(data)
    return [_map_results(item, function) for item in data]


def _result_components(data):
    if isinstance(data, _MeshResult):
        return data.components()
    vertices, edges, faces = [], [], []
    for item in data:
        v, e, f = _result_components(item)
        vertices.append(v)
        edges.append(e)
        faces.append(f)
    return vertices, edges, faces


def _iter_results(data):
    if isinstance(data, _MeshResult):
        yield data
    else:
        for item in data:
            yield from _iter_results(item)


def _transform_mesh_input(meshes, matrices, implementation, do_join):
    """Adapt atomic mesh leaves to the SAME transformation and join kernels.

    Match with the existing vectorize machinery, but keep a mesh atomic.
    PYDATA for the Python implementation; immutable NumPy vertices only
    for the audited read-only matrix kernel. Topology is shared only when
    no topology-changing join has taken place.
    """
    from sverchok.utils.mesh.sv_mesh_core.mesh import map_meshes

    def vertices_for(mesh):
        return mesh.vertices if implementation == 'NumPy' else mesh.vertices.tolist()

    def single(*, mesh, matrix: Matrix):
        if not isinstance(mesh, SvMesh):
            return []  # empty group, as with legacy vectorize
        vertices, _, _ = apply_matrix(vertices=vertices_for(mesh),
                                      edges=None, polygons=None, matrix=matrix,
                                      implementation=implementation)
        return _MeshResult(vertices, source=mesh)

    def multiple(*, mesh, matrices: List[Matrix]):
        if not isinstance(mesh, SvMesh):
            return []
        if not matrices:
            return _MeshResult(mesh.vertices.tolist(), source=mesh)
        if len(matrices) == 1:
            return single(mesh=mesh, matrix=matrices[0])
        vertices, edges, faces = apply_matrices(
            vertices=vertices_for(mesh), edges=mesh.edges.tolist(),
            polygons=mesh.faces.to_list(), matrices=matrices,
            implementation=implementation)
        return _MeshResult(vertices, edges=edges or [], faces=faces or [])

    if not meshes:
        return []
    if matrices:
        if isinstance(matrices[0], (list, tuple)):
            results = vectorize(multiple, match_mode='REPEAT')(mesh=meshes, matrices=matrices)
        else:
            results = vectorize(single, match_mode='REPEAT')(mesh=meshes, matrix=matrices)
    else:
        results = map_meshes(meshes, lambda mesh: _MeshResult(mesh.vertices.tolist(), source=mesh))

    if do_join:
        flat = list(_iter_results(results))
        if not flat:
            return []
        vertices, edges, faces = zip(*(result.components() for result in flat))
        v, e, f = join_meshes(vertices=vertices, edges=edges, polygons=faces)
        return [_MeshResult(v, edges=e, faces=f)]
    return results


class SvMatrixApplyJoinNode(SvMeshSocketMixin, SverchCustomTreeNode, bpy.types.Node):
    """
    Triggers: matrix mesh join
    Tooltip: Multiply vectors on matrices with several objects in output, processes edges & faces too. It can also join the output meshes in to a single one\n\t-\n\tIn: Verts, Edges, Faces, Matrices\n\tParam: Join On/[Off]\n\tOut:Verts, Edges, Faces
    """

    bl_idname = 'SvMatrixApplyJoinNode'
    bl_label = 'Matrix Apply to Mesh'
    bl_icon = 'OUTLINER_OB_EMPTY'
    sv_icon = 'SV_MATRIX_APPLY_JOIN'

    do_join: BoolProperty(name='Join', default=True, update=updateNode, description="If set, then this node will join output meshes into one mesh")

    implementation_modes = [
        ("NumPy", "NumPy", "NumPy", 0),
        ("Python", "Python", "Python", 1)]

    implementation: EnumProperty(
        name='Implementation', items=implementation_modes,
        description='Choose calculation method (See Documentation)',
        default="Python", update=updateNode)

    mesh_component_inputs = ('Vertices', 'Edges', 'Faces')
    mesh_component_outputs = ('Vertices', 'Edges', 'Faces')
    mesh_input_mode: mesh_input_mode_property()
    mesh_output_mode: mesh_output_mode_property()

    def sv_update(self):
        self.sync_mesh_inputs()
        self.sync_mesh_outputs()
        super().sv_update()

    def sv_init(self, context):
        self.inputs.new('SvVerticesSocket', "Vertices")
        self.inputs.new('SvStringsSocket', "Edges")
        self.inputs.new('SvStringsSocket', "Faces")
        self.inputs.new('SvMatrixSocket', "Matrices")

        self.outputs.new('SvVerticesSocket', "Vertices")
        self.outputs.new('SvStringsSocket', "Edges")
        self.outputs.new('SvStringsSocket', "Faces")
        self.init_mesh_input()
        self.init_mesh_output()

    @property
    def sv_internal_links(self):
        links = [(self.inputs[name], self.outputs[name]) for name in self.mesh_component_inputs]
        if 'Mesh' in self.inputs and 'Mesh' in self.outputs:
            links.append((self.inputs['Mesh'], self.outputs['Mesh']))
        return links

    def draw_buttons(self, context, layout):
        layout.prop(self, "do_join")

    def draw_buttons_ext(self, context, layout):
        layout.prop(self, 'mesh_input_mode')
        layout.prop(self, 'mesh_output_mode')
        layout.prop(self, "do_join")

        layout.label(text="Implementation:")
        layout.prop(self, "implementation", expand=True)

    def rclick_menu(self, context, layout):
        layout.prop_menu_enum(self, 'mesh_input_mode', text='Geometry Input')
        layout.prop_menu_enum(self, 'mesh_output_mode', text='Geometry Output')
        layout.prop(self, "do_join")
        layout.prop_menu_enum(self, "implementation", text="Implementation")

    def process(self):
        matrices = self.inputs['Matrices'].sv_get(default=[], deepcopy=False)
        if self.uses_mesh_input():
            meshes = self.inputs['Mesh'].sv_get(default=[], deepcopy=False)
            result = _transform_mesh_input(meshes, matrices, self.implementation, self.do_join)
            if self.mesh_output_linked():
                self.outputs['Mesh'].sv_set(_map_results(result, lambda item: item.mesh()))
            if any(self.outputs[name].is_linked for name in self.mesh_component_outputs):
                for name, data in zip(self.mesh_component_outputs, _result_components(result)):
                    self.outputs[name].sv_set(data)
            return

        vertices, edges, faces = self.read_geometry_components()

        # fixing matrices nesting level if necessary, this is for back capability, can be removed later on
        if matrices:
            is_flat_list = not isinstance(matrices[0], (list, tuple))
            if is_flat_list:
                _apply_matrix = vectorize(apply_matrix, match_mode='REPEAT')
                out_vertices, out_edges, out_polygons = _apply_matrix(
                    vertices=vertices, edges=edges, polygons=faces, matrix=matrices, implementation=self.implementation)
            else:
                _apply_matrix = vectorize(apply_matrices, match_mode="REPEAT")
                out_vertices, out_edges, out_polygons = _apply_matrix(
                    vertices=vertices or None, edges=edges or None, polygons=faces or None, matrices=matrices or None,
                    implementation=self.implementation)
        else:
            out_vertices, out_edges, out_polygons = vertices, edges, faces

        if self.do_join:
            _join_mesh = devectorize(join_meshes, match_mode="REPEAT")
            out_vertices, out_edges, out_polygons = _join_mesh(
                vertices=out_vertices, edges=out_edges, polygons=out_polygons)
            out_vertices, out_edges, out_polygons = (
                [out_vertices] if out_vertices is not None and len(out_vertices) else out_vertices,
                [out_edges] if out_edges is not None and len(out_edges) else out_edges,
                [out_polygons] if out_polygons is not None and len(out_polygons) else out_polygons)

        self.write_geometry_components(out_vertices, out_edges, out_polygons,
                                       omitted_empty=True)


def register():
    bpy.utils.register_class(SvMatrixApplyJoinNode)


def unregister():
    bpy.utils.unregister_class(SvMatrixApplyJoinNode)
