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

import numpy as np

import bpy
from bpy.props import BoolProperty, EnumProperty
from mathutils import Matrix

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.utils.mesh.mesh_transport import SvMesh, compose_meshes, component_tree, iter_meshes
from sverchok.utils.nodes_mixins.mesh_transport import SvMeshTransportMixin, mesh_input_mode_property, mesh_output_mode_property
from sverchok.data_structure import updateNode
from sverchok.utils.mesh_functions import apply_matrix_to_vertices_py
from sverchok.utils.vectorize import vectorize, devectorize, SvVerts, SvEdges, SvPolys
from sverchok.utils.modules.matrix_utils import matrix_apply_np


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

    if edges:
        vertexes_number = 0
        for i, es in enumerate(edges):
            if es is not None and len(es):
                if isinstance(es, np.ndarray):
                    joined_edges.extend((es + vertexes_number).tolist())
                else:
                    joined_edges.extend([(e[0] + vertexes_number, e[1] + vertexes_number) for e in es])
            vertexes_number += len(vertices[i])

    if polygons:
        vertexes_number = 0
        for i, ps in enumerate(polygons):
            if ps is not None and len(ps):
                if isinstance(ps, np.ndarray):
                    joined_polygons.extend((ps + vertexes_number).tolist())
                else:
                    joined_polygons.extend([[i + vertexes_number for i in p] for p in ps])
            vertexes_number += len(vertices[i])

    return joined_vertices, joined_edges, joined_polygons


def transform_meshes(meshes, matrices, implementation, do_join):
    """Match atomic mesh leaves with the existing vectorizer.

    Empty edge/face collections stay associated with their vertices.
    The existing coordinate and join kernels do the geometric work.
    """
    def single(*, mesh, matrix: Matrix):
        if not isinstance(mesh, SvMesh):
            return []
        v, _, _ = apply_matrix(vertices=mesh.vertices, edges=None,
                               polygons=None, matrix=matrix,
                               implementation=implementation)
        return mesh.with_vertices(v)

    def multiple(*, mesh, matrices: List[Matrix]):
        if not isinstance(mesh, SvMesh):
            return []
        if not matrices:
            return mesh
        if len(matrices) == 1:
            return single(mesh=mesh, matrix=matrices[0])
        v,e,f = apply_matrices(vertices=mesh.vertices, edges=mesh.edges,
                              polygons=mesh.faces, matrices=matrices,
                              implementation=implementation)
        return SvMesh(v,e,f)

    if not meshes:
        return []
    if matrices:
        if isinstance(matrices[0], (list, tuple)):
            result = vectorize(multiple, match_mode='REPEAT')(mesh=meshes, matrices=matrices)
        else:
            result = vectorize(single, match_mode='REPEAT')(mesh=meshes, matrix=matrices)
    else:
        result = meshes
    if do_join:
        flat = [mesh for mesh in iter_meshes(result) if len(mesh.vertices)]
        if not flat:
            return []
        v,e,f = join_meshes(vertices=[m.vertices for m in flat],
                            edges=[m.edges for m in flat],
                            polygons=[m.faces for m in flat])
        return [SvMesh(v,e,f)]
    return result


class SvMatrixApplyJoinNode(SvMeshTransportMixin, SverchCustomTreeNode, bpy.types.Node):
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
    mesh_component_outputs = mesh_component_inputs
    mesh_input_mode: mesh_input_mode_property()
    mesh_output_mode: mesh_output_mode_property()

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
        links = [
            (self.inputs[0], self.outputs[0]),
            (self.inputs[1], self.outputs[1]),
            (self.inputs[2], self.outputs[2]),
        ]
        if 'Mesh' in self.inputs and 'Mesh' in self.outputs:
            links.append((self.inputs['Mesh'],self.outputs['Mesh']))
        return links

    def draw_buttons(self, context, layout):
        layout.prop(self, "do_join")

    def draw_buttons_ext(self, context, layout):
        self.draw_geometry_modes(layout)
        layout.prop(self, "do_join")

        layout.label(text="Implementation:")
        layout.prop(self, "implementation", expand=True)

    def rclick_menu(self, context, layout):
        layout.prop(self, "do_join")
        layout.prop_menu_enum(self, "implementation", text="Implementation")

    def process(self):
        matrices = self.inputs['Matrices'].sv_get(default=[], deepcopy=False)
        native = self.uses_mesh_input()
        if native or self.mesh_output_linked():
            if native:
                meshes = self.inputs['Mesh'].sv_get(default=[], deepcopy=False)
            else:
                vertices, edges, faces = self.read_geometry()
                # Explicit Mesh output requires aligned component objects.
                # Never repeat missing topology from a neighbouring mesh.
                meshes = compose_meshes(vertices, edges if len(edges) else None,
                                        faces if len(faces) else None)
            result = transform_meshes(meshes, matrices, self.implementation, self.do_join)
            if self.mesh_output_linked():
                self.outputs['Mesh'].sv_set(result)
            for name,role in zip(self.mesh_component_outputs,('vertices','edges','faces')):
                if self.outputs[name].is_linked:
                    self.outputs[name].sv_set(component_tree(result,role))
            return

        vertices = self.inputs['Vertices'].sv_get(default=[], deepcopy=False)
        edges = self.inputs['Edges'].sv_get(default=[], deepcopy=False)
        faces = self.inputs['Faces'].sv_get(default=[], deepcopy=False)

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

        self.outputs['Vertices'].sv_set(out_vertices)
        self.outputs['Edges'].sv_set(out_edges)
        self.outputs['Faces'].sv_set(out_polygons)


def register():
    bpy.utils.register_class(SvMatrixApplyJoinNode)


def unregister():
    bpy.utils.unregister_class(SvMatrixApplyJoinNode)
