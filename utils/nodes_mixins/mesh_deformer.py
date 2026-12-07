# SPDX-License-Identifier: GPL-3.0-or-later
"""Run existing vertex kernels with atomic meshes at object matching levels."""
import numpy as np
from sverchok.data_structure import levels_of_list_or_np
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh, map_meshes
from sverchok.utils.nodes_mixins.mesh_socket import SvMeshSocketMixin


def deform_mesh_tree(meshes, params, constant, kernel, matching, desired_levels):
    """Match mesh objects alongside existing parameter trees.

    Use the original kernel and its original per-vertex matching. A changed
    vertex count is rejected rather than attaching invalid topology.
    """
    def depth(value):
        if isinstance(value, SvMesh):
            return 0
        if not isinstance(value, (list, tuple)):
            raise TypeError('Expected a Mesh collection')
        if not value:
            return 1
        return 1 + max(depth(item) for item in value)

    def visit(data, values):
        if isinstance(data, SvMesh):
            data = [data]
        if not data:
            return []
        mesh_over = depth(data) > 1
        over = [levels_of_list_or_np(value) > level
                for value, level in zip(values, desired_levels[1:])]
        if mesh_over or any(over):
            axes = [data if mesh_over else [data]]
            axes.extend(value if is_over else [value]
                        for value, is_over in zip(values, over))
            return [visit(group[0], group[1:]) for group in zip(*matching(axes))]
        result = []
        for mesh, *arguments in zip(*matching([data, *values])):
            if not isinstance(mesh, SvMesh):
                raise TypeError('Expected uniform Mesh collection levels')
            if not len(mesh.vertices):
                result.append(mesh)
                continue
            # The same kernel still controls per-vertex matching and arithmetic.
            # Supply a list for mathutils/list matching paths and use NumPy
            # directly where the existing implementation requests it.
            vertices = mesh.vertices if constant[1] else mesh.vertices.tolist()
            computed = kernel([[vertices], *[[arg] for arg in arguments]], constant, matching)
            if len(computed) != 1:
                raise ValueError('Deformer must return one coordinate array per matched mesh')
            if len(computed[0]) != len(mesh.vertices):
                raise ValueError('Mesh deformation changed vertex count; use Components for vertex replication or truncation')
            result.append(mesh.with_vertices(computed[0]))
        return result

    return visit(meshes, params)


class SvMeshDeformerMixin(SvMeshSocketMixin):
    mesh_component_inputs = ('Vertices',)
    mesh_component_outputs = ('Vertices',)

    def sv_update(self):
        self.sync_mesh_inputs()
        self.sync_mesh_outputs()
        super().sv_update()

    def process_mesh_deformation(self, params, constant, kernel, matching, levels):
        meshes = self.inputs['Mesh'].sv_get(deepcopy=False, default=[])
        result = deform_mesh_tree(meshes, params, constant, kernel, matching, levels)
        if self.mesh_output_linked():
            self.outputs['Mesh'].sv_set(result)
        if self.outputs['Vertices'].is_linked:
            self.outputs['Vertices'].sv_set(map_meshes(
                result, lambda m: m.vertices.copy() if constant[1] else m.vertices.tolist()))
