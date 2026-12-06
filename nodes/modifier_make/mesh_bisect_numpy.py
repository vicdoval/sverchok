# SPDX-License-Identifier: GPL-3.0-or-later
"""Experimental Bisect (NumPy), intentionally separate from BMesh Bisect."""

import bpy
import numpy as np
from bpy.props import BoolProperty, BoolVectorProperty, EnumProperty, FloatProperty
from mathutils import Vector

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import updateNode
from sverchok.utils.mesh_functions import mesh_join
from sverchok.utils.nodes_mixins.recursive_nodes import SvRecursiveNode
from sverchok.utils.mesh.mesh_bisect_numpy import bisect_mesh, PreparedBisectMesh


class SvBisectNpNode(SverchCustomTreeNode, bpy.types.Node, SvRecursiveNode):
    """Triggers: bisect numpy plane cut; Tooltip: Bisect a surface mesh without BMesh"""
    bl_idname = 'SvBisectNpNode'
    bl_label = 'Bisect (NumPy)'
    bl_icon = 'MOD_BOOLEAN'
    sv_icon = 'SV_BISECT'

    inner: BoolProperty(
        name='Inner', description='Remove the negative side of the cutting plane',
        default=False, update=updateNode)
    outer: BoolProperty(
        name='Outer', description='Remove the positive side of the cutting plane',
        default=False, update=updateNode)
    fill: BoolProperty(
        name='Fill', description='Cap closed section loops, preserving holes, when one side is removed',
        default=False, update=updateNode)
    slice_mode: BoolProperty(
        name='Per Object', default=False, update=updateNode,
        description='Match one matrix per object; otherwise slice each object with all matrices')
    remove_empty: BoolProperty(
        name='Clean Output', default=False, update=updateNode,
        description='Remove empty mesh results')
    correct_output: EnumProperty(
        name='Simplify Output',
        description='Output nesting when applying several matrices to each mesh',
        items=[
            ('NONE', 'None', 'Retain the matrix level'),
            ('JOIN', 'Join', 'Join the mesh objects produced for each input object'),
            ('FLAT', 'Flat Output', 'One resulting Sverchok object per matrix'),
        ], default='FLAT', update=updateNode)
    threshold: FloatProperty(
        name='Threshold', description='Distance below which vertices count as on the plane',
        default=1e-5, precision=5, min=0.0, update=updateNode)
    out_np: BoolVectorProperty(
        name='Output NumPy', description='Output vertices and edges as NumPy arrays',
        size=2, default=(False, False), update=updateNode)

    def sv_init(self, context):
        # Socket order and names intentionally match SvBisectNode for easy A/B
        # node duplication and rerouting in an existing node tree.
        self.inputs.new('SvVerticesSocket', 'vertices')
        self.inputs.new('SvStringsSocket', 'edg_pol')
        self.inputs.new('SvMatrixSocket', 'cut_matrix')
        self.outputs.new('SvVerticesSocket', 'vertices')
        self.outputs.new('SvStringsSocket', 'edges')
        self.outputs.new('SvStringsSocket', 'polygons')

    @property
    def sv_internal_links(self):
        return [(self.inputs[0], self.outputs[0]),
                (self.inputs[1], self.outputs[2])]

    def draw_buttons(self, context, layout):
        col = layout.column(align=True)
        col.label(text='Remove:')
        row = col.row(align=True)
        row.prop(self, 'inner', text='Inner', toggle=True)
        row.prop(self, 'outer', text='Outer', toggle=True)
        row = layout.row(align=True)
        row.prop(self, 'fill', text='Fill', toggle=True)
        row.prop(self, 'slice_mode', text='Per Object', toggle=True)
        layout.prop(self, 'remove_empty')

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)
        layout.prop(self, 'correct_output')
        layout.prop(self, 'list_match')
        layout.prop(self, 'threshold')
        layout.label(text='Output NumPy:')
        row = layout.row(align=True)
        row.prop(self, 'out_np', index=0, text='Vertices', toggle=True)
        row.prop(self, 'out_np', index=1, text='Edges', toggle=True)
        layout.label(text='NumPy core; no BMesh used')

    def rclick_menu(self, context, layout):
        layout.prop_menu_enum(self, 'list_match', text='List Match')
        if not self.slice_mode:
            layout.prop_menu_enum(self, 'correct_output')

    def pre_setup(self):
        self.inputs['vertices'].is_mandatory = True
        self.inputs['edg_pol'].is_mandatory = True
        self.inputs['edg_pol'].nesting_level = 3
        self.inputs['cut_matrix'].nesting_level = 1 if self.slice_mode else 2
        self.inputs['cut_matrix'].default_mode = 'MATRIX'

    def _output(self, result):
        vertices = result.vertices if self.out_np[0] else result.vertices.tolist()
        edges = result.edges if self.out_np[1] else result.edges.tolist()
        return vertices, edges, result.faces

    def _bisect(self, vertices, edge_pol, cut_mat, prepared=None):
        pp = cut_mat.to_translation()
        pno = Vector((0.0, 0.0, 1.0)) @ cut_mat.to_3x3().transposed()
        options = dict(clear_inner=self.inner, clear_outer=self.outer,
                       fill=self.fill, threshold=self.threshold)
        if prepared is not None:
            return prepared.bisect(pp, pno, **options)
        return bisect_mesh(vertices, edge_pol, pp, pno, **options)

    def process_data(self, params):
        verts_s, edge_pol_s, cut_mats_s = params
        verts_out, edges_out, polys_out = [], [], []
        if self.slice_mode:
            for vertices, edge_pol, mat in zip(verts_s, edge_pol_s, cut_mats_s):
                result = self._bisect(vertices, edge_pol, mat)
                if self.remove_empty and not len(result.vertices):
                    continue
                v, e, f = self._output(result)
                verts_out.append(v)
                edges_out.append(e)
                polys_out.append(f)
        else:
            for vertices, edge_pol, cut_mats in zip(verts_s, edge_pol_s, cut_mats_s):
                vs, es, ps = [], [], []
                # Preserve support for iterable matrix groups while preparing
                # only once within this evaluation: no stale socket cache.
                if not hasattr(cut_mats, '__len__'):
                    cut_mats = list(cut_mats)
                prepared = (PreparedBisectMesh(vertices, edge_pol)
                            if len(cut_mats) > 1 else None)
                for mat in cut_mats:
                    result = self._bisect(vertices, edge_pol, mat, prepared)
                    if self.remove_empty and not len(result.vertices):
                        continue
                    if self.correct_output == 'JOIN':
                        # mesh_join expects list geometry; convert only after
                        # joining to honor the independent NumPy output toggles.
                        v, e, f = result.vertices.tolist(), result.edges.tolist(), result.faces
                    else:
                        v, e, f = self._output(result)
                    if self.correct_output == 'FLAT':
                        verts_out.append(v)
                        edges_out.append(e)
                        polys_out.append(f)
                    else:
                        vs.append(v)
                        es.append(e)
                        ps.append(f)
                if self.correct_output == 'NONE':
                    verts_out.append(vs)
                    edges_out.append(es)
                    polys_out.append(ps)
                elif self.correct_output == 'JOIN' and vs:
                    joined = mesh_join(vs, es, ps)
                    verts_out.extend(np.asarray(v, dtype=np.float64) if self.out_np[0] else v
                                     for v in joined[0])
                    edges_out.extend(np.asarray(e, dtype=np.int64).reshape(-1, 2)
                                     if self.out_np[1] else e for e in joined[1])
                    polys_out.extend(joined[2])
        return verts_out, edges_out, polys_out


def register():
    bpy.utils.register_class(SvBisectNpNode)


def unregister():
    bpy.utils.unregister_class(SvBisectNpNode)
