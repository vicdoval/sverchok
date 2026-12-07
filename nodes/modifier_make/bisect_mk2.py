# SPDX-License-Identifier: GPL-3.0-or-later
"""Bisect MK2 with a NumPy default and explicit BMesh alternative."""

import bpy
import numpy as np
from bpy.props import BoolProperty, BoolVectorProperty, EnumProperty, FloatProperty
from mathutils import Vector

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import updateNode
from sverchok.utils.mesh_functions import mesh_join
from sverchok.utils.nodes_mixins.recursive_nodes import SvRecursiveNode
from sverchok.utils.mesh.mesh_bisect_numpy import (
    bisect_mesh, PreparedBisectMesh, BisectResult)


MASK_OUTPUTS = ('Cut Vertices Mask', 'Cut Edges Mask', 'New Vertices Mask',
                'Cap Faces Mask', 'Face Side')
PROVENANCE_OUTPUTS = ('Original Vertex Index', 'Vertex Sources',
                      'Vertex Factor', 'Original Face Index')
METADATA_OUTPUTS = MASK_OUTPUTS + PROVENANCE_OUTPUTS


class SvBisectNodeMK2(SverchCustomTreeNode, bpy.types.Node, SvRecursiveNode):
    """Triggers: bisect numpy plane cut; Tooltip: Cut a mesh with an infinite plane"""
    bl_idname = 'SvBisectNodeMK2'
    bl_label = 'Bisect'
    bl_icon = 'MOD_BOOLEAN'
    sv_icon = 'SV_BISECT'

    implementation: EnumProperty(
        name='Implementation', description='Geometry engine; topology and ordering may differ',
        items=[('NUMPY', 'NumPy', 'Vectorized NumPy mesh clipping'),
               ('BMESH', 'BMesh', 'Blender BMesh clipping')],
        default='NUMPY', update=updateNode)

    def migrate_from(self, old_node):
        if old_node.bl_idname == 'SvBisectNode':
            # New nodes default to NumPy. An explicit replacement of a legacy
            # node starts with BMesh to minimize unexpected topology changes.
            self.implementation = 'BMESH'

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
        self._ensure_metadata_sockets()

    def _ensure_metadata_sockets(self):
        for name in METADATA_OUTPUTS:
            if self.outputs.get(name) is None:
                self.outputs.new('SvStringsSocket', name)

    def load_from_json(self, data, version):
        # The importer restores the serialized socket collection, which may
        # predate new fixed outputs. Preserve existing socket identifiers.
        self._ensure_metadata_sockets()

    @property
    def sv_internal_links(self):
        return [(self.inputs[0], self.outputs[0]),
                (self.inputs[1], self.outputs[2])]

    def draw_buttons(self, context, layout):
        layout.prop(self, 'implementation', text='')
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
        layout.label(text='Engine choice may change topology and indices')

    def rclick_menu(self, context, layout):
        layout.prop_menu_enum(self, 'implementation', text='Implementation')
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

    def _bisect(self, vertices, edge_pol, cut_mat, prepared=None,
                with_masks=False, with_provenance=False):
        pp = cut_mat.to_translation()
        pno = Vector((0.0, 0.0, 1.0)) @ cut_mat.to_3x3().transposed()
        options = dict(clear_inner=self.inner, clear_outer=self.outer,
                       fill=self.fill, threshold=self.threshold, with_masks=with_masks,
                       with_provenance=with_provenance)
        if self.implementation == 'BMESH':
            # Keep the original clipping operation and index update order.
            # Import the legacy helper only when the alternative is selected.
            from sverchok.old_nodes.bisect import bisect_bmesh
            from sverchok.utils.sv_bmesh_utils import bmesh_from_pydata
            geometry = list(edge_pol)
            edges = [list(g) for g in geometry if len(g) == 2]
            faces = [list(g) for g in geometry if len(g) >= 3]
            bm = bmesh_from_pydata(vertices, edges, faces)
            try:
                # The original node runs bisect on a BMesh copy.
                v, e, f = bisect_bmesh(bm.copy(), pp, pno, self.outer,
                                       self.inner, self.fill, self.threshold)
            finally:
                bm.free()
            return BisectResult(np.asarray(v, dtype=np.float64).reshape(-1, 3),
                                np.asarray(e, dtype=np.int64).reshape(-1, 2), f)
        if prepared is not None:
            return prepared.bisect(pp, pno, **options)
        return bisect_mesh(vertices, edge_pol, pp, pno, **options)

    def process_data(self, params):
        verts_s, edge_pol_s, cut_mats_s = params
        verts_out, edges_out, polys_out = [], [], []
        metadata_out = [[] for _ in METADATA_OUTPUTS]
        with_masks = any(self.outputs[name].is_linked for name in MASK_OUTPUTS)
        with_provenance = any(self.outputs[name].is_linked for name in PROVENANCE_OUTPUTS)
        with_metadata = with_masks or with_provenance
        if with_metadata and self.implementation != 'NUMPY':
            raise ValueError('Topological metadata requires the NumPy implementation')

        def append_metadata(result, destination):
            if with_masks:
                for out, data in zip(destination[:len(MASK_OUTPUTS)], result.masks.as_lists()):
                    out.append(data)
            if with_provenance:
                for out, data in zip(destination[len(MASK_OUTPUTS):],
                                     result.provenance.as_lists()):
                    out.append(data)

        if self.slice_mode:
            for vertices, edge_pol, mat in zip(verts_s, edge_pol_s, cut_mats_s):
                result = self._bisect(vertices, edge_pol, mat, with_masks=with_masks,
                                      with_provenance=with_provenance)
                if self.remove_empty and not len(result.vertices):
                    continue
                v, e, f = self._output(result)
                verts_out.append(v)
                edges_out.append(e)
                polys_out.append(f)
                append_metadata(result, metadata_out)
        else:
            for vertices, edge_pol, cut_mats in zip(verts_s, edge_pol_s, cut_mats_s):
                vs, es, ps = [], [], []
                local_metadata = [[] for _ in METADATA_OUTPUTS] if with_metadata else None
                if not hasattr(cut_mats, '__len__'):
                    cut_mats = list(cut_mats)
                prepared = (PreparedBisectMesh(vertices, edge_pol)
                            if self.implementation == 'NUMPY' and len(cut_mats) > 1
                            else None)
                for mat in cut_mats:
                    result = self._bisect(vertices, edge_pol, mat, prepared,
                                          with_masks, with_provenance)
                    if self.remove_empty and not len(result.vertices):
                        continue
                    if self.correct_output == 'JOIN':
                        v, e, f = result.vertices.tolist(), result.edges.tolist(), result.faces
                    else:
                        v, e, f = self._output(result)
                    if self.correct_output == 'FLAT':
                        verts_out.append(v)
                        edges_out.append(e)
                        polys_out.append(f)
                        append_metadata(result, metadata_out)
                    else:
                        vs.append(v)
                        es.append(e)
                        ps.append(f)
                        append_metadata(result, local_metadata)
                if self.correct_output == 'NONE':
                    verts_out.append(vs)
                    edges_out.append(es)
                    polys_out.append(ps)
                    if with_metadata:
                        for out, data in zip(metadata_out, local_metadata):
                            out.append(data)
                elif self.correct_output == 'JOIN' and vs:
                    joined = mesh_join(vs, es, ps)
                    verts_out.extend(np.asarray(v, dtype=np.float64) if self.out_np[0] else v
                                     for v in joined[0])
                    edges_out.extend(np.asarray(e, dtype=np.int64).reshape(-1, 2)
                                     if self.out_np[1] else e for e in joined[1])
                    polys_out.extend(joined[2])
                    if with_metadata:
                        for out, data in zip(metadata_out, local_metadata):
                            out.append([item for group in data for item in group])
        return (verts_out, edges_out, polys_out, *metadata_out)


def register():
    bpy.utils.register_class(SvBisectNodeMK2)


def unregister():
    bpy.utils.unregister_class(SvBisectNodeMK2)
