# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender frontend for Blender-independent Mesh Boolean (NumPy).

Uses one Blender-independent engine with shared intersection/reconstruction.
"""

import bpy
from bpy.props import BoolProperty, BoolVectorProperty, EnumProperty, FloatProperty

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.utils.nodes_mixins.boolean_mesh_transport import SvBooleanMeshTransportMixin, boolean_input_mode_property
from sverchok.utils.nodes_mixins.mesh_transport import mesh_output_mode_property
from sverchok.utils.mesh.mesh_transport import compose_meshes
from sverchok.data_structure import updateNode, zip_long_repeat
from sverchok.utils.mesh.mesh_boolean import mesh_boolean, accumulate_mesh_boolean
from sverchok.utils.mesh.mesh_cut import HAS_SCIPY, HAS_NUMBA


class SvMeshBooleanNpNode(SvBooleanMeshTransportMixin, SverchCustomTreeNode, bpy.types.Node):
    """Triggers: Boolean NumPy mesh union difference intersect; Tooltip: Blender-free Boolean mesh operations with optional SciPy and Numba acceleration"""
    bl_idname = 'SvMeshBooleanNpNode'
    bl_label = 'Mesh Boolean (NumPy)'
    bl_icon = 'MOD_BOOLEAN'

    operation: EnumProperty(
        name='Operation',
        items=[
            ('UNION', 'Union', 'Combine volumes A and B'),
            ('DIFFERENCE', 'Difference', 'Subtract volume B from A'),
            ('INTERSECT', 'Intersect', 'Keep the common volume'),
        ],
        default='DIFFERENCE', update=updateNode,
    )
    acceleration: EnumProperty(
        name='Search',
        items=[
            ('AUTO', 'Auto', 'Use SciPy when available, otherwise NumPy BVH'),
            ('SCIPY', 'SciPy', 'Use SciPy candidate search'),
            ('BVH', 'NumPy', 'Use NumPy BVH without SciPy'),
            ('BRUTE', 'Brute Force', 'Search all possible triangle pairs'),
        ],
        default='AUTO', update=updateNode,
    )
    preserve_polygons: BoolProperty(
        name='Preserve Polygons',
        description='Reconstruct n-gons while preserving Boolean seams',
        default=True, update=updateNode,
    )
    tolerance: FloatProperty(
        name='Tolerance', description='Numerical tolerance in mesh coordinate units',
        default=1e-6, min=1e-12, precision=6, update=updateNode,
    )
    out_np: BoolVectorProperty(
        name='Output NumPy', description='Return Vertices / Edges as NumPy arrays',
        size=2, default=(False, False), update=updateNode,
    )
    advanced_outputs: BoolProperty(
        name='Advanced Outputs',
        description='Show face provenance and Boolean seam edge mask',
        default=False,
        update=lambda self, context: self.update_sockets(context),
    )
    nest_objs: BoolProperty(
        name='Accumulate Nested',
        description='Boolean the first two meshes, then apply subsequent meshes to the result',
        default=False,
        update=lambda self, context: self.update_mode(context),
    )
    out_last: BoolProperty(
        name='Only Final Result',
        description='When accumulating, output only the final result',
        default=True, update=updateNode,
    )

    def _ensure_nested_sockets(self):
        # Also handle .blend files authored before these inputs existed.
        if 'Vertices Nested' not in self.inputs:
            self.inputs.new('SvVerticesSocket', 'Vertices Nested')
        if 'Faces Nested' not in self.inputs:
            self.inputs.new('SvStringsSocket', 'Faces Nested')

    def update_mode(self, context):
        self._ensure_nested_sockets()
        if self.mesh_input_mode == 'MESH' or 'Mesh A' in self.inputs:
            self.sync_boolean_inputs()
        else:
            for name in ('Vertices A', 'Faces A', 'Vertices B', 'Faces B'):
                self.inputs[name].hide_safe = self.nest_objs
            for name in ('Vertices Nested', 'Faces Nested'):
                self.inputs[name].hide_safe = not self.nest_objs
        updateNode(self, context)

    def update_sockets(self, context):
        for name in ('Face Sources', 'Cut Edges Mask'):
            if name in self.outputs:
                self.outputs[name].hide_safe = not self.advanced_outputs
        updateNode(self, context)

    mesh_component_outputs = ('Vertices', 'Edges', 'Faces')
    mesh_input_mode: boolean_input_mode_property()
    mesh_output_mode: mesh_output_mode_property()
    boolean_vertex_name = 'Vertices'
    boolean_face_name = 'Faces'

    def sv_init(self, context):
        self.inputs.new('SvVerticesSocket', 'Vertices A')
        self.inputs.new('SvStringsSocket', 'Faces A')
        self.inputs.new('SvVerticesSocket', 'Vertices B')
        self.inputs.new('SvStringsSocket', 'Faces B')
        self.inputs.new('SvVerticesSocket', 'Vertices Nested')
        self.inputs.new('SvStringsSocket', 'Faces Nested')
        self.outputs.new('SvVerticesSocket', 'Vertices')
        self.outputs.new('SvStringsSocket', 'Edges')
        self.outputs.new('SvStringsSocket', 'Faces')
        self.outputs.new('SvStringsSocket', 'Face Sources')
        self.outputs.new('SvStringsSocket', 'Cut Edges Mask')
        self.update_sockets(context)
        self.update_mode(context)

    @property
    def sv_internal_links(self):
        if self.nest_objs:
            self._ensure_nested_sockets()
            return self.nested_mesh_links([(self.inputs['Vertices Nested'], self.outputs['Vertices']),
                    (self.inputs['Faces Nested'], self.outputs['Faces'])])
        return super().sv_internal_links

    def draw_buttons(self, context, layout):
        layout.prop(self, 'operation', text='')
        col = layout.column(align=True)
        col.prop(self, 'nest_objs', toggle=True)
        if self.nest_objs:
            col.prop(self, 'out_last', toggle=True)
        layout.prop(self, 'advanced_outputs', toggle=True)

    def draw_buttons_ext(self, context, layout):
        self.draw_boolean_modes(layout)
        layout.prop(self, 'acceleration', text='Search')
        layout.prop(self, 'preserve_polygons')
        layout.prop(self, 'tolerance')
        layout.label(text='Output NumPy:')
        row = layout.row(align=True)
        row.prop(self, 'out_np', index=0, text='Vertices', toggle=True)
        row.prop(self, 'out_np', index=1, text='Edges', toggle=True)
        layout.label(text=f'SciPy: {"available" if HAS_SCIPY else "unavailable"}')
        layout.label(text=f'Numba: {"available" if HAS_NUMBA else "unavailable"} (automatic)')
        layout.label(text='Inputs must be closed, oriented meshes')

    def process(self):
        linked = [self.outputs[name].is_linked for name in ('Vertices','Edges','Faces','Face Sources','Cut Edges Mask')]
        want_mesh = self.mesh_output_linked()
        if want_mesh:
            linked[:3] = [True, True, True]
        if not any(linked):
            return
        backend = {'AUTO': 'auto', 'SCIPY': 'scipy',
                   'BVH': 'bvh', 'BRUTE': 'brute'}[self.acceleration]
        options = dict(operation=self.operation, acceleration=backend,
                       tolerance=self.tolerance, use_numba=HAS_NUMBA,
                       preserve_polygons=self.preserve_polygons)
        results = []
        if self.nest_objs:
            self._ensure_nested_sockets()
            va, fa = self.read_operand('Nested', default=[[]])
            results = accumulate_mesh_boolean(va, fa,
                                              only_final=self.out_last,
                                              **options)
        else:
            data = [*self.read_operand('A', default=[[]]), *self.read_operand('B', default=[[]])]
            for va, fa, vb, fb in zip_long_repeat(*data):
                results.append(mesh_boolean(va, fa, vb, fb, **options))
        collected = [[] for _ in linked]
        for result in results:
            if linked[0]:
                collected[0].append(result.vertices if self.out_np[0]
                                    else result.vertices.tolist())
            if linked[1]:
                collected[1].append(result.edges if self.out_np[1]
                                    else result.edges.tolist())
            if linked[2]:
                collected[2].append(result.faces)
            if linked[3]:
                collected[3].append(result.face_sources.tolist())
            if linked[4]:
                collected[4].append(result.cut_edges_mask.tolist())
        if want_mesh:
            self.outputs['Mesh'].sv_set(compose_meshes(*collected[:3]))
        for socket, data in zip(self.outputs, collected):
            if socket.is_linked:
                socket.sv_set(data)


def register():
    bpy.utils.register_class(SvMeshBooleanNpNode)


def unregister():
    bpy.utils.unregister_class(SvMeshBooleanNpNode)
