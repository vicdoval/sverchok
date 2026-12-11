# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh-specific analytical viewport, sharing Viewer Draw MK5's renderer."""
from types import SimpleNamespace
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty

from sverchok.data_structure import node_id, updateNode
from sverchok.node_tree import SverchCustomTreeNode
from sverchok.ui.bgl_callback_3dview import callback_disable, callback_enable
from sverchok.utils.mesh.mesh_transport import iter_meshes
from sverchok.utils.mesh.mesh_draw_data import domain_colors, object_groups
from sverchok.nodes.viz.viewer_draw_mk5 import build_geom, view_3d_geom


def color_prop(name, value):
    return FloatVectorProperty(name=name, subtype='COLOR', size=4, min=0, max=1,
                               default=value, update=updateNode)


class SvMeshDrawNode(SverchCustomTreeNode, bpy.types.Node):
    """Draw Mesh geometry and inspect object, vertex, edge or face data."""
    bl_idname = 'SvMeshDrawNode'
    bl_label = 'Mesh Draw'
    bl_icon = 'GREASEPENCIL'
    sv_icon = 'SV_DRAW_VIEWER'

    activate: BoolProperty(name='Show', default=True, update=updateNode)
    display_verts: BoolProperty(name='Vertices', default=False, update=updateNode)
    display_edges: BoolProperty(name='Edges', default=True, update=updateNode)
    display_faces: BoolProperty(name='Faces', default=True, update=updateNode)
    domain: EnumProperty(name='Domain', items=[
        ('OBJECT', 'Object', 'One value per mesh'),
        ('VERTEX', 'Vertex', 'Values indexed by vertices'),
        ('EDGE', 'Edge', 'Values indexed by explicit mesh edges'),
        ('FACE', 'Face', 'Values indexed by polygons')],
        default='FACE', update=updateNode)
    display_mode: EnumProperty(name='Display', items=[
        ('UNIFORM', 'Uniform', 'Geometry without attribute data'),
        ('SCALAR', 'Scalar', 'Map numbers to a colour gradient'),
        ('BOOLEAN', 'Boolean', 'Two colours for False and True'),
        ('COLOR', 'Color', 'Direct RGB or RGBA data')],
        default='UNIFORM', update=updateNode)
    auto_range: BoolProperty(name='Auto Range', default=True, update=updateNode)
    range_min: FloatProperty(name='Min', default=0, update=updateNode)
    range_max: FloatProperty(name='Max', default=1, update=updateNode)
    low_color: color_prop('Low / False', (0.12, 0.3, 0.9, 1))
    high_color: color_prop('High / True', (0.95, 0.2, 0.1, 1))
    invalid_color: color_prop('Invalid', (0.7, 0.1, 0.7, 1))
    masked_color: color_prop('Masked', (0.2, 0.2, 0.2, 1))
    vertex_color: color_prop('Vertex Color', (0.9, 0.9, 0.95, 1))
    edge_color: color_prop('Edge Color', (0.2, 0.2, 0.2, 1))
    face_color: color_prop('Face Color', (0.14, 0.54, 0.81, 1))
    point_size: IntProperty(name='Point Size', min=1, default=5, update=updateNode)
    line_width: IntProperty(name='Line Width', min=1, default=2, update=updateNode)
    shade_mode: EnumProperty(name='Shading', items=[
        ('flat', 'Flat', 'Unlit colours'), ('facet', 'Facet', 'Face lighting'),
        ('smooth', 'Smooth', 'Interpolated vertex normals')],
        default='flat', update=updateNode)
    depth_offset: FloatProperty(name='Depth Offset', min=0, max=0.05,
                                default=0.002, precision=4, update=updateNode)

    def sv_init(self, context):
        self.inputs.new('SvMeshSocket', 'Mesh')
        self.inputs.new('SvStringsSocket', 'Data')
        self.inputs.new('SvStringsSocket', 'Mask')
        self.inputs.new('SvMatrixSocket', 'Matrix')

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        row.prop(self, 'activate', text='', icon='HIDE_OFF' if self.activate else 'HIDE_ON')
        row.prop(self, 'display_verts', text='V', toggle=True)
        row.prop(self, 'display_edges', text='E', toggle=True)
        row.prop(self, 'display_faces', text='F', toggle=True)
        layout.prop(self, 'display_mode')
        if self.display_mode != 'UNIFORM':
            layout.prop(self, 'domain')
        if self.display_mode in ('SCALAR', 'BOOLEAN'):
            row = layout.row(align=True)
            row.prop(self, 'low_color', text='')
            row.prop(self, 'high_color', text='')
        if self.display_mode == 'SCALAR':
            layout.prop(self, 'auto_range')
            if not self.auto_range:
                row = layout.row(align=True)
                row.prop(self, 'range_min')
                row.prop(self, 'range_max')

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)
        layout.prop(self, 'vertex_color')
        layout.prop(self, 'edge_color')
        layout.prop(self, 'face_color')
        layout.prop(self, 'masked_color')
        layout.prop(self, 'invalid_color')
        layout.prop(self, 'shade_mode')
        layout.prop(self, 'point_size')
        layout.prop(self, 'line_width')
        layout.prop(self, 'depth_offset')

    def create_config(self):
        domain = self.domain if self.display_mode != 'UNIFORM' else None
        return SimpleNamespace(
            draw_verts=self.display_verts, draw_edges=self.display_edges,
            draw_polys=self.display_faces, point_size=self.point_size,
            line_width=self.line_width, random_colors=False,
            color_per_point=domain in ('OBJECT', 'VERTEX'),
            color_per_edge=domain in ('OBJECT', 'EDGE'),
            color_per_polygon=domain in ('OBJECT', 'FACE'),
            polygon_use_vertex_color=domain == 'VERTEX',
            edges_use_vertex_color=domain == 'VERTEX',
            shade_mode=self.shade_mode, light=(0.2, 0.6, 0.4),
            face_culling='NONE', all_triangles=False,
            handle_concave_quads=True, dashed=False, dash=(0., 0.),
            depth_offset=self.depth_offset, see_through_edges=True,
            tint_back_faces=False, custom_ns=None)

    def build_preview(self):
        """Prepare CPU batches, also testable without a GPU context."""
        meshes = list(iter_meshes(self.inputs['Mesh'].sv_get(deepcopy=False, default=[])))
        cfg = self.create_config()
        if not meshes:
            return None, cfg
        vcol, ecol, pcol = [[self.vertex_color[:]]], [[self.edge_color[:]]], [[self.face_color[:]]]
        if self.display_mode != 'UNIFORM':
            if not self.inputs['Data'].is_linked:
                raise ValueError('Connect Data or choose Uniform display')
            groups = self.inputs['Data'].sv_get(deepcopy=False)
            masks = self.inputs['Mask'].sv_get(deepcopy=False) if self.inputs['Mask'].is_linked else None
            colors = domain_colors(meshes, self.domain, self.display_mode, groups, masks,
                                  low=self.low_color, high=self.high_color,
                                  masked=self.masked_color, invalid=self.invalid_color,
                                  value_range=None if self.auto_range else
                                              (self.range_min, self.range_max))
            if self.domain in ('OBJECT', 'VERTEX'):
                vcol = colors
            if self.domain in ('OBJECT', 'EDGE'):
                ecol = colors
            if self.domain in ('OBJECT', 'FACE'):
                pcol = colors

        mats = []
        if self.inputs['Matrix'].is_linked:
            mats = object_groups(self.inputs['Matrix'].sv_get(deepcopy=False), len(meshes), 'Matrix')
        geom = build_geom(cfg, [m.vertices for m in meshes], [m.edges for m in meshes],
                          [m.faces for m in meshes], mats, vcol, ecol, pcol, 1)
        return geom, cfg

    def process(self):
        if bpy.app.background:
            return
        n_id = node_id(self)
        callback_disable(n_id)
        if not (self.activate and self.id_data.sv_show and self.inputs['Mesh'].is_linked):
            return
        geom, cfg = self.build_preview()
        if geom is not None:
            callback_enable(n_id, {'tree_name': self.id_data.name[:],
                                  'custom_function': view_3d_geom, 'args': (geom, cfg)})

    def sv_free(self):
        callback_disable(node_id(self))

    def toggle_viewer(self, context):
        self.activate = not self.activate

    def show_viewport(self, is_show):
        if is_show and self.activate:
            self.process()
        else:
            callback_disable(node_id(self))


register, unregister = bpy.utils.register_classes_factory([SvMeshDrawNode])
