# This file is part of project Sverchok. It's copyrighted by the contributors
# recorded in the version control history of the file, available from
# its original location https://github.com/nortikin/sverchok/commit/master
#
# SPDX-License-Identifier: GPL3
# License-Filename: LICENSE

# made by: Alessandro Zomparelli
# url: www.alessandrozomparelli.com

from dataclasses import fields

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from sverchok.data_structure import updateNode
from sverchok.node_tree import SverchCustomTreeNode
from sverchok.utils.gcode import Settings, generate
from sverchok.utils.gcode_io import atomic_output, output_path
from sverchok.utils.sv_text_io_common import TEXT_IO_CALLBACK


def _custom_code(name, label):
    if not name:
        return ''
    text = bpy.data.texts.get(name)
    if text is None:
        raise ValueError(f"{label} G-code text not found: {name}")
    return text.as_string().rstrip('\n') + '\n'


class SvExportGcodeNode(SverchCustomTreeNode, bpy.types.Node):
    """
    Triggers: Export G-code from vertices position
    Tooltip: Generate a gcode file from a list of vertices
    """
    bl_idname = 'SvExportGcodeNode'
    bl_label = 'Export G-code'
    bl_icon = 'COPYDOWN'

    auto_export: BoolProperty(
        name="Auto Export", default=False,
        description="Replace the G-code file on each node evaluation")
    areas_nozzle_section = [
            ("SQUR", "Square", ""),
            ("CRCL", "Circle", ""),
            ("BOTH", "Both", "")
        ]

    folder: StringProperty(name="File", default="", subtype='FILE_PATH')
    pull: FloatProperty(name="Pull", default=5.0, min=0, soft_max=10, update=updateNode)
    push: FloatProperty(name="Push", default=5.0, min=0, soft_max=10, update=updateNode)
    dz: FloatProperty(name="dz", default=2.0, min=0, soft_max=20, update=updateNode)
    flow_mult: FloatProperty(name="Flow Mult", default=1.0, min=0, soft_max=3, update=updateNode)
    feed_horizontal: IntProperty(name="Feed Horizontal", default=2000, min=1, soft_max=20000, update=updateNode)
    feed_vertical: IntProperty(name="Feed Vertical", default=500, min=1, soft_max=20000, update=updateNode)
    feed: IntProperty(name="Feed Rate (F)", default=1000, min=1, soft_max=20000, update=updateNode)
    start_code: StringProperty(name="Start", default='')
    end_code: StringProperty(name="End", default='')
    auto_sort: BoolProperty(name="Auto Sort", default=True, update=updateNode)
    close_all: BoolProperty(name="Close Shapes", default=False, update=updateNode)
    nozzle: FloatProperty(name="Nozzle", default=0.4, min=0, soft_max=10, update=updateNode)
    layer_height: FloatProperty(name="Layer Height", default=0.1, min=0, soft_max=10, update=updateNode)
    filament: FloatProperty(name="Filament (\u03A6)", default=1.75, min=0.0001, soft_max=120, update=updateNode)
    scale_all: FloatProperty(name="Scale", default=1.0, min=0.1, soft_max=100000.0, update=updateNode)

    gcode_mode: EnumProperty(items=[
            ("CONT", "Continuous", ""),
            ("RETR", "Retraction", "")
        ], default='CONT', name="Mode", update=updateNode)
    nozzle_section: EnumProperty(items=areas_nozzle_section, default='SQUR', name="Section", update=updateNode)

    def sv_init(self, context):
        self.inputs.new('SvStringsSocket', 'Layer Height').prop_name = 'layer_height'
        self.inputs.new('SvStringsSocket', 'Flow Mult').prop_name = 'flow_mult'
        self.inputs.new('SvVerticesSocket', 'Vertices')

        self.outputs.new('SvStringsSocket', 'Info')
        self.outputs.new('SvVerticesSocket', 'Vertices')
        self.outputs.new('SvStringsSocket', 'Printed Edges')
        self.outputs.new('SvStringsSocket', 'Travel Edges')

    def draw_buttons(self, context, layout):
        col = layout.column(align=True)
        col.prop(self, 'folder', text='')
        col.prop(self, 'auto_export')
        col.prop(self, 'gcode_mode', expand=True)
        col.label(text="Extrusion:", icon='MOD_FLUIDSIM')
        col.prop(self, 'filament')
        col.prop(self, 'nozzle')
        col.prop(self, 'nozzle_section')
        col.separator()
        col.label(text="Speed (Feed Rate F):", icon='DRIVER')
        col.prop(self, 'feed', text='Print')
        col.prop(self, 'scale_all', text='Scale')
        if self.gcode_mode == 'RETR':
            col.prop(self, 'feed_vertical', text='Z Lift')
            col.prop(self, 'feed_horizontal', text='Travel')
        col.separator()
        if self.gcode_mode == 'RETR':
            col.label(text="Retraction:", icon='NOCURVE')
            col.prop(self, 'pull', text='Retraction')
            col.prop(self, 'dz', text='Z Hop')
            col.prop(self, 'push', text='Preload')
            col.prop(self, 'auto_sort', text="Sort Layers (z)")
            col.prop(self, 'close_all')
            col.separator()
        col.label(text='Custom Code:', icon='SCRIPT')
        col.prop_search(self, 'start_code', bpy.data, 'texts')
        col.prop_search(self, 'end_code', bpy.data, 'texts')
        col.separator()
        row = col.row(align=True)
        row.scale_y = 4.0
        row.operator(TEXT_IO_CALLBACK, text='Export G-code').fn_name = 'export_gcode'

    def process(self):
        if not self.inputs['Vertices'].is_linked:
            return
        if self.auto_export:
            self.export_gcode()
        elif any(socket.is_linked for socket in self.outputs):
            self._evaluate()

    def export_gcode(self):
        if not self.inputs['Vertices'].is_linked:
            raise ValueError("Connect Vertices before exporting G-code")
        path = output_path(self.folder, bpy.data.filepath, bpy.path.abspath)
        start = _custom_code(self.start_code, "Start")
        end = _custom_code(self.end_code, "End")
        with atomic_output(path) as stream:
            stream.write(start)
            self._evaluate(stream)
            stream.write(end)
        self.info("Saved G-code to %s", path)

    def _evaluate(self, stream=None):
        settings = Settings(**{f.name: getattr(self, f.name) for f in fields(Settings)})
        info, vertices, printed, travel = self.outputs
        # Older .blend files may have sockets without prop_name.
        preview = generate(
            self.inputs['Vertices'].sv_get(deepcopy=False),
            self.inputs['Flow Mult'].sv_get(default=[[self.flow_mult]], deepcopy=False),
            self.inputs['Layer Height'].sv_get(default=[[self.layer_height]], deepcopy=False),
            settings, stream, want_vertices=vertices.is_linked,
            want_printed=printed.is_linked, want_travel=travel.is_linked)
        if info.is_linked:
            info.sv_set(preview.info)
        for socket, data in zip((vertices, printed, travel), preview[1:]):
            if socket.is_linked:
                socket.sv_set([data])


def register():
    bpy.utils.register_class(SvExportGcodeNode)


def unregister():
    bpy.utils.unregister_class(SvExportGcodeNode)
