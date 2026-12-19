# SPDX-License-Identifier: GPL-3.0-or-later
"""Space Colonization generator: Blender adapter for the standalone kernel."""
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import (
    Matrix_generate, list_match_func, numpy_list_match_modes, updateNode,
)
from sverchok.utils.modules.space_colonization import SpaceColonization


def _scalar_values(data):
    return [value for group in data for value in group]


class SvSpaceColonizationNode(SverchCustomTreeNode, bpy.types.Node):
    """Grow a branching forest towards attraction points."""
    bl_idname = 'SvSpaceColonizationNode'
    bl_label = 'Space Colonization'
    bl_icon = 'OUTLINER_OB_CURVE'

    max_iterations: IntProperty(name="Max Iterations", default=100, min=0, update=updateNode)
    max_vertices: IntProperty(name="Max Vertices", default=100000, min=0, update=updateNode,
                              description="Maximum total vertices per forest; 0 disables the cap")
    max_children: IntProperty(name="Max Children", default=2, min=1, update=updateNode)
    branch_length: FloatProperty(name="Branch Length", default=0.05, min=0.000001,
                                 precision=4, update=updateNode)
    kill_distance: FloatProperty(name="Kill Distance", default=0.05, min=0, precision=4,
                                 update=updateNode)
    influence_radius: FloatProperty(name="Influence Radius", default=2.0, min=0, precision=4,
                                    description="0 means unlimited influence", update=updateNode)
    tropism: FloatVectorProperty(name="Tropism", size=3, default=(0, 0, 0), update=updateNode)
    tip_radius: FloatProperty(name="Tip Radius", default=0.01, min=0, precision=4,
                              update=updateNode)
    radius_exponent: FloatProperty(name="Radius Exponent", default=2.0, min=0.000001,
                                   precision=3, update=updateNode)
    list_match: EnumProperty(name="List Match", items=numpy_list_match_modes,
                             default='REPEAT', update=updateNode)
    implementation: EnumProperty(name="Implementation", items=[
        ('AUTO', 'Auto', 'Use SciPy spatial search if available, otherwise NumPy; no JIT'),
        ('NUMPY', 'NumPy', 'Bounded-memory NumPy, without optional dependencies'),
        ('SCIPY', 'SciPy', 'SciPy spatial search if available, otherwise NumPy'),
        ('NUMBA', 'Numba', 'Optional fused JIT kernels without SciPy'),
        ('NUMBA_SCIPY', 'Numba + SciPy', 'JIT kernels with optional SciPy spatial search'),
    ], default='AUTO', update=updateNode)
    output_numpy: BoolProperty(name="Output NumPy", default=False, update=updateNode)

    def sv_init(self, context):
        self.width = 180
        self.inputs.new('SvVerticesSocket', 'Attractors')
        self.inputs.new('SvVerticesSocket', 'Root Points')
        for name, prop in (
            ('Max Iterations', 'max_iterations'),
            ('Max Vertices', 'max_vertices'),
            ('Branch Length', 'branch_length'),
            ('Kill Distance', 'kill_distance'),
            ('Influence Radius', 'influence_radius'),
            ('Max Children', 'max_children'),
            ('Tip Radius', 'tip_radius'),
            ('Radius Exponent', 'radius_exponent'),
        ):
            self.inputs.new('SvStringsSocket', name).prop_name = prop
        self.inputs.new('SvVerticesSocket', 'Tropism').prop_name = 'tropism'

        for socket_type, name in (
            ('SvVerticesSocket', 'Vertices'),
            ('SvStringsSocket', 'Edges'),
            ('SvStringsSocket', 'Radii'),
            ('SvStringsSocket', 'Tips Mask'),
            ('SvMatrixSocket', 'Tip Matrices'),
            ('SvStringsSocket', 'Parent Index'),
            ('SvStringsSocket', 'Generation'),
            ('SvVerticesSocket', 'Remaining Attractors'),
            ('SvStringsSocket', 'Stop Reason'),
        ):
            self.outputs.new(socket_type, name)

    def sv_draw_buttons_ext(self, context, layout):
        layout.prop(self, 'implementation')
        layout.prop(self, 'list_match')
        layout.prop(self, 'output_numpy')

    def process(self):
        names = [s.name for s in self.outputs if s.is_linked]
        if not names:
            return
        result = {name: [] for name in names}
        # Object-level matching: each cloud forms one forest. An empty cloud
        # preserves an empty object, rather than silently dropping its position.
        clouds = self.inputs['Attractors'].sv_get(default=[], deepcopy=False)
        roots = self.inputs['Root Points'].sv_get(default=[[]], deepcopy=False)
        vectors = _scalar_values(self.inputs['Tropism'].sv_get(deepcopy=False))
        settings = [_scalar_values(self.inputs[name].sv_get(deepcopy=False)) for name in (
            'Max Iterations', 'Max Vertices', 'Branch Length', 'Kill Distance',
            'Influence Radius', 'Max Children', 'Tip Radius', 'Radius Exponent')]
        if len(clouds) and len(roots) and len(vectors) and all(len(s) for s in settings):
            matched = list_match_func[self.list_match]([clouds, roots, vectors, *settings])
            for cloud, root, tropism, iterations, cap, length, kill, influence, children, radius, exponent in zip(*matched):
                if not len(cloud):
                    for name in names:
                        if name != 'Tip Matrices':
                            if name == 'Stop Reason':
                                empty = ['empty_input']
                            elif self.output_numpy:
                                shape = {'Vertices': (0, 3), 'Edges': (0, 2),
                                         'Remaining Attractors': (0, 3)}.get(name, (0,))
                                dtype = {'Edges': np.intp, 'Parent Index': np.intp,
                                         'Generation': np.intp, 'Tips Mask': bool}.get(name, float)
                                empty = np.empty(shape, dtype=dtype)
                            else:
                                empty = []
                            result[name].append(empty)
                    continue
                forest = SpaceColonization(
                    cloud, root, max_iterations=iterations, max_vertices=cap,
                    branch_length=length, kill_distance=kill, influence_radius=influence,
                    max_children=children, tropism=tropism, backend=self.implementation,
                )
                forest.iterate()

                # Only evaluate linked outputs; matrix socket expects a flat
                # list of Blender Matrix values. Conversion is adapter-only.
                extract = {
                    'Vertices': forest.vertices,
                    'Edges': forest.edges,
                    'Radii': lambda: forest.radii(radius, exponent),
                    'Tips Mask': forest.tips_mask,
                    'Parent Index': lambda: forest.parents,
                    'Generation': lambda: forest.generations,
                    'Remaining Attractors': forest.remaining_attractors,
                    'Stop Reason': lambda: [forest.stop_reason],
                }
                for name in names:
                    if name == 'Tip Matrices':
                        result[name].extend(Matrix_generate(forest.tip_matrices().tolist()))
                    else:
                        value = extract[name]()
                        if name != 'Stop Reason':
                            if self.output_numpy:
                                value = np.asarray(value)
                            elif hasattr(value, 'tolist'):
                                value = value.tolist()
                        result[name].append(value)
        for name, value in result.items():
            self.outputs[name].sv_set(value)


def register():
    bpy.utils.register_class(SvSpaceColonizationNode)


def unregister():
    bpy.utils.unregister_class(SvSpaceColonizationNode)
