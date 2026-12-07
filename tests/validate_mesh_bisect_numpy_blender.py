# SPDX-License-Identifier: GPL-3.0-or-later
"""Real Blender registration and node processing smoke test.

From the Sverchok root:

  blender -b --factory-startup \
    --python tests/validate_mesh_bisect_numpy_blender.py

Imports the working tree, not Blender's installed Sverchok copy.
"""
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
import sverchok
from sverchok import old_nodes
from sverchok.utils.sv_bmesh_utils import bmesh_from_pydata
from sverchok.utils.sv_json_export import JSONExporter
from sverchok.utils.sv_json_import import JSONImporter

V = [(-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,1,-1),
     (-1,-1,1), (1,-1,1), (1,1,1), (-1,1,1)]
F = [[0,3,2,1], [4,5,6,7], [0,1,5,4],
     [1,2,6,5], [2,3,7,6], [3,0,4,7]]

# Enable through Blender so AddonPreferences exists during registration.
assert bpy.ops.preferences.addon_enable(module='sverchok') == {'FINISHED'}
assert bpy.context.preferences.addons.get('sverchok') is not None
try:
    tree = bpy.data.node_groups.new('Bisect NumPy smoke', 'SverchCustomTreeType')
    try:
        assert old_nodes.is_old('SvBisectNode')
        assert not old_nodes.is_old('SvBisectNodeMK2')
        old_nodes.register_old('SvBisectNode')
        legacy = tree.nodes.new('SvBisectNode')
        candidate = tree.nodes.new('SvBisectNodeMK2')
        assert candidate.implementation == 'NUMPY'
        assert legacy.replacement_nodes[0][0] == 'SvBisectNodeMK2'
        candidate.migrate_from(legacy)
        assert candidate.implementation == 'BMESH'
        # Exact legacy geometry and index order with the BMesh alternative.
        bm = bmesh_from_pydata(V, [], F)
        try:
            for inner,outer,fill in ((False,False,False),(True,False,False),
                                     (False,True,True),(True,False,True),
                                     (True,True,False)):
                for n in (legacy,candidate):
                    n.inner,n.outer,n.fill = inner,outer,fill
                mats = [Matrix.Identity(4),Matrix.Translation((0,0,.137))]
                expected = legacy.process_data([[bm],[mats]])
                actual = candidate.process_data([[V],[F],[mats]])
                for a,b in zip(expected,actual):
                    assert [list(map(list,g)) for g in a] == [list(map(list,g)) for g in b]
        finally:
            bm.free()
        # A saved original node must still import as the original ID, not MK2.
        exported = JSONExporter.get_tree_structure(tree)
        restored = bpy.data.node_groups.new('Bisect legacy compatibility','SverchCustomTreeType')
        try:
            importer = JSONImporter(exported)
            importer.import_into_tree(restored)
            assert not importer.has_fails, importer.fail_massage
            assert restored.nodes[legacy.name].bl_idname == 'SvBisectNode'
            assert restored.nodes[candidate.name].implementation == 'BMESH'
        finally:
            bpy.data.node_groups.remove(restored)
        candidate.implementation = 'NUMPY'
        candidate.inner = candidate.outer = candidate.fill = False
        for node in (legacy, candidate):
            assert [sock.name for sock in node.inputs] == ['vertices', 'edg_pol', 'cut_matrix']
            assert [sock.name for sock in node.outputs] == ['vertices', 'edges', 'polygons']
        assert candidate.bl_idname != legacy.bl_idname
        candidate.inner = True
        candidate.fill = True
        verts, edges, faces = candidate.process_data(
            [[V], [F], [[Matrix.Identity(4)]]])
        assert len(verts) == len(edges) == len(faces) == 1
        assert len(verts[0]) == 8 and len(faces[0]) == 6
        # Hollow cube: the cap must have a hole, and the complete result
        # must have exactly two incident faces on each undirected edge.
        from collections import Counter
        hollow_v = V + [tuple(.4*x for x in v) for v in V]
        hollow_f = F + [[i+8 for i in reversed(f)] for f in F]
        hv, he, hf = candidate.process_data(
            [[hollow_v], [hollow_f], [[Matrix.Identity(4)]]])
        assert len(hv[0]) == 16
        incidence = Counter(tuple(sorted((a,b))) for face in hf[0]
                            for a,b in zip(face,face[1:]+face[:1]))
        assert set(incidence.values()) == {2}
        cap = [face for face in hf[0] if all(abs(hv[0][i][2]) < 1e-8 for i in face)]
        assert len(cap) == 8 and all(len(face) == 3 for face in cap)
        candidate.correct_output = 'FLAT'
        mats = [Matrix.Translation((0, 0, z)) for z in (-0.5, 0.5, 2.)]
        many = candidate.process_data([[V], [F], [mats]])
        expected = [candidate.process_data([[V], [F], [[mat]]]) for mat in mats]
        for output, single in zip(many, zip(*expected)):
            assert output == [x[0] for x in single]
        candidate.out_np = (True, True)
        many = candidate.process_data([[V], [F], [mats]])
        assert all(hasattr(v, 'shape') for v in many[0] + many[1])
        # All output modes preserve list matching and index offsets.
        candidate.out_np = (False, False)
        candidate.remove_empty = True
        flat = candidate.process_data([[V], [F], [mats]])
        assert [len(x) for x in flat] == [2,2,2]
        candidate.correct_output = 'NONE'
        nested = candidate.process_data([[V], [F], [mats]])
        assert nested == tuple([x] for x in flat)
        candidate.correct_output = 'JOIN'
        for flags in ((False,False),(True,False),(False,True),(True,True)):
            candidate.out_np = flags
            jv,je,jf = candidate.process_data([[V], [F], [mats]])
            assert len(jv) == len(je) == len(jf) == 1
            assert isinstance(jv[0], np.ndarray) == flags[0]
            assert isinstance(je[0], np.ndarray) == flags[1]
            assert len(jv[0]) == sum(map(len,flat[0]))
            assert len(je[0]) == sum(map(len,flat[1]))
            assert len(jf[0]) == sum(map(len,flat[2]))
            assert all(0 <= i < len(jv[0]) for face in jf[0] for i in face)
        candidate.out_np = (False,False)
        candidate.correct_output = 'FLAT'
        candidate.slice_mode = True
        per_object = candidate.process_data([[V,V], [F,F], mats[:2]])
        assert per_object == flat
        candidate.slice_mode = False
        from_iterator = candidate.process_data([[V], [F], [iter(mats)]])
        assert from_iterator == flat
        candidate.inner = candidate.outer = True
        candidate.fill = False
        section = candidate.process_data([[V], [F], [[Matrix.Identity(4)]]])
        assert len(section[0][0]) == len(section[1][0]) == 4
        assert section[2] == [[]]
        print('BLENDER BISECT NODE SMOKE: OK (registration, sockets, hollow cube, multiple planes, output modes, section)')
    finally:
        bpy.data.node_groups.remove(tree)
finally:
    bpy.ops.preferences.addon_disable(module='sverchok')
