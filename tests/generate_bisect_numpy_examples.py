# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate and round-trip real Sverchok JSON examples in Blender.

blender -b --factory-startup --python-exit-code 1 \
    --python tests/generate_bisect_numpy_examples.py -- /tmp/bisect-examples

No external files, custom scripts in nodes, or GPU drawing are required.
The Viewer Draw nodes are retained in the exports for interactive preview.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
import sverchok
from sverchok.utils.sv_json_export import JSONExporter
from sverchok.utils.sv_json_import import JSONImporter
from sverchok.core.update_system import SearchTree


def add(tree, kind, name, xy, **props):
    node = tree.nodes.new(kind)
    node.name = name
    node.label = name
    node.location = xy
    node.width = 180
    for key, value in props.items():
        setattr(node, key, value)
    return node


def link(tree, a, output, b, input):
    tree.links.new(a.outputs[output], b.inputs[input])


def build(tree, case):
    with tree.init_tree():
        if case == '04 Hollow torus':
            source = add(tree, 'SvTorusNodeMK2', 'Closed torus', (0, 160),
                         torus_R=2., torus_r=.6, torus_n1=48, torus_n2=17)
            vs, fs = 'Vertices', 'Polygons'
        else:
            source = add(tree, 'SvBoxNodeMk2', 'Box', (0, 160),
                         Size=2., Divx=1, Divy=1, Divz=1)
            vs, fs = 'Vers', 'Pols'
        matrix = add(tree, 'SvMatrixInNodeMK4', 'Cut plane', (250, -140))
        if case == '03 Multiple sections':
            heights = add(tree, 'SvGenNumberRange', 'Five heights', (-250,-140),
                          range_mode='RANGE_COUNT', start_float=-.8,
                          stop_float=.8, count_=5)
            locations = add(tree, 'GenVectorsNode', 'Z locations', (0,-140))
            link(tree, heights, 'Range', locations, 'Z')
            link(tree, locations, 'Vectors', matrix, 'Location')
        else:
            matrix.location_ = (0.,0.,.137 if case == '04 Hollow torus' else 0.)
        is_section = case == '03 Multiple sections'
        fill = case in ('02 Closed half box', '04 Hollow torus')
        bisect = add(tree, 'SvBisectNodeMK2', 'Bisect MK2', (510,160),
                     inner=fill or is_section, outer=is_section,
                     fill=fill, correct_output='FLAT', input_mode='LEGACY')
        viewer = add(tree, 'SvViewerDrawMk4', 'Result', (780,160))
        link(tree, source, vs, bisect, 'vertices')
        link(tree, source, fs, bisect, 'edg_pol')
        link(tree, matrix, 'Matrices', bisect, 'cut_matrix')
        for output, input in (('vertices','Vertices'), ('edges','Edges'),
                              ('polygons','Polygons')):
            link(tree, bisect, output, viewer, input)
    tree.update()


def evaluate(tree, case):
    # Use Sverchok's actual socket-transfer and implicit-conversion machinery.
    # Calling process() directly leaves linked input sockets without data.
    # A synchronous traversal avoids dependency on GUI timers in background
    # Blender; errors must propagate rather than being logged and suppressed.
    graph = SearchTree(tree)
    for node in graph.sort_nodes(list(tree.nodes)):
        graph.update_node(node, suppress=False)
    viewer = tree.nodes['Result']
    v,e,f = [viewer.inputs[name].sv_get(deepcopy=True)
             for name in ('Vertices','Edges','Polygons')]
    assert len(v) == len(e) == len(f)
    if case == '01 Split box':
        assert len(v) == 1 and len(v[0]) == 12 and len(f[0]) == 10
    elif case == '02 Closed half box':
        assert len(v) == 1 and len(v[0]) == 8 and len(f[0]) == 6
        assert np.all(np.asarray(v[0])[:,2] >= -1e-5)
    elif case == '03 Multiple sections':
        assert len(v) == 5
        for vertices,edges,faces,z in zip(v,e,f,np.linspace(-.8,.8,5)):
            assert len(vertices) == len(edges) == 4 and len(faces) == 0
            assert np.allclose(np.asarray(vertices)[:,2],z,atol=1e-5)
    elif case == '04 Hollow torus':
        assert len(v) == 1
        verts = np.asarray(v[0])
        cap = [face for face in f[0] if np.allclose(verts[face,2],.137,atol=1e-5)]
        assert cap and all(len(face) == 3 for face in cap)
        incidence = Counter(tuple(sorted((a,b))) for face in f[0]
                            for a,b in zip(face,face[1:]+face[:1]))
        assert set(incidence.values()) == {2}
        # Triangle centroids cannot cover the central hole.
        assert min(np.linalg.norm(verts[face].mean(axis=0)[:2]) for face in cap) > 1.3
    return v,e,f


def signature(tree):
    return sorted((link.from_node.name, link.from_socket.name,
                   link.to_node.name, link.to_socket.name) for link in tree.links)


def main():
    directory = Path(sys.argv[sys.argv.index('--')+1])
    directory.mkdir(parents=True, exist_ok=True)
    assert bpy.ops.preferences.addon_enable(module='sverchok') == {'FINISHED'}
    try:
        for case in ('01 Split box','02 Closed half box',
                     '03 Multiple sections','04 Hollow torus'):
            original = bpy.data.node_groups.new(case,'SverchCustomTreeType')
            imported = bpy.data.node_groups.new(case+' imported','SverchCustomTreeType')
            try:
                print(f'Building and evaluating example: {case}',flush=True)
                build(original,case)
                expected = evaluate(original,case)
                data = JSONExporter.get_tree_structure(original)
                path = directory / (case+'.json')
                path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',
                                encoding='utf-8')
                # In CI also verify the exact files shipped in the Examples
                # menu, rather than only testing freshly generated exports.
                import_path = (ROOT / 'json_examples' / 'Bisect MK2' / path.name
                               if '--check-committed' in sys.argv else path)
                print(f'Reimporting example: {import_path}',flush=True)
                importer = JSONImporter.init_from_path(str(import_path))
                importer.import_into_tree(imported)
                assert not importer.has_fails, importer.fail_massage
                assert len(original.nodes) == len(imported.nodes)
                assert signature(original) == signature(imported)
                for name in original.nodes.keys():
                    a,b = original.nodes[name], imported.nodes[name]
                    assert a.bl_idname == b.bl_idname
                    assert [s.name for s in a.inputs] == [s.name for s in b.inputs]
                    assert [s.identifier for s in a.inputs] == [s.identifier for s in b.inputs]
                    assert [s.name for s in a.outputs] == [s.name for s in b.outputs]
                    assert [s.identifier for s in a.outputs] == [s.identifier for s in b.outputs]
                    assert np.allclose(a.location,b.location,atol=1e-5), name
                actual = evaluate(imported,case)
                for a,b in zip(expected,actual):
                    assert len(a) == len(b)
                    for x,y in zip(a,b):
                        # Faces are ragged; use plain lists for exact checks.
                        assert list(map(list,x)) == list(map(list,y)), case
                print(f'BISECT EXAMPLE ROUNDTRIP OK: {path.name}',flush=True)
                # Retain exact exported JSON in the CI log as well as the
                # downloadable artifact, for review and later inclusion.
                print('BISECT_EXAMPLE_JSON '+json.dumps(
                    {'filename':path.name,'tree':data},separators=(',',':')),flush=True)
            finally:
                bpy.data.node_groups.remove(imported)
                bpy.data.node_groups.remove(original)
    finally:
        bpy.ops.preferences.addon_disable(module='sverchok')


if __name__ == '__main__':
    main()
