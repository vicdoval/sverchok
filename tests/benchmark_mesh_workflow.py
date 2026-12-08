# SPDX-License-Identifier: GPL-3.0-or-later
"""Real Sverchok nodes + socket transfer; one fresh Blender process per case.

Usage: blender -b --addons sverchok --python-exit-code 1 --python this.py -- lists 32
The driver calls process() in topological order, with the production socket
transfer function. It excludes event scheduling, UI redraw and GPU rendering.
RSS is the Linux process high-water mark, including Blender and addon startup.
"""
import csv
import gc
import resource
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
import bpy
import numpy as np
from sverchok.core.update_system import prepare_input_data

MODES = ('lists', 'numpy', 'mesh', 'mesh_direct', 'numpy_area', 'mesh_area',
         'mesh_viewer', 'mesh_combined', 'numpy_fast', 'numpy_hybrid')


def build(mode, n):
    native = mode.startswith('mesh')
    numpy = mode.startswith('numpy')
    hybrid = mode == 'numpy_hybrid'
    tree = bpy.data.node_groups.new('Mesh workflow benchmark', 'SverchCustomTreeType')
    tree.sv_process = False
    def node(kind):
        result = tree.nodes.new(kind)
        if hasattr(result, 'mesh_input_mode'):
            result.mesh_input_mode = 'MESH' if native else 'COMPONENTS'
        if hasattr(result, 'mesh_output_mode'):
            result.mesh_output_mode = 'MESH' if native else 'COMPONENTS'
        return result

    plane = node('SvPlaneNodeMk3')
    plane.numx = plane.numy = n
    plane.sizex = plane.sizey = 10
    plane.out_np = (numpy,)*3
    sub = node('SvSubdivideNodeMK2')
    sub.cuts = 1
    # Legacy fast viewer expects Python polygon rows for its sampling test.
    sub.out_np = (numpy, numpy and not hybrid,
                  numpy and mode not in ('numpy_fast', 'numpy_hybrid'), False)
    move = node('SvMoveNodeMk3')
    move.movement_vectors = (0.25, 0.5, 1)
    rotate = node('SvRotationNodeMk3')
    rotate.angle_ = 0.3
    scale = node('SvScaleNodeMk3')
    scale.scale = (1.5, 1.5, 1)
    for transform in (move, rotate, scale):
        # Mesh native kernels can use the NumPy route without list roundtrips.
        transform.output_numpy = native or numpy
    normals = node('SvGetNormalsNodeMk2')
    normals.implementation = 'MWE'
    normals.planar_faces = True
    normals.output_numpy = native or numpy
    area = node('SvAreaNodeMK2')
    area.sum_faces = True
    area.use_numpy = mode in ('numpy_area', 'mesh_area', 'mesh_combined', 'numpy_fast', 'numpy_hybrid')
    viewer = node('SvMeshViewer')
    viewer.is_active = True
    # Baseline modes rebuild exactly. numpy_fast/hybrid additionally measure
    # legacy heuristic reuse (not a general exact-connectivity guarantee).
    viewer.fast_mesh_update = mode in ('mesh_viewer', 'mesh_combined', 'numpy_fast', 'numpy_hybrid')

    def link(a, out, b, inp):
        tree.links.new(a.outputs[out], b.inputs[inp])

    if native:
        for a,b in ((plane,sub),(sub,move),(move,rotate),(rotate,scale),
                    (scale,normals),(scale,area),(scale,viewer)):
            link(a,'Mesh',b,'Mesh')
    else:
        for a,an,b,bn in ((plane,'Polygons',sub,'Faces'),):
            link(a,an,b,bn)
        for name in ('Vertices','Edges'):
            link(plane,name,sub,name)
        for a,b in ((sub,move),(move,rotate),(rotate,scale),(scale,normals)):
            link(a,'Vertices',b,'Vertices')
        link(sub,'Faces',normals,'Polygons')
        link(scale,'Vertices',area,'vertices')
        link(sub,'Faces',area,'polygons')
        link(scale,'Vertices',viewer,'vertices')
        link(sub,'Edges',viewer,'edges')
        link(sub,'Faces',viewer,'faces')
    for a,names in ((normals,('Face Normals','Vertex Normals')),
                    (area,('area','groups_id'))):
        for name in names:
            sink = tree.nodes.new('NodeReroute')
            link(a,name,sink,sink.inputs[0].name)
    return tree, (plane,sub,move,rotate,scale,normals,area,viewer)


def evaluate(nodes):
    times = {}
    start = perf_counter()
    for node in nodes:
        t = perf_counter()
        for socket in node.inputs:
            if socket.is_linked:
                prepare_input_data([socket.links[0].from_socket],[socket])
        node.process()
        times[node.bl_idname] = (perf_counter()-t)*1000
    times['total'] = (perf_counter()-start)*1000
    return times


def validate(nodes, n):
    _,_,move,_,scale,normals,area,viewer = nodes
    count = (2*n-1)**2
    faces = (2*(n-1))**2
    np.testing.assert_allclose(area.outputs['area'].sv_get(),[[225]],rtol=2e-5)
    fn = np.asarray(normals.outputs['Face Normals'].sv_get()[0])
    vn = np.asarray(normals.outputs['Vertex Normals'].sv_get()[0])
    assert fn.shape == (faces,3) and vn.shape == (count,3)
    np.testing.assert_allclose(np.abs(fn[:,2]),1,atol=1e-6)
    np.testing.assert_allclose(np.abs(vn[:,2]),1,atol=1e-6)
    obj, = viewer.outputs['Objects'].sv_get()
    assert len(obj.data.vertices) == count and len(obj.data.polygons) == faces
    coords = np.empty(count*3,dtype=np.float32)
    obj.data.vertices.foreach_get('co',coords)
    np.testing.assert_allclose(coords[2::3],move.movement_vectors[2],atol=1e-6)
    return count,faces


def main():
    mode, raw_n = sys.argv[sys.argv.index('--')+1:]
    assert mode in MODES
    n = int(raw_n)
    if mode == 'mesh':
        # Benchmark-only control: retain the original PYDATA adapter on the
        # same revision/runner. Never alter production node settings.
        from sverchok.nodes.analyzer.normals_mk2 import SvGetNormalsNodeMk2
        from sverchok.utils.nodes_mixins.recursive_nodes import SvRecursiveNode
        SvGetNormalsNodeMk2.recursive_mesh_components = SvRecursiveNode.recursive_mesh_components
    tree,nodes = build(mode,n)
    rows = []
    for phase in ('full','update_move'):
        trials = []
        active = nodes if phase == 'full' else nodes[2:]
        for i in range(5):
            if phase == 'update_move':
                nodes[2].movement_vectors = (0.25,0.5,1+0.125*i)
            gc.collect()
            times = evaluate(active)
            count,faces = validate(nodes,n)
            if i:
                trials.append(times)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for stage in trials[0]:
            row = dict(mode=mode,grid=n,vertices=count,faces=faces,phase=phase,
                       stage=stage,median_ms=round(median(t[stage] for t in trials),4),
                       process_peak_rss_kib=rss,
                       viewer_fast=nodes[-1].fast_mesh_update)
            rows.append(row)
            print('MESH_WORKFLOW',row,flush=True)
    file = Path('mesh_workflow_benchmark.csv')
    exists = file.exists()
    with file.open('a',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
