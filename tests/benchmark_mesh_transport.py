# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare equal kernels and layouts on a real node chain; no Area."""
import csv
import gc
import resource
import sys
from statistics import median
from time import perf_counter
import bpy
import numpy as np
from sverchok.tests.mesh_transport_tests import build_chain, run_node


def main():
    mode, raw_n = sys.argv[sys.argv.index('--')+1:]
    native = mode.startswith('mesh')
    numpy = mode.endswith('numpy')
    n = int(raw_n)
    tree = bpy.data.node_groups.new('Transport benchmark','SverchCustomTreeType')
    nodes = build_chain(tree,native,numpy,n)
    rows = []
    for phase in ('full','update_move'):
        trials = []
        active = nodes if phase == 'full' else nodes[1:]
        for i in range(5):
            if phase == 'update_move':
                nodes[1].movement_vectors = (0.25,0.5,1+i*0.125)
            gc.collect()
            start = perf_counter()
            timings = {}
            for node in active:
                t = perf_counter()
                run_node(node)
                timings[node.bl_idname] = (perf_counter()-t)*1000
            timings['total'] = (perf_counter()-start)*1000
            obj = nodes[-1].outputs['Objects'].sv_get()[0]
            count,faces = (2*n-1)**2,(2*(n-1))**2
            assert len(obj.data.vertices) == count and len(obj.data.polygons) == faces
            coords = np.empty(count*3,dtype=np.float32)
            obj.data.vertices.foreach_get('co',coords)
            np.testing.assert_allclose(coords[2::3],nodes[1].movement_vectors[2],atol=1e-6)
            if native:
                before = nodes[0].outputs['Mesh'].sv_get()[0]
                after = nodes[1].outputs['Mesh'].sv_get()[0]
                assert before.edges is after.edges and before.faces is after.faces
            if i:
                trials.append(timings)
        for stage in trials[0]:
            row = dict(mode=mode,grid=n,vertices=count,faces=faces,phase=phase,stage=stage,
                       median_ms=round(median(t[stage] for t in trials),4),
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rows.append(row)
            print('MESH_TRANSPORT',row,flush=True)
    from pathlib import Path
    file = Path('mesh_transport_benchmark.csv')
    exists = file.exists()
    with file.open('a',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
