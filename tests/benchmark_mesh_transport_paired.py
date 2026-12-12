# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired, alternating-order benchmark of the reference transport pipeline."""
import csv
import gc
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import bpy
import numpy as np
from sverchok.tests.mesh_transport_tests import build_chain, run_node


def evaluate(nodes, native, phase, trial, n):
    if phase == 'update_move':
        nodes[1].movement_vectors = (0.25, 0.5, 1 + trial * 0.125)
    gc.collect()
    active = nodes if phase == 'full' else nodes[1:]
    start = perf_counter()
    for node in active:
        run_node(node)
    elapsed = (perf_counter() - start) * 1000
    obj = nodes[-1].outputs['Objects'].sv_get()[0]
    count, faces = (2*n-1)**2, (2*(n-1))**2
    assert len(obj.data.vertices) == count and len(obj.data.polygons) == faces
    coords = np.empty(count*3,dtype=np.float32)
    obj.data.vertices.foreach_get('co',coords)
    np.testing.assert_allclose(coords[2::3],nodes[1].movement_vectors[2],atol=1e-6)
    if native:
        original = nodes[0].outputs['Mesh'].sv_get()[0]
        moved = nodes[1].outputs['Mesh'].sv_get()[0]
        assert original.edges is moved.edges and original.faces is moved.faces
    return elapsed


def main():
    representation, raw_n = sys.argv[sys.argv.index('--')+1:]
    n = int(raw_n)
    use_numpy = representation == 'numpy'
    trees = {native: bpy.data.node_groups.new('Paired '+str(native),'SverchCustomTreeType')
             for native in (False,True)}
    try:
        chains = {native: build_chain(trees[native],native,use_numpy,n)
                  for native in (False,True)}
        rows = []
        for phase in ('full','update_move'):
            # Two warm-up pairs then eight measured pairs, balanced AB/BA.
            pairs = []
            for trial in range(10):
                order = (False,True) if trial % 2 == 0 else (True,False)
                times = {native: evaluate(chains[native],native,phase,trial,n)
                         for native in order}
                if trial < 2:
                    continue
                ratio = times[True]/times[False]
                pairs.append(ratio)
                rows.append(dict(format=representation,grid=n,vertices=(2*n-1)**2,
                                 phase=phase,trial=trial-2,
                                 first='mesh' if order[0] else 'components',
                                 components_ms=round(times[False],4),
                                 mesh_ms=round(times[True],4),
                                 ratio=round(ratio,6)))
            print('MESH_TRANSPORT_PAIRED',dict(format=representation,grid=n,phase=phase,
                  pairs=len(pairs),median_ratio=round(median(pairs),6)),flush=True)
        path = Path('mesh_transport_paired.csv')
        exists = path.exists()
        with path.open('a',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0].keys())
            if not exists:
                writer.writeheader()
            writer.writerows(rows)
    finally:
        for tree in trees.values():
            bpy.data.node_groups.remove(tree)


if __name__ == '__main__':
    main()
