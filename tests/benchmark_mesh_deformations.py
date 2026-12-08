# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare retained geometry buffers and deformation time in Blender.
Run with blender -b --addons sverchok --python-exit-code 1 --python this_file.
No timing thresholds: CI hardware is variable.
"""
import csv
import gc
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh
from sverchok.nodes.transforms.move_mk3 import move_meshes
from sverchok.data_structure import list_match_func
from sverchok.utils.nodes_mixins.mesh_deformer import deform_mesh_tree

MATCH = list_match_func['REPEAT']
PARAMS = [[[(0.25, 0.5, 1.0)]], [[1.0]]]
OPS = ['REPEAT', True]
LEVELS = [3, 3, 2]


def grid(n):
    ids = np.arange(n*n).reshape(n,n)
    x,y = np.meshgrid(np.arange(n), np.arange(n))
    v = np.column_stack((x.ravel(),y.ravel(),np.zeros(n*n)))
    e = np.concatenate((np.stack((ids[:,:-1],ids[:,1:]),axis=-1).reshape(-1,2),
                        np.stack((ids[:-1,:],ids[1:,:]),axis=-1).reshape(-1,2)))
    f = np.stack((ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]),axis=-1).reshape(-1,4)
    return SvMesh(v,e,f)


def run(mesh, mode, stages):
    if mode == 'components_numpy':
        states = [mesh.vertices]
        for _ in range(stages):
            states.append(move_meshes([[states[-1]], *PARAMS],OPS,MATCH)[0])
        return states, states[-1]
    states = [mesh]
    for _ in range(stages):
        if mode == 'shared_mesh':
            next_mesh = deform_mesh_tree([states[-1]],PARAMS,OPS,move_meshes,MATCH,LEVELS)[0]
            assert next_mesh.shares_topology(mesh)
        else:
            prev = states[-1]
            v = move_meshes([[prev.vertices], *PARAMS],OPS,MATCH)[0]
            next_mesh = SvMesh(v,prev.edges,prev.faces)
            assert not next_mesh.shares_topology(mesh)
        states.append(next_mesh)
    return states, states[-1].vertices


def main():
    rows = []
    for n in (32,128,512):
        mesh = grid(n)
        stages = 5
        vbytes = mesh.vertices.nbytes
        tbytes = mesh.edges.nbytes + mesh.faces.indices.nbytes + mesh.faces.offsets.nbytes
        expected = mesh.vertices + stages*np.array(PARAMS[0][0][0])
        for mode in ('components_numpy','shared_mesh','repacked_mesh'):
            times = []
            for trial in range(6):
                gc.collect()
                start = perf_counter()
                states, result = run(mesh,mode,stages)
                elapsed = perf_counter()-start
                np.testing.assert_allclose(result,expected)
                if trial:
                    times.append(elapsed*1000)
                del states,result
            # Retained buffers, not RSS/peak memory or Python object overhead.
            retained = (stages+1)*vbytes + (stages+1 if mode == 'repacked_mesh' else 1)*tbytes
            row = dict(vertices=n*n,stages=stages,mode=mode,median_ms=round(median(times),4),
                       retained_buffer_bytes=retained)
            print(row,flush=True)
            rows.append(row)
    path = Path('mesh_deformation_benchmark.csv')
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
