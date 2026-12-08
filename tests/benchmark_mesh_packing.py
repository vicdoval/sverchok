# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare original per-face packing with dense packing on identical data."""
import csv
from statistics import median
from time import perf_counter
import numpy as np
from sverchok.utils.mesh.sv_mesh_core import mesh as core
from sverchok.utils.mesh.sv_mesh_core.buffers import RaggedArray


def original_faces(rows):
    if isinstance(rows, RaggedArray):
        ragged = RaggedArray(rows.indices, rows.offsets)
    else:
        if isinstance(rows, np.ndarray) and rows.ndim == 2:
            if rows.size and rows.dtype.kind not in 'iu':
                raise ValueError('Faces must contain integer index sequences')
        else:
            for row in rows:
                a = np.asarray(row)
                if a.ndim != 1 or a.dtype.kind not in 'iu':
                    raise ValueError('Faces must contain integer index sequences')
        ragged = RaggedArray.from_rows(rows)
    if np.any(np.diff(ragged.offsets) < 3):
        raise ValueError('Each face must contain at least three indices')
    return ragged


def main():
    new_faces = core._faces
    with open('mesh_packing_benchmark.csv','w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['faces','layout','original_ms','dense_ms','speedup'])
        for n in (1024,16384,65536):
            vertices = np.zeros((n*4,3))
            dense = np.arange(n*4,dtype=np.intp).reshape(-1,4)
            for layout,rows in (('quads',dense.tolist()),
                                ('mixed',[r[:3] if i%2 else r for i,r in enumerate(dense.tolist())])):
                results = [[],[]]
                reference = core.SvMesh(vertices,faces=rows).faces.to_list()
                try:
                    for trial in range(7):
                        for index in (range(2) if trial%2 else reversed(range(2))):
                            core._faces = (original_faces,new_faces)[index]
                            start = perf_counter()
                            mesh = core.SvMesh(vertices,faces=rows)
                            elapsed = (perf_counter()-start)*1000
                            assert mesh.faces.to_list() == reference
                            if trial:
                                results[index].append(elapsed)
                finally:
                    core._faces = new_faces
                old,new = map(median,results)
                row = [n,layout,round(old,4),round(new,4),round(old/new,3)]
                writer.writerow(row)
                print('MESH_PACKING',row,flush=True)


if __name__ == '__main__':
    main()
