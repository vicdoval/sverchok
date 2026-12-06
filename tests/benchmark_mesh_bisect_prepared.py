# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired end-to-end multi-plane benchmark, including preparation and lists."""
import csv
import statistics
import sys
import time
import numpy as np
from test_mesh_bisect_batch_fastpath import cube_grid
from test_mesh_bisect_fill_fast import prisms
from benchmark_mesh_bisect_revision import equal
import importlib.util
from mesh_bisect_numpy import bisect_mesh, PreparedBisectMesh


def main():
    previous = None
    if len(sys.argv) > 2:
        spec = importlib.util.spec_from_file_location('prepared_baseline', sys.argv[2])
        previous = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = previous
        spec.loader.exec_module(previous)
    rows = []
    for shape, (v, f) in [('quads_small', cube_grid(2)), ('quads_large', cube_grid(40)),
                           ('mixed_ngons', prisms(256, (4, 8)))]:
        for count in (8, 32):
            for distribution in ('crossing', 'mixed', 'miss'):
                z = {'crossing': np.linspace(-.8,.8,count),
                     'mixed': np.linspace(-2.,2.,count),
                     'miss': np.linspace(2.,4.,count)}[distribution]
                planes = [((0,0,float(a)), (0,0,1)) for a in z]
                for mode, kw in [('both', {}), ('positive', {'clear_inner': True}),
                                 ('fill', {'clear_inner': True, 'fill': True})]:
                    def independent():
                        for p, n in planes:
                            yield bisect_mesh(v, f, p, n, **kw)
                    def reusable():
                        prepared = PreparedBisectMesh(v, f)
                        for p, n in planes:
                            yield prepared.bisect(p, n, **kw)
                    def previous_reusable():
                        prepared = previous.PreparedBisectMesh(v, f)
                        for p, n in planes:
                            yield prepared.bisect(p, n, **kw)
                    for a,b in zip(independent(), reusable()):
                        equal(a,b)
                    if previous is not None:
                        for a,b in zip(previous_reusable(), reusable()):
                            equal(a,b)
                    def timed(run):
                        start = time.perf_counter_ns()
                        for r in run():
                            r.vertices.tolist(), r.edges.tolist(), r.faces
                        return (time.perf_counter_ns()-start)/1e6
                    runners = {'independent': independent, 'prepared': reusable}
                    if previous is not None:
                        runners['previous'] = previous_reusable
                    times = {key: [] for key in runners}
                    names = list(runners)
                    for i in range(6):
                        order = names[i % len(names):] + names[:i % len(names)]
                        for name in order:
                            times[name].append(timed(runners[name]))
                    a = statistics.median(times['independent'])
                    b = statistics.median(times['prepared'])
                    p = statistics.median(times['previous']) if previous is not None else None
                    rows.append(dict(shape=shape, planes=count, distribution=distribution,
                                     mode=mode, independent_ms=a, prepared_ms=b, ratio=b/a,
                                     previous_ms=p, revision_ratio=b/p if p else None))
                    print(f'{shape:16s} {count:2d} {distribution:8s} {mode:8s} {a:9.3f} {b:9.3f} {b/a:.3f}' +
                          (f' revision={b/p:.3f}' if p else ''),flush=True)
    with open(sys.argv[1],'w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print(f'Prepared comparison groups: {len(rows)}; exact geometry checks passed')
    for group in ('crossing','mixed','miss'):
        ratios=[r['ratio'] for r in rows if r['distribution']==group]
        print(f'{group}: median prepared/independent {statistics.median(ratios):.3f}; faster {sum(x<1 for x in ratios)}/{len(ratios)}')
    if previous is not None:
        for shape in ('quads_small','quads_large','mixed_ngons'):
            ratios = [r['revision_ratio'] for r in rows if r['shape'] == shape]
            print(f'{shape}: median prepared/current previous {statistics.median(ratios):.3f}; faster {sum(x<1 for x in ratios)}/{len(ratios)}')
        ratios = [r['revision_ratio'] for r in rows]
        print(f'All: median prepared/previous prepared {statistics.median(ratios):.3f}')


if __name__ == '__main__':
    main()
