# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end Adaptive Polygons Mk3 benchmark (not a CI timing assertion).

Run from the target Sverchok checkout with the addon available to Blender:
    blender -b --factory-startup --python-exit-code 1 \
        --python tests/benchmark_adaptive_polygons.py -- \
        --backend NumPy --grid 100 --donor-grid 5 --join --output-numpy

Use one fresh Blender process per case/backend to compare first evaluation and
process peak RSS. First evaluation may use an existing Numba disk cache.
"""
import argparse
import gc
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def grid_mesh(n, topology='QUAD', donor=False):
    """n by n cells with shared vertices and deterministic winding."""
    v = []
    for y in range(n + 1):
        for x in range(n + 1):
            u, w = x / n, y / n
            if donor:
                z = .15 * math.sin(math.pi * u) * math.sin(math.pi * w)
                v.append((u - .5, w - .5, z))
            else:
                z = .15 * math.sin(2 * math.pi * u) * math.cos(2 * math.pi * w)
                v.append((float(x), float(y), z))
    faces = []
    for y in range(n):
        for x in range(n):
            a = y * (n + 1) + x
            b, d = a + 1, a + n + 1
            c = d + 1
            if topology == 'TRI' or (topology == 'MIXED' and (x + y) % 2):
                faces.extend(((a, b, c), (a, c, d)))
            else:
                faces.append((a, b, c, d))
    edges = list(dict.fromkeys(tuple(sorted((f[i], f[(i + 1) % len(f)])))
                               for f in faces for i in range(len(f)))) if donor else []
    return v, edges, faces


def peak_rss_bytes():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == 'darwin' else value * 1024)
    except (ImportError, AttributeError):
        return None


def summarize_geometry(blocks):
    count = 0
    finite = True
    sums = np.zeros(3, dtype=np.float64)
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    # Audit outside timed calls. Limit temporary allocation for joined meshes.
    for block in blocks:
        for start in range(0, len(block), 65536):
            a = np.asarray(block[start:start + 65536], dtype=np.float64).reshape(-1, 3)
            count += len(a)
            if not np.isfinite(a).all():
                finite = False
            if len(a):
                sums += a.sum(axis=0)
                lower = np.minimum(lower, a.min(axis=0))
                upper = np.maximum(upper, a.max(axis=0))
    return {'vertex_count': count, 'finite': finite,
            'coordinate_sum': sums.tolist() if finite else None,
            'bounds': [lower.tolist(), upper.tolist()] if count and finite else None,
            'vertex_blocks': len(blocks),
            'numpy_blocks': sum(isinstance(b, np.ndarray) for b in blocks)}


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['Auto', 'Mathutils', 'NumPy', 'Numba', 'NumbaParallel'], default='NumPy')
    p.add_argument('--grid', type=int, default=100, help='recipient cells per axis')
    p.add_argument('--donor-grid', type=int, default=5, help='donor cells per axis')
    p.add_argument('--topology', choices=['QUAD', 'TRI', 'MIXED'], default='QUAD')
    p.add_argument('--transform', choices=['DIRECT','FAN','FRAME','SUB_QUADS','FRAME_FAN','FRAME_QUADS','FAN_QUAD','FRAME_TRI','SUB_QUADS_TRI'], default='DIRECT')
    p.add_argument('--frame-width', type=float, default=.3)
    p.add_argument('--dense-recipient', action='store_true')
    p.add_argument('--z-scale', choices=['PROP','CONST','AUTO'], default='PROP')
    p.add_argument('--normal-mode', choices=['FACE', 'MAP'], default='MAP')
    p.add_argument('--normal-interp', choices=['LINEAR', 'SMOOTH'], default='LINEAR')
    p.add_argument('--join', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--weld', action='store_true')
    p.add_argument('--weld-backend', choices=['BMESH', 'GRID'], default='BMESH')
    p.add_argument('--output-numpy', action='store_true')
    p.add_argument('--output-numpy-topology', action='store_true')
    p.add_argument('--profile', action='store_true', help='record a separate cProfile evaluation after timings')
    p.add_argument('--outputs', choices=['vertices', 'mesh', 'all'], default='mesh')
    p.add_argument('--vary-width', action='store_true', help='cycle eight width coefficients')
    p.add_argument('--vary-rotation', action='store_true', help='cycle four donor rotations')
    p.add_argument('--shell-factor', action='store_true')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--json', type=Path, help='write one JSON record to this path')
    p.add_argument('--label', default='', help='checkout or revision label')
    p.add_argument('--max-vertices', type=int, default=5_000_000, help='guard against accidental huge allocations')
    args = p.parse_args(argv)
    if min(args.grid, args.donor_grid, args.repeats, args.max_vertices) < 1 or args.warmups < 0:
        p.error('grid sizes, repeats and max-vertices must be positive; warmups non-negative')
    if args.weld and not args.join:
        p.error('--weld requires --join')
    return args


def run(args):
    import bpy
    if not bpy.context.preferences.addons.get('sverchok'):
        bpy.ops.preferences.addon_enable(module='sverchok')
    from sverchok.core.socket_data import sv_set_socket
    from sverchok.dependencies import numba

    recipient, _, faces = grid_mesh(args.grid, args.topology)
    donor, edges, polygons = grid_mesh(args.donor_grid, donor=True)
    patch_count = len(faces) if args.transform == 'DIRECT' else sum(map(len, faces))
    generated = patch_count * len(donor)
    if generated > args.max_vertices:
        raise ValueError(f'Case generates {generated:,} vertices before weld; increase --max-vertices explicitly')
    if args.backend.startswith('Numba') and numba is None:
        raise RuntimeError('Numba not available; refusing to time NumPy fallback as Numba')
    tree = bpy.data.node_groups.new('AdaptivePolygonsBenchmark', 'SverchCustomTreeType')
    tree.sv_process = False
    try:
        node = tree.nodes.new('SvAdaptivePolygonsNodeMk3')
        node.implementation = args.backend
        node.join = args.join
        node.remove_doubles = args.weld
        if hasattr(node, 'weld_backend'):
            node.weld_backend = args.weld_backend
        elif args.weld_backend != 'BMESH':
            raise RuntimeError('This revision does not support GRID welding')
        node.output_numpy = args.output_numpy
        if hasattr(node, 'output_numpy_topology'):
            node.output_numpy_topology = args.output_numpy_topology
        elif args.output_numpy_topology:
            raise RuntimeError('This revision does not support NumPy topology')
        node.normal_mode = args.normal_mode
        node.normal_interp_mode = args.normal_interp
        node.use_shell_factor = args.shell_factor
        if hasattr(node, 'experimental_dense_recipient'):
            node.experimental_dense_recipient = args.dense_recipient
        elif args.dense_recipient:
            raise RuntimeError('This revision does not support independent recipient preparation')
        node.z_scale = args.z_scale
        node.tris_as = 'TRI'
        node.quads_as = 'QUAD'
        values = {'Vertices Recipient': [recipient], 'Polygons Recipient': [faces],
                  'Vertices Donor': [donor], 'Edges Donor': [edges],
                  'Polygons Donor': [polygons], 'FaceData Donor': [[0]*len(polygons)]}
        if args.transform != 'DIRECT':
            node.mask_mode = 'TRANSFORM'
            values['PolyMask'] = [[node.transform_dict[args.transform]]]
            values['FrameWidth'] = [[args.frame_width]]
        if args.vary_width:
            values['W_Coef'] = [[.8 + .05*(i % 8) for i in range(len(faces))]]
        if args.vary_rotation:
            values['Z_Rotation'] = [[.1*(i % 4) for i in range(len(faces))]]
        for name, value in values.items():
            reroute = tree.nodes.new('NodeReroute')
            tree.links.new(reroute.outputs[0], node.inputs[name])
            sv_set_socket(node.inputs[name], value)
        output_names = ['Vertices']
        if args.outputs != 'vertices':
            output_names += ['Edges', 'Polygons']
        if args.outputs == 'all':
            output_names += ['FaceData', 'VertRecptIdx', 'EdgeRecptIdx', 'FaceRecptIdx']
        for name in output_names:
            reroute = tree.nodes.new('NodeReroute')
            tree.links.new(node.outputs[name], reroute.inputs[0])

        def timed():
            gc.collect()
            start = time.perf_counter()
            node.process()
            return time.perf_counter() - start

        rss_before = peak_rss_bytes()
        first = timed()
        for _ in range(args.warmups):
            timed()
        timings = [timed() for _ in range(args.repeats)]
        rss_after = peak_rss_bytes()
        geometry = summarize_geometry(node.outputs['Vertices'].sv_get(deepcopy=False))
        for name in output_names[1:]:
            geometry[name + '_count'] = sum(len(b) for b in node.outputs[name].sv_get(deepcopy=False) if b is not None)
        config = {k: v for k,v in vars(args).items() if k != 'json'}
        result = {'config': config, 'blender': bpy.app.version_string,
                  'python': platform.python_version(), 'numpy': np.__version__,
                  'numba': getattr(numba, '__version__', None),
                  'numba_threads': numba.get_num_threads() if numba is not None else None,
                  'cpu_count': os.cpu_count(), 'platform': platform.platform(),
                  'recipient_faces': len(faces), 'patch_count': patch_count, 'donor_vertices': len(donor),
                  'generated_vertices_before_weld': generated,
                  'first_seconds': first, 'warm_seconds': timings,
                  'median_seconds': statistics.median(timings), 'min_seconds': min(timings),
                  'max_seconds': max(timings), 'peak_rss_before_bytes': rss_before,
                  'peak_rss_after_bytes': rss_after, 'geometry': geometry}
        if args.profile:
            import cProfile
            import pstats
            profiler = cProfile.Profile()
            profiler.runcall(node.process)
            stats = pstats.Stats(profiler)
            functions = []
            for (file, line, name), (primitive, calls, own, cumulative, _) in stats.stats.items():
                functions.append({'file': file, 'line': line, 'name': name,
                                  'calls': calls, 'primitive_calls': primitive,
                                  'own_seconds': own, 'cumulative_seconds': cumulative})
            result['profile'] = {'total_seconds': stats.total_tt,
                                 'top_own': sorted(functions, key=lambda x: -x['own_seconds'])[:40],
                                 'top_cumulative': sorted(functions, key=lambda x: -x['cumulative_seconds'])[:40]}
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print('ADAPTIVE_BENCHMARK ' + json.dumps(result, allow_nan=False), flush=True)
        if not geometry['finite']:
            raise AssertionError('Non-finite geometry; timings are not valid for performance comparison')
        if not args.weld and geometry['vertex_count'] != generated:
            raise AssertionError('Unexpected generated vertex count')
        return result
    finally:
        bpy.data.node_groups.remove(tree)


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    run(parse_args(argv))
