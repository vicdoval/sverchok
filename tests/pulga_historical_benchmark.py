# SPDX-License-Identifier: GPL-3.0-or-later
"""Run identical fixtures on separate Sverchok checkouts in Blender.

Usage: PULGA_CHECKOUT=/path/to/sverchok PULGA_BENCH_OUT=/tmp/result.json
       blender -b --factory-startup --python-exit-code 1 --python this_file
Comparison: python this_file baseline.json candidate.json
"""
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter


def measure():
    checkout=Path(os.environ['PULGA_CHECKOUT']).resolve()
    sys.path.insert(0,str(checkout.parent))
    import sverchok
    if Path(sverchok.__file__).resolve().parent != checkout:
        raise RuntimeError(f'Wrong Sverchok checkout: {sverchok.__file__}')
    # The numerical fixtures do not use registered Blender nodes. Importing
    # and subsequently enabling Sverchok triggers a second module reload,
    # producing unrelated RNA registration warnings. Import the cores only.
    import numpy as np
    from sverchok import dependencies
    if dependencies.numba is None or dependencies.scipy is None:
        raise RuntimeError('Historical comparison requires SciPy and Numba')
    dependencies.numba.set_num_threads(min(4,dependencies.numba.get_num_threads()))
    from sverchok.utils import pulga_physics_core as lite, pulga_physics_modular_core as core
    for module in (lite,core):
        if not Path(module.__file__).resolve().is_relative_to(checkout):
            raise RuntimeError(f'Mixed checkout: {module.__file__}')
    print(f'PULGA benchmark checkout={checkout} numpy={np.__version__} scipy={dependencies.scipy.__version__} numba={dependencies.numba.__version__}',flush=True)
    fixtures=runpy.run_path(str(Path(__file__).with_name('pulga_simulation_benchmark_tests.py')))
    cases=[
        ('net-1024',lambda:fixtures['net'](32,True),120),
        ('net-4096',lambda:fixtures['net'](64,True),120),
        ('particles-exhaustive-1024',lambda:fixtures['particles'](1024,False,jit=True),24),
        ('particles-exhaustive-2048',lambda:fixtures['particles'](2048,False,jit=True),24),
        ('particles-KD-1024',lambda:fixtures['particles'](1024,True,'KD'),120),
        ('particles-auto-1024',lambda:fixtures['particles'](1024,True,
            'KD' if os.environ.get('PULGA_BASELINE')=='1' else None),120),
        ('lite-1024',lambda:fixtures['lite_particles'](1024,True),24),
        ('lite-4096',lambda:fixtures['lite_particles'](4096,True),12),
    ]
    output={}
    for name,fixture,count in cases:
        t=perf_counter();step,ps=fixture();setup=perf_counter()-t
        t=perf_counter();step();first=perf_counter()-t
        # Same trajectory length on both checkouts. Separate first invocation
        # from steady state and include adjacency construction in step timing.
        samples=[]
        for _ in range(count):
            t=perf_counter();step();samples.append(perf_counter()-t)
        state={k:np.asarray(getattr(ps,k)) for k in ('verts','vel','rads','mass')}
        if not all(np.isfinite(a).all() for a in state.values()):
            raise RuntimeError(f'Nonfinite state: {name}')
        record=dict(setup=setup,first=first,median=float(np.median(samples)),
                    total=setup+first+sum(samples),steps=count+1)
        if name=='particles-exhaustive-2048' and os.environ.get('PULGA_BASELINE')!='1':
            if getattr(ps,'_bounded_relations',None) is None:
                raise RuntimeError('Expected bounded exhaustive production route')
            if ps._bounded_relations._jit_failed:
                raise RuntimeError('Bounded exhaustive JIT failed')
        output[name]=dict(**record,state={k:a.tolist() for k,a in state.items()})
        print('PULGA historical',name,record,flush=True)
    Path(os.environ['PULGA_BENCH_OUT']).write_text(json.dumps(output))


def compare(old,new):
    import numpy as np
    old=json.loads(Path(old).read_text());new=json.loads(Path(new).read_text())
    if old.keys()!=new.keys():
        raise RuntimeError('Benchmark case mismatch')
    for name,a in old.items():
        b=new[name]
        if a['steps']!=b['steps']:
            raise RuntimeError('Iteration count mismatch')
        errors={}
        for field in a['state']:
            x=np.asarray(a['state'][field]);y=np.asarray(b['state'][field])
            np.testing.assert_allclose(x,y,rtol=2e-6,atol=2e-8,err_msg=f'{name}: {field}')
            errors[field]=float(np.max(np.abs(x-y),initial=0.))
        print(f"PULGA historical comparison {name} old={a['median']:.6f}s "
              f"new={b['median']:.6f}s speedup={a['median']/b['median']:.3f}x "
              f"total_speedup={a['total']/b['total']:.3f}x max_errors={errors}")


if __name__=='__main__':
    if 'PULGA_CHECKOUT' in os.environ:
        measure()
    else:
        compare(*sys.argv[1:])
