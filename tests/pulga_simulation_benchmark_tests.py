# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-force trajectory regression and warmed solver timings.

The reference is the current NumPy/exhaustive route, NOT a historical
checkout. These tests do not include node-tree overhead or output conversion.
"""
import unittest
import inspect
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_core as lite
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.tests.pulga_springs_core_tests import system


def net(side,jit):
    verts=np.array([(float(x),float(y),.03*np.sin(x+y))
                    for y in range(side) for x in range(side)])
    edges=[(y*side+x,y*side+x+1) for y in range(side) for x in range(side-1)]
    edges += [(y*side+x,(y+1)*side+x) for y in range(side-1) for x in range(side)]
    faces=[(y*side+x,y*side+x+1,(y+1)*side+x+1,(y+1)*side+x)
           for y in range(side-1) for x in range(side-1)]
    forces=[core.SvSpringsForce(edges,[.001],[0.],[0.],False,use_numba=jit),
            core.SvInflateForce(faces,[.001],**({'use_numba':jit}
                if 'use_numba' in inspect.signature(core.SvInflateForce).parameters else {})),
            core.SvWorldForceMk2([[0.,0.,-1.]],[.0001],False),
            core.SvPinForce([0,side-1,side*(side-1),side*side-1],['XYZ'],[],False)]
    ps=system(verts,forces,use_numba=jit,radii=np.full(len(verts),.5),limit=[.02])
    return ps.iterate,ps


def particles(n,spatial,backend=None,jit=None):
    rng=np.random.default_rng(42)
    verts=rng.uniform(0,n**(1/3),size=(n,3))
    vel=rng.normal(0,.001,size=(n,3))
    radii=rng.uniform(.15,.35,n)
    kw={'use_kdtree':backend=='KD'}
    if 'use_spatial' in inspect.signature(core.SvCollisionForce).parameters:
        kw['use_spatial']=spatial and backend!='KD'
    forces=[core.SvCollisionForce([.001,.002],**kw),
            core.SvFitForceMk2([.0001],[.05],[.6],'Absolute',**kw),
            core.SvAlignForce([.001,.002],[.5],[1.],**kw),
            core.SvAttractionForce([.0001,.0002],[1.],[1.],True,**kw)]
    ps=system(verts,forces,use_numba=spatial if jit is None else jit,
              velocity=vel,radii=radii,limit=[.005])
    return ps.iterate,ps


def lite_particles(n,jit):
    rng=np.random.default_rng(43)
    verts=rng.uniform(0,n**(1/3),size=(n,3))
    radii=rng.uniform(.15,.35,n)
    vel=rng.normal(0,.001,size=(n,3))
    kw={'use_numba':jit} if 'use_numba' in inspect.signature(lite.PulgaSystem).parameters else {}
    ps=lite.PulgaSystem([verts,radii,vel,[.005],[1.]],**kw)
    chain=[[],[]]
    lite.self_react_setup(ps,(lite.self_react,[True,False,True],
                          ([.001],[0.],[1.],[.0001],[.05],[.6])),chain)
    edges=[(i,i+1) for i in range(n-1)]
    lite.spring_setup(ps,(lite.spring_force,[True,False],
                          (edges,[0.],[.0001])),chain)
    lite.drag_setup(ps,(lite.drag_force_apply,[True,True],[.001]),chain)
    def step():
        for fn,args in zip(*chain):
            fn(args)
        ps.apply_forces()
    return step,ps


@unittest.skipUnless(getattr(lite,'HAS_NUMBA_LITE',False),'Numba unavailable')
class SimulationBenchmarkTests(unittest.TestCase):
    def compare(self,name,fixture,size,steps=40,warmup=4):
        times=[]
        states=[]
        for accelerated in (False,True):
            t=perf_counter()
            step,ps=fixture(size,accelerated)
            setup=perf_counter()-t
            t=perf_counter();step();first=perf_counter()-t
            for _ in range(warmup-1):
                step()
            # Three consecutive windows on the same trajectory, not separate
            # random runs. Both routes execute exactly the same number of steps.
            samples=[]
            for _ in range(3):
                t=perf_counter()
                for _ in range(steps):
                    step()
                samples.append((perf_counter()-t)/steps)
            times.append(float(np.median(samples)))
            state=tuple(np.array(getattr(ps,k),copy=True) for k in ('verts','vel','rads','mass'))
            self.assertTrue(all(np.isfinite(a).all() for a in state))
            states.append(state)
            print(f'PULGA simulation {name} size={size} accelerated={accelerated} setup={setup:.6f}s first={first:.6f}s median_step={times[-1]:.6f}s')
        for field,old,new in zip(('verts','vel','rads','mass'),*states):
            np.testing.assert_allclose(new,old,rtol=2e-6,atol=2e-8,err_msg=field)
        print(f'PULGA simulation {name} size={size} speedup={times[0]/times[1]:.3f}x parity=OK')

    def test_net(self):
        for side in (32,64):
            self.compare('net',net,side)

    def test_particles(self):
        for n in (256,1024):
            self.compare('particles',particles,n,steps=8)

    def test_lite(self):
        for n in (1024,4096):
            self.compare('lite',lite_particles,n,steps=4,warmup=3)
