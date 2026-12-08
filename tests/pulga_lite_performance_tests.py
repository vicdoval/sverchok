# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_core as lite


def prepare(verts, gates, varying, blocked=True):
    n=len(verts)
    ps=lite.PulgaSystem([verts.copy(),np.linspace(.1,.4,n),
                        [[0.,0.,0.]],[.01],[1.]])
    collision=np.linspace(.01,.02,n) if varying else np.array([.01])
    attract=np.linspace(.001,.002,n) if varying else np.array([.001])
    grow=np.linspace(.001,.002,n) if varying else np.array([.001])
    values=(collision,attract,[.7],grow,[.05],[.6])
    if blocked:
        composite=[[],[]]
        lite.self_react_setup(ps,(lite.self_react,gates,values),composite)
        assert composite[0][0] is lite.self_react_blocked
        return ps,composite[0][0],composite[1][0]
    ps.params['indexes']=lite.cross_indices3(n)
    a,b=ps.params['indexes'].T
    sums=ps.rads[a]+ps.rads[b]
    att=lite.att_setup(gates[1],ps,attract[:,None],[.7])
    fit=lite.fit_setup(gates[2],grow,[.05],[.6])
    return ps,lite.self_react,[ps,collision,sums,gates,att,fit]


class LitePerformanceTests(unittest.TestCase):
    def test_blocked_parity(self):
        rng=np.random.default_rng(42)
        for dtype in (np.float32,np.float64):
            verts=rng.normal(size=(137,3)).astype(dtype)
            verts[1]=verts[0]
            for gates in ((True,False,False),(False,True,False),
                          (False,False,True),(True,True,True)):
                for varying in (False,True):
                    ref,old,old_args=prepare(verts,gates,varying,False)
                    ps,new,new_args=prepare(verts,gates,varying)
                    self.assertNotIn('indexes',ps.params)
                    for step in range(3):
                        ref.r.fill(.03);ps.r.fill(.03)
                        old(old_args);new(new_args)
                        np.testing.assert_allclose(ps.r,ref.r,rtol=2e-6,atol=2e-9)
                        np.testing.assert_allclose(ps.rads,ref.rads,atol=1e-14)
                        np.testing.assert_allclose(ps.mass,ref.mass,atol=1e-14)
                        delta=(rng.normal(size=verts.shape)*.01).astype(dtype)
                        ref.verts+=delta;ps.verts+=delta

    def test_snapshot_radii_without_fit(self):
        verts=np.array([[0.,0.,0.],[.2,0.,0.],[1.,0.,0.]])
        ref,old,old_args=prepare(verts,(True,True,False),False,False)
        ps,new,new_args=prepare(verts,(True,True,False),False)
        ref.rads=np.ones(3);ps.rads=np.ones(3)
        old(old_args);new(new_args)
        np.testing.assert_allclose(ps.r,ref.r,atol=1e-14)

    def test_benchmark(self):
        rng=np.random.default_rng(83)
        for n in (256,1024):
            verts=rng.uniform(0,n**(1/3),size=(n,3))
            times=[]
            for blocked in (False,True):
                ps,run,args=prepare(verts,(True,True,True),False,blocked)
                run(args)
                samples=[]
                for _ in range(3):
                    ps.r.fill(0.)
                    t=perf_counter();run(args);samples.append(perf_counter()-t)
                times.append(float(np.median(samples)))
            print(f'PULGA lite n={n} dense={times[0]:.6f}s blocked={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
        n=4096
        ps,run,args=prepare(rng.uniform(0,20,size=(n,3)),(True,False,True),False)
        t=perf_counter();run(args)
        self.assertTrue(np.isfinite(ps.r).all())
        self.assertNotIn('indexes',ps.params)
        print(f'PULGA lite bounded n={n} seconds={perf_counter()-t:.6f} avoided_result_bytes={24*n*n}')
