# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_core as lite


def prepare(verts, gates, varying, blocked=True, jit=False):
    n=len(verts)
    ps=lite.PulgaSystem([verts.copy(),np.linspace(.1,.4,n),
                        [[0.,0.,0.]],[.01],[1.]], use_numba=jit)
    collision=np.linspace(.01,.02,n) if varying else np.array([.01])
    attract=np.linspace(.001,.002,n) if varying else np.array([.001])
    grow=np.linspace(.001,.002,n) if varying else np.array([.001])
    values=(collision,attract,[.7],grow,[.05],[.6])
    if blocked:
        composite=[[],[]]
        lite.self_react_setup(ps,(lite.self_react,gates,values),composite)
        expected = lite.self_react_accelerated if jit and lite.HAS_NUMBA_LITE else lite.self_react_blocked
        assert composite[0][0] is expected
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


    @unittest.skipUnless(lite.HAS_NUMBA_LITE,'Numba unavailable')
    def test_numba_self_reaction_parity(self):
        rng=np.random.default_rng(2026)
        verts=rng.normal(size=(137,3))
        verts[1]=verts[0]
        for gates in ((True,False,False),(False,True,False),
                      (False,False,True),(True,True,True)):
            for varying in (False,True):
                ref,old,old_args=prepare(verts,gates,varying,False)
                ps,new,new_args=prepare(verts,gates,varying,jit=True)
                for _ in range(4):
                    ref.r.fill(.03);ps.r.fill(.03)
                    old(old_args);new(new_args)
                    self.assertFalse(ps._lite_jit_failed)
                    np.testing.assert_allclose(ps.r,ref.r,rtol=2e-10,atol=2e-12)
                    np.testing.assert_allclose(ps.rads,ref.rads,atol=1e-14)
                    np.testing.assert_allclose(ps.mass,ref.mass,atol=1e-14)
                    delta=rng.normal(size=verts.shape)*.01
                    ref.verts+=delta;ps.verts+=delta
        self.assertTrue(lite._lite_pair_rows_jit.nopython_signatures)

    @unittest.skipUnless(lite.HAS_NUMBA_LITE,'Numba unavailable')
    def test_parallel_pair_rows(self):
        rng=np.random.default_rng(84)
        numba=lite.numba
        original_threads=numba.get_num_threads()
        try:
            numba.set_num_threads(min(4,original_threads))
            for n in (256,1024,4096):
                verts=rng.uniform(0,n**(1/3),size=(n,3))
                for gates in ((True,False,True),(True,True,True)):
                    ps,run,params=prepare(verts,gates,True)
                    _,collision,radii,_,att,_=params
                    attraction,decay,mass=(att[0].reshape(-1),att[1],att[2]) if gates[1] else (np.zeros(1),0.,ps.mass)
                    args=(verts,radii,mass,collision,attraction,decay,*gates)
                    result=np.empty_like(verts);touch=np.empty(n,dtype=bool)
                    expected=np.empty_like(verts);expected_touch=np.empty(n,dtype=bool)
                    serial=lambda:lite._lite_pair_rows_jit(*args,0,n,expected,expected_touch)
                    parallel=lambda:lite._lite_pair_parallel(*args,result,touch)
                    serial();parallel()
                    np.testing.assert_array_equal(result,expected)
                    np.testing.assert_array_equal(touch,expected_touch)
                    times=[]
                    for kernel in (serial,parallel):
                        samples=[]
                        for _ in range(3):
                            t=perf_counter();kernel();samples.append(perf_counter()-t)
                        times.append(float(np.median(samples)))
                    print(f'PULGA lite jit n={n} attraction={gates[1]} threads={numba.get_num_threads()} serial={times[0]:.6f}s parallel={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
            self.assertTrue(lite._lite_pair_parallel.nopython_signatures)
        finally:
            numba.set_num_threads(original_threads)


    @unittest.skipUnless(lite.HAS_NUMBA_LITE,'Numba unavailable')
    def test_spatial_lite_solver_parity_and_refit(self):
        rng=np.random.default_rng(42)
        n=650
        verts=rng.uniform(0,8,size=(n,3))
        verts[1]=verts[0]
        for gates in ((True,False,False),(False,False,True),(True,False,True)):
            ref,old,old_args=prepare(verts,gates,True,False)
            ps,new,new_args=prepare(verts,gates,True,jit=True)
            for step in range(5):
                ref.r.fill(.03);ps.r.fill(.03)
                old(old_args);new(new_args)
                self.assertFalse(getattr(ps,'_lite_spatial_failed',False))
                self.assertGreater(ps._lite_contact_bvh.base,0)
                np.testing.assert_allclose(ps.r,ref.r,atol=2e-12,rtol=2e-10)
                np.testing.assert_allclose(ps.rads,ref.rads,atol=1e-14)
                np.testing.assert_allclose(ps.mass,ref.mass,atol=1e-14)
                delta=rng.normal(size=verts.shape)*.02
                ref.verts+=delta;ps.verts+=delta
        self.assertTrue(lite._lite_spatial_contacts_jit.nopython_signatures)

    @unittest.skipUnless(lite.HAS_NUMBA_LITE,'Numba unavailable')
    def test_spatial_selector_dense_and_global_attraction(self):
        rng=np.random.default_rng(43)
        verts=rng.uniform(0,.01,size=(512,3))
        for gates,points in (((True,False,True),verts),((True,True,True),verts*1000)):
            ps,run,args=prepare(points,gates,False,jit=True)
            run(args)
            self.assertFalse(hasattr(ps,'_lite_contact_bvh'))

    @unittest.skipUnless(lite.HAS_NUMBA_LITE,'Numba unavailable')
    def test_spatial_lite_benchmark(self):
        rng=np.random.default_rng(84)
        from sverchok.utils.pulga_contact_bvh import ContactBVHCache
        for n in (1024,4096,16384):
            verts=rng.uniform(0,n**(1/3),size=(n,3))
            radii=rng.uniform(.1,.4,n)
            mass=np.ones(n)
            collision=np.array([.01])
            attraction=np.zeros(1)
            result=np.empty_like(verts);touch=np.empty(n,dtype=bool)
            cache=ContactBVHCache()
            def direct():
                lite._lite_pair_rows_jit(verts,radii,mass,collision,attraction,0.,
                                         True,False,True,0,n,result,touch)
            def spatial():
                r,t,tree,order,base=lite._lite_spatial_contacts_jit(
                    verts,radii,collision,True,True,*cache.arguments())
                cache.update(tree,order,base)
                return r,t
            direct()
            r,t=spatial()
            np.testing.assert_allclose(r,result,atol=1e-14)
            np.testing.assert_array_equal(t,touch)
            times=[]
            for run in (direct,spatial):
                samples=[]
                for _ in range(5):
                    start=perf_counter();run();samples.append(perf_counter()-start)
                times.append(float(np.median(samples)))
            print(f'PULGA lite spatial n={n} direct={times[0]:.6f}s bvh={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
