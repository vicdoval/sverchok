# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_core as lite


def prepare(vertices, velocity, jit, limit=.1):
    return lite.PulgaSystem([vertices.copy(),np.linspace(.2,.8,len(vertices)),
        velocity.copy(),[limit],np.linspace(1.,2.,len(vertices))],use_numba=jit)


def spring_args(ps,edges,rest,stiffness):
    composite=[[],[]]
    lite.spring_setup(ps,(lite.spring_force,[True,True],
                            (edges,rest,stiffness)),composite)
    return composite[1][0]


class LiteLocalForcesTests(unittest.TestCase):
    def test_normal_springs_and_drag_and_integration(self):
        rng=np.random.default_rng(42)
        vertices=rng.normal(size=(2048,3))
        vertices[1]=vertices[0]
        velocity=rng.normal(size=vertices.shape)*.01
        velocity[1]=0.
        edges=np.vstack((rng.integers(0,len(vertices),size=(4096,2)),[[0,1],[0,2],[0,2]]))
        for limit in (0.,.02):
            for varying in (False,True):
                states=[prepare(vertices,velocity,jit,limit) for jit in (False,True)]
                spring_data=[spring_args(ps,edges,
                    np.linspace(.5,1.5,len(edges)) if varying else [1.],
                    np.linspace(.00001,.0001,len(edges)) if varying else [.0001])
                    for ps in states]
                drag=np.linspace(.001,.01,len(vertices))[:,None] if varying else np.array([[.01]])
                surfaces=[ps.rads**2 for ps in states]
                for step in range(25):
                    for i,ps in enumerate(states):
                        ps.r.fill(.00001)
                        lite.spring_force(spring_data[i])
                        lite.drag_force_apply([ps,step%2==0,drag,surfaces[i]])
                    np.testing.assert_allclose(states[0].r,states[1].r,rtol=2e-10,atol=2e-12)
                    for ps in states:
                        ps.apply_forces()
                        ps.rads*=1.001
                        ps.mass=ps.density*ps.rads**3
                    for attr in ('verts','vel','r'):
                        np.testing.assert_allclose(getattr(states[0],attr),getattr(states[1],attr),
                                                   rtol=2e-10,atol=2e-12)
                if lite.HAS_NUMBA_LITE:
                    self.assertFalse(states[1]._local_jit_failed)
                    for kernel in (lite._lite_springs_jit,lite._lite_drag_jit,lite._lite_integrate_jit):
                        self.assertTrue(kernel.nopython_signatures)

    def test_springs_remain_bilateral(self):
        vertices=np.array([[0.,0.,0.],[.5,0.,0.],[2.,0.,0.]])
        for jit in (False,True):
            ps=prepare(vertices,np.zeros_like(vertices),jit)
            lite.spring_force(spring_args(ps,[[0,1],[0,2]],[1.],[2.]))
            np.testing.assert_array_equal(ps.r,[[1.,0.,0.],[1.,0.,0.],[-2.,0.,0.]])

    def test_small_system_uses_numpy(self):
        from unittest.mock import patch
        ps=prepare(np.zeros((8,3)),np.zeros((8,3)),True)
        with patch.object(lite,'_lite_kernel_ready',side_effect=AssertionError('unexpected JIT dispatch')):
            lite.spring_force(spring_args(ps,[[0,1]],[1.],[2.]))
            lite.drag_force_apply([ps,True,np.array([[.01]]),ps.rads**2])
            ps.apply_forces()

    def test_float32_and_vector_limit_fallback(self):
        rng=np.random.default_rng(43)
        vertices=rng.normal(size=(32,3)).astype(np.float32)
        velocity=np.zeros_like(vertices)
        a,b=[prepare(vertices,velocity,jit) for jit in (False,True)]
        for ps in (a,b):
            ps.r.fill(.0001)
            lite.spring_force(spring_args(ps,[[0,1],[1,2]],[1.],[.001]))
            ps.apply_forces()
        np.testing.assert_array_equal(a.verts,b.verts)
        np.testing.assert_array_equal(a.vel,b.vel)
        # Preserve the legacy vector-limit path, including its broadcasting.
        for jit in (False,True):
            ps=prepare(np.zeros((3,3)),np.full((3,3),2.),jit)
            ps.params['max_vel']=np.array([.1,.2,.3])
            ps.apply_forces()
            np.testing.assert_allclose(ps.vel,np.tile(np.array([.1,.2,.3])/np.sqrt(3.),(3,1)))

    @unittest.skipUnless(lite.HAS_NUMBA_LITE,'Numba unavailable')
    def test_benchmark(self):
        rng=np.random.default_rng(44)
        for n in (1024,10000,50000):
            vertices=rng.uniform(-1,1,size=(n,3))
            velocity=rng.uniform(-.01,.01,size=(n,3))
            edges=rng.integers(0,n,size=(2*n,2))
            times={}
            for jit in (False,True):
                ps=prepare(vertices,velocity,jit)
                args=spring_args(ps,edges,[1.],[.001])
                drag=[ps,True,np.array([[.01]]),ps.rads**2]
                for name,run in (
                    ('springs',lambda:lite.spring_force(args)),
                    ('drag',lambda:lite.drag_force_apply(drag)),
                    ('integration',ps.apply_forces)):
                    run()
                    samples=[]
                    for _ in range(5):
                        ps.r.fill(.00001)
                        t=perf_counter();run();samples.append(perf_counter()-t)
                    times[name,jit]=float(np.median(samples))
            for name in ('springs','drag','integration'):
                a,b=times[name,False],times[name,True]
                print(f'PULGA Lite {name} n={n} numpy={a:.6f}s numba={b:.6f}s speedup={a/b:.3f}x')
