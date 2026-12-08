# SPDX-License-Identifier: GPL-3.0-or-later
import os
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.tests.pulga_springs_core_tests import system


class DirectedAttractorTests(unittest.TestCase):
    def compare(self, cls, args, vertices):
        results = []
        for jit in (False, True):
            force = cls(*args, use_numba=jit)
            ps = system(vertices, [force])
            force.add(ps)
            if jit and os.environ.get('PULGA_REQUIRE_NUMBA') == '1':
                self.assertTrue(force._numba_ready)
            results.append(ps.force_resultant.copy())
            self.assertTrue(np.isfinite(results[-1]).all())
        np.testing.assert_allclose(*results, atol=2e-12, rtol=2e-12)

    def test_directed_parity(self):
        rng = np.random.default_rng(42)
        vertices = np.vstack((rng.normal(size=(500,3)), [[0.,0.,0.],[1.,0.,0.],[0.,0.,1.]]))
        points = [[0.,0.,0.],[.5,1.,2.]]
        directions = [[0.,0.,1.],[1.,2.,3.]]
        for decay in ([0.],[-1.,.5],[1.,2.]):
            for cls in (core.SvAttractorsLineForce, core.SvAttractorsPlaneForce):
                self.compare(cls,(points,directions,[1.,-.7],[1.,2.],decay),vertices)
            for rotation,inflow,forward in (([1.],[0.],[0.]),([0.],[1.],[0.]),
                    ([0.],[0.],[1.]),([1.,-.7],[.3],[.4])):
                self.compare(core.SvVortexForce,
                    (points,directions,rotation,inflow,forward,[1.,2.],decay),vertices)

    @unittest.skipUnless(core.HAS_NUMBA_DIRECTED_ATTRACTORS,'Numba unavailable')
    def test_benchmark(self):
        rng = np.random.default_rng(41)
        for count in (1000,10000):
            vertices = rng.normal(size=(count,3))
            points = rng.normal(size=(16,3))
            directions = rng.normal(size=(16,3))
            for cls,args in (
                (core.SvAttractorsLineForce,(points,directions,[1.],[2.],[1.])),
                (core.SvAttractorsPlaneForce,(points,directions,[1.],[2.],[1.])),
                (core.SvVortexForce,(points,directions,[1.],[.3],[.2],[2.],[1.]))):
                times=[]
                for jit in (False,True):
                    force=cls(*args,use_numba=jit)
                    ps=system(vertices,[force])
                    t=perf_counter()
                    force.add(ps)
                    cold=perf_counter()-t
                    if jit: self.assertTrue(force._numba_ready)
                    samples=[]
                    for _ in range(5):
                        ps.force_resultant.fill(0)
                        t=perf_counter()
                        force.add(ps)
                        samples.append(perf_counter()-t)
                    times.append(float(np.median(samples)))
                    print(f'PULGA {cls.__name__} n={count} jit={jit} first={cold:.6f}s median={times[-1]:.6f}s')
                print(f'PULGA {cls.__name__} n={count} speedup={times[0]/times[1]:.3f}x')


    @unittest.skipUnless(core.HAS_NUMBA_DIRECTED_ATTRACTORS,'Numba unavailable')
    def test_parallel_kernel_parity_and_benchmark(self):
        rng = np.random.default_rng(2026)
        numba = core.numba
        original_threads = numba.get_num_threads()
        try:
            numba.set_num_threads(min(4, original_threads))
            for n in (1000,10000,50000):
                verts = rng.normal(size=(n,3))
                points = rng.normal(size=(16,3))
                direction = rng.normal(size=(16,3))
                for mode in (0,1,2):
                    if mode == 2:
                        force = core.SvVortexForce(points,direction,[1.],[.3],[.2],[2.],[1.])
                    else:
                        cls = core.SvAttractorsLineForce if mode == 0 else core.SvAttractorsPlaneForce
                        force = cls(points,direction,[1.],[2.],[1.])
                    ps = system(verts,[force])
                    expected = np.zeros_like(verts)
                    args = (ps.verts,*force._numba_parameters,expected)
                    core._directed_attractors_numba(*args)
                    actual = np.zeros_like(verts)
                    args_parallel = (ps.verts,*force._numba_parameters,actual)
                    core._directed_attractors_parallel(*args_parallel)
                    np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-12)
                    self.assertTrue(core._directed_attractors_parallel.nopython_signatures)
                    times=[]
                    for kernel,args in ((core._directed_attractors_numba,args),
                                        (core._directed_attractors_parallel,args_parallel)):
                        samples=[]
                        for _ in range(7):
                            args[-1].fill(0)
                            t=perf_counter()
                            kernel(*args)
                            samples.append(perf_counter()-t)
                        times.append(float(np.median(samples)))
                    print(f'PULGA parallel mode={mode} n={n} threads={numba.get_num_threads()} serial={times[0]:.6f}s parallel={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
        finally:
            numba.set_num_threads(original_threads)
