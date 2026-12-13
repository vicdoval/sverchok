# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from unittest.mock import patch
from time import perf_counter
import tracemalloc
import numpy as np
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.utils.pulga_bounded_relations import BoundedRelations
from sverchok.tests.pulga_springs_core_tests import system


class BoundedRelationsTests(unittest.TestCase):
    def test_pair_blocks_order(self):
        for n in (1,2,17,100):
            ps=system(np.zeros((n,3)),[])
            expected=core.cross_indices3(n)
            for block_size in (1,7,128):
                bounded=BoundedRelations(ps,block_size)
                bounded.snapshot(ps)
                blocks=[]
                for a,b,_,_ in bounded.blocks():
                    self.assertLessEqual(len(a),block_size)
                    blocks.append(np.column_stack((a,b)))
                actual=np.concatenate(blocks) if blocks else np.empty((0,2))
                np.testing.assert_array_equal(actual,expected)

    def test_ordered_force_parity(self):
        rng=np.random.default_rng(42)
        n=80
        verts=rng.uniform(0,3,size=(n,3))
        verts[1]=verts[0]
        vel=rng.normal(size=(n,3))*.001
        radii=rng.uniform(.15,.35,n)
        density=rng.uniform(.8,1.2,n)
        for fit_type in (None,core.SvFitForce,core.SvFitForceMk2):
            for jit in (False,True):
                for stop in (False,True):
                    states=[]
                    for threshold in (n+1,n):
                        magnitude=np.linspace(.0001,.0002,n)
                        forces=[core.SvAttractionForce(magnitude,[.5],[1.],stop),
                                core.SvCollisionForce(magnitude)]
                        if fit_type is not None:
                            forces.append(fit_type([.0001],[.05],[.6],'Absolute'))
                        forces += [core.SvAlignForce(magnitude,[.5],[1.]),
                                   core.SvAttractionForce(magnitude,[2.],[1.],stop),
                                   core.SvCollisionForce([.0002])]
                        with patch.multiple(core,_BOUNDED_RELATION_MIN_PARTICLES=threshold,
                                            _BOUNDED_RELATION_NUMPY_MIN_PARTICLES=threshold):
                            ps=system(verts.copy(),forces,use_numba=jit,
                                      velocity=vel.copy(),radii=radii.copy(),
                                      density=density.copy(),limit=[.005])
                        if threshold==n:
                            self.assertIsNotNone(ps._bounded_relations)
                            ps._bounded_relations.block_pairs=127
                            self.assertFalse(hasattr(ps.relations,'indexes'))
                        else:
                            self.assertIsNone(ps._bounded_relations)
                        for _ in range(10):
                            ps.iterate()
                        states.append(ps)
                    for attr in ('verts','vel','rads','mass'):
                        np.testing.assert_allclose(getattr(states[0],attr),getattr(states[1],attr),
                                                   rtol=2e-10,atol=2e-10)

    def test_mixed_or_unknown_forces_keep_reference(self):
        verts=np.zeros((8,3))
        for extra in (core.SvCollisionForce([.001],use_spatial=True),
                      core.SvTimedForce(core.SvWorldForceMk2([[0,0,-1]],[.001],False),0,10)):
            with patch.multiple(core,_BOUNDED_RELATION_MIN_PARTICLES=1,
                                _BOUNDED_RELATION_NUMPY_MIN_PARTICLES=1):
                ps=system(verts,[core.SvCollisionForce([.001]),extra])
            self.assertIsNone(ps._bounded_relations)
            self.assertTrue(hasattr(ps.relations,'indexes'))

    def test_memory_and_time(self):
        rng=np.random.default_rng(43)
        n=2048
        verts=rng.uniform(0,n**(1/3),size=(n,3))
        radii=rng.uniform(.15,.35,n)
        records=[]
        results=[]
        for threshold in (n+1,n):
            def fixture():
                forces=[core.SvCollisionForce([.001,.002]),
                        core.SvFitForceMk2([.0001],[.05],[.6],'Absolute'),
                        core.SvAlignForce([.001],[.5],[1.]),
                        core.SvAttractionForce([.0001],[1.],[1.],True)]
                with patch.multiple(core,_BOUNDED_RELATION_MIN_PARTICLES=threshold,
                                            _BOUNDED_RELATION_NUMPY_MIN_PARTICLES=threshold):
                    return system(verts.copy(),forces,use_numba=False,radii=radii.copy(),limit=[.005])
            tracemalloc.start()
            try:
                ps=fixture()
                ps.iterate()
                _,peak=tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            results.append(tuple(getattr(ps,k).copy() for k in ('verts','vel','rads','mass')))
            samples=[]
            for _ in range(3):
                t=perf_counter();ps.iterate();samples.append(perf_counter()-t)
            records.append((peak,float(np.median(samples))))
            print(f'PULGA bounded exhaustive n={n} bounded={threshold==n} peak_bytes={peak} step={records[-1][1]:.6f}s')
        for x,y in zip(*results):
            np.testing.assert_allclose(x,y,rtol=2e-10,atol=2e-10)
        # Compare Python/NumPy tracked allocations, not process RSS.
        self.assertLess(records[1][0],records[0][0]/3)
        print(f'PULGA bounded exhaustive reduction={records[0][0]/records[1][0]:.3f}x speedup={records[0][1]/records[1][1]:.3f}x')


    def test_jit_bounded_against_accelerated_dense(self):
        from sverchok.utils.pulga_bounded_relations import _bounded_force_numba
        if _bounded_force_numba is None:
            self.skipTest('Numba unavailable')
        rng=np.random.default_rng(44)
        n=2048
        verts=rng.uniform(0,n**(1/3),size=(n,3))
        vel=rng.normal(size=(n,3))*.001
        radii=rng.uniform(.15,.35,n)
        timings=[]
        states=[]
        for threshold in (n+1,n):
            forces=[core.SvCollisionForce([.001,.002]),
                    core.SvFitForceMk2([.0001],[.05],[.6],'Absolute'),
                    core.SvAlignForce([.001],[.5],[1.]),
                    core.SvAttractionForce([.0001],[1.],[1.],True)]
            with patch.multiple(core,_BOUNDED_RELATION_MIN_PARTICLES=threshold,
                                            _BOUNDED_RELATION_NUMPY_MIN_PARTICLES=threshold):
                ps=system(verts.copy(),forces,use_numba=True,radii=radii.copy(),
                          velocity=vel.copy(),limit=[.005])
            ps.iterate()
            samples=[]
            for _ in range(5):
                t=perf_counter();ps.iterate();samples.append(perf_counter()-t)
            if threshold==n:
                self.assertIsNotNone(ps._bounded_relations)
                self.assertFalse(ps._bounded_relations._jit_failed)
                self.assertFalse(hasattr(ps.relations,'indexes'))
            states.append(tuple(getattr(ps,k).copy() for k in ('verts','vel','rads','mass')))
            timings.append(float(np.median(samples)))
        self.assertTrue(_bounded_force_numba.nopython_signatures)
        for x,y in zip(*states):
            np.testing.assert_allclose(x,y,rtol=2e-10,atol=2e-10)
        print(f'PULGA bounded JIT n={n} dense={timings[0]:.6f}s bounded={timings[1]:.6f}s speedup={timings[0]/timings[1]:.3f}x')


    def test_local_forces_and_moving_pins(self):
        rng=np.random.default_rng(45)
        n=100
        verts=rng.uniform(0,3,size=(n,3))
        vel=rng.normal(size=(n,3))*.001
        radii=rng.uniform(.15,.35,n)
        for jit in (False,True):
            states=[]
            for threshold in (n+1,n):
                forces=[core.SvCollisionForce([.001]),
                        core.SvWorldForceMk2([[0,0,-1]],[.00001],False),
                        core.SvPinForce([0],['XYZ'],[verts[0]+.1],True),
                        core.SvSpringsForce([(i,i+1) for i in range(n-1)],
                                            [.0001],[0.],[0.],False,use_numba=jit),
                        core.SvFitForceMk2([.0001],[.05],[.6],'Absolute'),
                        core.SvAlignForce([.001],[.5],[1.]),
                        core.SvAttractionForce([.0001],[1.],[1.],True)]
                with patch.multiple(core,_BOUNDED_RELATION_MIN_PARTICLES=threshold,
                                    _BOUNDED_RELATION_NUMPY_MIN_PARTICLES=threshold):
                    ps=system(verts.copy(),forces,use_numba=jit,radii=radii.copy(),
                              velocity=vel.copy(),limit=[.005])
                self.assertEqual(ps._bounded_relations is not None,threshold==n)
                for _ in range(20):
                    ps.iterate()
                states.append(ps)
            for attr in ('verts','vel','rads','mass'):
                np.testing.assert_allclose(getattr(states[0],attr),getattr(states[1],attr),
                                           rtol=2e-10,atol=2e-10)
            np.testing.assert_allclose(states[0].params['Pins Reactions'],
                                       states[1].params['Pins Reactions'],rtol=2e-10,atol=2e-10)
