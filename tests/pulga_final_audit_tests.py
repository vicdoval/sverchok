# SPDX-License-Identifier: GPL-3.0-or-later
"""Integration regressions, including actual linked Blender node sockets."""
import unittest
import bpy
import numpy as np
from sverchok.utils import pulga_physics_modular_core as core
from sverchok.core.socket_data import get_output_socket_data
from sverchok.tests.pulga_simulation_benchmark_tests import net,particles,lite_particles


class FinalAuditTests(unittest.TestCase):
    def test_long_trajectories_all_dependency_modes(self):
        for name,fixture,size in (('net',net,8),('particles',particles,64),
                                  ('lite',lite_particles,64)):
            with self.subTest(case=name):
                reference_step,reference=fixture(size,False)
                candidate_step,candidate=fixture(size,True)
                for i in range(1,1001):
                    reference_step()
                    candidate_step()
                    if i in (1,10,100,1000):
                        for field in ('verts','vel','rads','mass'):
                            a,b=getattr(reference,field),getattr(candidate,field)
                            self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
                            np.testing.assert_allclose(a,b,rtol=2e-6,atol=2e-8,
                                                       err_msg=f'{name} step {i} {field}')

    def test_linked_tension_only_nodes(self):
        tree=bpy.data.node_groups.new('Pulga linked cable audit','SverchCustomTreeType')
        tree.sv_process=False
        try:
            source=tree.nodes.new('SvPlaneNodeMk3')
            spring=tree.nodes.new('SvPulgaSpringsForceNode')
            dynamic=tree.nodes.new('SvPulgaPhysicsSolverNode')
            equilibrium=tree.nodes.new('SvPulgaEquilibriumSolverNode')
            sink1=tree.nodes.new('SvPulgaPhysicsSolverNode')
            sink2=tree.nodes.new('SvPulgaPhysicsSolverNode')
            tree.links.new(source.outputs['Edges'],spring.inputs['Springs'])
            # A linked Length socket selects fixed rather than initial length.
            length_source=tree.nodes.new('SvPlaneNodeMk3')
            tree.links.new(length_source.outputs['Edges'],spring.inputs['Length'])
            for solver,sink in ((dynamic,sink1),(equilibrium,sink2)):
                tree.links.new(source.outputs['Vertices'],solver.inputs['Initial_Pos'])
                tree.links.new(spring.outputs['Force'],solver.inputs['Forces'])
                tree.links.new(solver.outputs['Vertices'],sink.inputs['Initial_Pos'])
            spring.fixed_len=1.
            spring.stiffness=.125
            dynamic.iterations=1
            dynamic.max_vel=0.
            equilibrium.method='NUMPY'
            initial=[[0.,0.,0.],[.5,0.,0.]]
            def seed():
                # Manual process() calls bypass the tree scheduler, which
                # normally transfers output data into each input's own cache.
                source.outputs['Vertices'].sv_set([initial])
                source.outputs['Edges'].sv_set([[[0,1]]])
                length_source.outputs['Edges'].sv_set([[1.]])
                spring.inputs['Springs'].sv_set(get_output_socket_data(source,'Edges'))
                spring.inputs['Length'].sv_set(get_output_socket_data(length_source,'Edges'))
            def run_solver(solver):
                seed()
                spring.process()
                solver.inputs['Initial_Pos'].sv_set(get_output_socket_data(source,'Vertices'))
                solver.inputs['Forces'].sv_set(get_output_socket_data(spring,'Force'))
                solver.process()
            for jit in (False,True):
                spring.use_numba=dynamic.use_numba=equilibrium.use_numba=jit
                for tension in (False,True):
                    spring.tension_only=tension
                    seed()
                    spring.process()
                    force=get_output_socket_data(spring,'Force')[0][0]
                    self.assertEqual(force.tension_only,tension)
                    for numpy_output in (False,True):
                        dynamic.output_numpy=numpy_output
                        run_solver(dynamic)
                        result=np.asarray(get_output_socket_data(dynamic,'Vertices')[0])
                        expected=.5 if tension else .625
                        self.assertAlmostEqual(np.linalg.norm(result[1]-result[0]),expected,places=7)
                    for method in ('NUMPY','AUTO','SCIPY') if core.scipy is not None else ('NUMPY','AUTO'):
                        equilibrium.method=method
                        run_solver(equilibrium)
                        result=np.asarray(get_output_socket_data(equilibrium,'Vertices')[0])
                        self.assertAlmostEqual(np.linalg.norm(result[1]-result[0]),
                                               .5 if tension else 1.,places=5)
        finally:
            bpy.data.node_groups.remove(tree)
