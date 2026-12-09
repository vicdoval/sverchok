# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_equilibrium as eq


@unittest.skipIf(eq.scipy is None, 'SciPy unavailable')
class EquilibriumIterativeTests(unittest.TestCase):
    def test_checked_step_and_rejections(self):
        from scipy.sparse import csc_matrix
        tangent=eq._SparseTangent(2,np.array([3,4,5]),np.array([0]),np.array([1]))
        gradient=np.array([1.,2.,3.])
        matrix=csc_matrix([[4.,1.,0.],[1.,3.,.5],[0.,.5,2.]])
        step=tangent.iterative_direction(matrix,gradient,rtol=1e-10)
        np.testing.assert_allclose(step,np.linalg.solve(matrix.toarray(),-gradient),atol=1e-10)
        self.assertIsNone(tangent.iterative_direction(matrix,gradient,rtol=1e-12,maxiter=1))
        self.assertIsNone(tangent.iterative_direction(csc_matrix(np.diag([1.,0.,1.])),gradient))
        self.assertIsNone(tangent.iterative_direction(csc_matrix(np.diag([1.,-1.,1.])),gradient))
        self.assertIsNone(tangent.iterative_direction(matrix,np.zeros(3)))

    def test_benchmark(self):
        from scipy.sparse.linalg import spsolve
        rng=np.random.default_rng(42)
        for n in (24,48,96):
            vertices=np.array([[float(x),float(y),0.] for y in range(n) for x in range(n)])
            edges=np.asarray([(y*n+x,y*n+x+1) for y in range(n) for x in range(n-1)]
                  +[(y*n+x,(y+1)*n+x) for y in range(n-1) for x in range(n)])
            first,second=edges.T
            count=len(vertices)
            fixed=np.zeros((n,n),dtype=bool)
            fixed[[0,-1],:]=True;fixed[:,[0,-1]]=True
            free=np.flatnonzero(np.repeat(~fixed.ravel(),3))
            rest=np.full(len(edges),.75)
            _,_,blocks=eq._spring_values(vertices,first,second,rest,
                np.full(len(edges),10.),np.full(len(edges),np.inf),True)
            tangent=eq._SparseTangent(count,free,first,second)
            matrix=tangent.assemble(blocks)
            matrix.eliminate_zeros()
            gradient=rng.normal(size=len(free))
            reference=spsolve(matrix,-gradient)
            timings=[]
            for run in (lambda:spsolve(matrix,-gradient),
                        lambda:tangent.iterative_direction(matrix,gradient)):
                samples=[]
                step=None
                for _ in range(3):
                    t=perf_counter();step=run();samples.append(perf_counter()-t)
                timings.append(float(np.median(samples)))
            if step is not None:
                self.assertLessEqual(np.linalg.norm(matrix@step+gradient),
                                     1.01e-5*np.linalg.norm(gradient))
                self.assertLess(np.dot(step,gradient),0.)
                self.assertLess(np.linalg.norm(step-reference)/np.linalg.norm(reference),.005)
            print(f'PULGA equilibrium CG vertices={count} dofs={len(free)} direct={timings[0]:.6f}s cg={timings[1]:.6f}s accepted={step is not None} speedup={timings[0]/timings[1]:.3f}x')


    def test_compare_preconditioners(self):
        from scipy.sparse.linalg import LinearOperator, spilu
        rng=np.random.default_rng(44)
        # Compare Jacobi with incomplete LU on the same prestressed net.
        # ILU is not guaranteed symmetric positive definite: use BiCGSTAB
        # rather than CG for that preconditioner.
        from scipy.sparse.linalg import bicgstab
        for n in (48,96):
            vertices=np.array([[float(x),float(y),0.] for y in range(n) for x in range(n)])
            edges=np.asarray([(y*n+x,y*n+x+1) for y in range(n) for x in range(n-1)]
                  +[(y*n+x,(y+1)*n+x) for y in range(n-1) for x in range(n)])
            first,second=edges.T
            fixed=np.zeros((n,n),dtype=bool)
            fixed[[0,-1],:]=True;fixed[:,[0,-1]]=True
            free=np.flatnonzero(np.repeat(~fixed.ravel(),3))
            _,_,blocks=eq._spring_values(vertices,first,second,np.full(len(edges),.75),
                np.full(len(edges),10.),np.full(len(edges),np.inf),True)
            tangent=eq._SparseTangent(len(vertices),free,first,second)
            matrix=tangent.assemble(blocks)
            matrix.eliminate_zeros()
            rhs=rng.normal(size=len(free))
            for fill in (2.,5.):
                samples=[]
                accepted=False
                for _ in range(3):
                    t=perf_counter()
                    try:
                        ilu=spilu(matrix,drop_tol=1e-3,fill_factor=fill)
                        setup=perf_counter()-t
                        preconditioner=LinearOperator(matrix.shape,matvec=ilu.solve,dtype=np.float64)
                        try:
                            step,info=bicgstab(matrix,rhs,M=preconditioner,rtol=1e-5,atol=0.,maxiter=300)
                        except TypeError:
                            step,info=bicgstab(matrix,rhs,M=preconditioner,tol=1e-5,atol=0.,maxiter=300)
                        accepted=(info==0 and np.isfinite(step).all()
                            and np.linalg.norm(matrix@step-rhs)<=1.01e-5*np.linalg.norm(rhs)
                            and np.dot(step,rhs)>0.)
                    except RuntimeError:
                        setup=perf_counter()-t
                        accepted=False
                    samples.append(perf_counter()-t)
                print(f'PULGA equilibrium ILU vertices={len(vertices)} fill={fill} setup={setup:.6f}s total={np.median(samples):.6f}s accepted={accepted}')
