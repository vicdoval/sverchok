# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from time import perf_counter
import numpy as np
from sverchok.utils import pulga_equilibrium as eq


def reference(tangent, first, second, free, count, blocks):
    from scipy.sparse import coo_matrix
    indices=np.full(count*3,-1,dtype=np.intp)
    indices[free]=np.arange(len(free))
    a,b=(indices.reshape(count,3)[endpoint] for endpoint in (first,second))
    shape=(len(first),3,3)
    rows=np.concatenate([np.broadcast_to(i[:,:,None],shape).ravel() for i in (a,b,a,b)])
    cols=np.concatenate([np.broadcast_to(i[:,None,:],shape).ravel() for i in (a,b,b,a)])
    keep=(rows>=0)&(cols>=0)
    data=np.concatenate((blocks.ravel(),blocks.ravel(),-blocks.ravel(),-blocks.ravel()))
    return coo_matrix((data[keep],(rows[keep],cols[keep])),
                      shape=(len(free),len(free))).tocsc()


@unittest.skipIf(eq.scipy is None,'SciPy unavailable')
class EquilibriumSparseTests(unittest.TestCase):
    def test_assembly_duplicate_edges_and_changing_zero_structure(self):
        rng=np.random.default_rng(42)
        first=np.array([0,0,1,1,2,3,0])
        second=np.array([1,1,2,3,3,4,4])
        free=np.array([0,2,3,4,7,8,10,12,14])
        tangent=eq._SparseTangent(5,free,first,second)
        saved_indices=tangent.indices.copy()
        saved_indptr=tangent.indptr.copy()
        for scale in (1.,0.,1.):
            blocks=rng.normal(size=(len(first),3,3))*scale
            expected=reference(tangent,first,second,free,5,blocks)
            actual=tangent.assemble(blocks)
            np.testing.assert_allclose(actual.toarray(),expected.toarray(),atol=1e-14)
            actual.eliminate_zeros()
            np.testing.assert_array_equal(tangent.indices,saved_indices)
            np.testing.assert_array_equal(tangent.indptr,saved_indptr)

    def test_empty_topology(self):
        first=second=np.empty(0,dtype=np.intp)
        for free in (np.empty(0,dtype=np.intp),np.arange(6)):
            tangent=eq._SparseTangent(2,free,first,second)
            matrix=tangent.assemble(np.empty((0,3,3)))
            self.assertEqual(matrix.shape,(len(free),len(free)))
            self.assertEqual(matrix.nnz,0)

    def test_benchmark(self):
        from scipy.sparse import coo_matrix
        rng=np.random.default_rng(43)
        for n in (32,100):
            count=n*n
            edges=np.asarray([(y*n+x,y*n+x+1) for y in range(n) for x in range(n-1)]
                  +[(y*n+x,(y+1)*n+x) for y in range(n-1) for x in range(n)])
            first,second=edges.T
            free=np.arange(3,3*count)
            indices=np.full(count*3,-1,dtype=np.intp)
            indices[free]=np.arange(len(free))
            a,b=(indices.reshape(count,3)[endpoint] for endpoint in (first,second))
            shape=(len(first),3,3)
            rows=np.concatenate([np.broadcast_to(i[:,:,None],shape).ravel() for i in (a,b,a,b)])
            cols=np.concatenate([np.broadcast_to(i[:,None,:],shape).ravel() for i in (a,b,b,a)])
            keep=(rows>=0)&(cols>=0)
            rows,cols=rows[keep],cols[keep]
            t=perf_counter()
            tangent=eq._SparseTangent(count,free,first,second)
            setup=perf_counter()-t
            blocks=rng.normal(size=shape)
            def old():
                data=np.concatenate((blocks.ravel(),blocks.ravel(),-blocks.ravel(),-blocks.ravel()))
                matrix=coo_matrix((data[keep],(rows,cols)),shape=(len(free),len(free))).tocsc()
                matrix.eliminate_zeros()
                return matrix
            def new():
                matrix=tangent.assemble(blocks)
                matrix.eliminate_zeros()
                return matrix
            np.testing.assert_allclose(old().data,new().data,atol=1e-14)
            times=[]
            for run in (old,new):
                samples=[]
                for _ in range(7):
                    t=perf_counter();run();samples.append(perf_counter()-t)
                times.append(float(np.median(samples)))
            print(f'PULGA equilibrium CSC vertices={count} edges={len(first)} setup={setup:.6f}s coo={times[0]:.6f}s csc={times[1]:.6f}s speedup={times[0]/times[1]:.3f}x')
