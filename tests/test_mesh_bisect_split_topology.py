# SPDX-License-Identifier: GPL-3.0-or-later
"""Split topology inputs: no duplicate cuts, no dropped loose edges."""
import unittest
import numpy as np
from test_mesh_bisect_numpy import V, F
from test_mesh_bisect_batch_clip import prisms
import mesh_bisect_numpy as core


def boundary(faces):
    return sorted({tuple(sorted((a,b))) for face in faces
                   for a,b in zip(face,face[1:]+face[:1])})


class TestSplitTopology(unittest.TestCase):
    def equal(self,a,b):
        np.testing.assert_array_equal(a.vertices,b.vertices)
        np.testing.assert_array_equal(a.edges,b.edges)
        self.assertEqual(a.faces,b.faces)
        if a.masks is not None:
            self.assertEqual(a.masks.as_lists(),b.masks.as_lists())
        if a.provenance is not None:
            self.assertEqual(a.provenance.as_lists(),b.provenance.as_lists())

    def test_explicit_polygon_edges_do_not_change_results(self):
        for v,f in ((V,F),prisms(128,4)):
            e=boundary(f)
            e=e+[list(reversed(edge)) for edge in e[:5]]
            for ci,co,fill in ((False,False,False),(True,False,True),
                               (False,True,True),(True,True,False)):
                kw=dict(clear_inner=ci,clear_outer=co,fill=fill,
                        with_masks=True,with_provenance=True)
                for z in (0.,3.):
                    args=(v,f,(0,0,z),(0,0,1))
                    self.equal(core.bisect_mesh(*args,**kw),
                               core.bisect_mesh(*args,edges=e,**kw))

    def test_loose_edges_in_small_and_large_face_meshes(self):
        for v,f in ((V,F),prisms(128,4)):
            n=len(v)
            x=float(np.max(np.asarray(v)[:,0]))+10
            xyz=np.vstack((v,[[x,0,-1],[x,0,1],[x,1,1]]))
            loose=[[n,n+1],[n+1,n+2]]
            edges=boundary(f)+loose
            p=core.PreparedBisectMesh(xyz,f,edges=edges)
            for ci,co,fill in ((False,False,False),(True,False,True),
                               (False,True,True),(True,True,False)):
                kw=dict(clear_inner=ci,clear_outer=co,fill=fill,
                        with_masks=True,with_provenance=True)
                for z in (0.,3.,3.):
                    point,normal=(0,0,z),(0,0,1)
                    r=core.bisect_mesh(xyz,f,point,normal,edges=edges,**kw)
                    self.equal(r,p.bisect(point,normal,**kw))
                    face_only=core.bisect_mesh(v,f,point,normal,**kw)
                    wire_only=core.bisect_mesh(xyz[n:],[[0,1],[1,2]],point,normal,**kw)
                    ids=np.flatnonzero(r.vertices[:,0]==x)
                    self.assertEqual(len(ids),len(wire_only.vertices))
                    self.assertEqual(len(r.vertices),len(face_only.vertices)+len(wire_only.vertices))
                    self.assertEqual(len(r.faces),len(face_only.faces))
                    self.assertEqual(len(r.edges),len(face_only.edges)+len(wire_only.edges))
                    self.assertEqual(int(r.masks.cap_faces.sum()),
                                     int(face_only.masks.cap_faces.sum()))
                    a,b=r.provenance.vertex_sources.T
                    np.testing.assert_allclose(r.vertices,
                        xyz[a]+r.provenance.vertex_factor[:,None]*(xyz[b]-xyz[a]),atol=1e-10)

    def test_wire_attached_to_surface_vertex_and_empty_topology(self):
        v=np.vstack((V,[[3,0,-1]]))
        r=core.bisect_mesh(v,F,(0,0,0),(0,0,1),edges=[[4,8]],
                           with_provenance=True)
        self.assertEqual(len(r.vertices),14)
        self.assertEqual(len(r.edges),22)
        p=core.bisect_mesh(V,[],(0,0,0),(0,0,1),clear_inner=True,edges=[])
        self.assertEqual(len(p.vertices),4)
        self.assertEqual(len(p.edges),0)
        self.equal(core.bisect_mesh(V,[[0,4]],(0,0,0),(0,0,1)),
                   core.bisect_mesh(V,[],(0,0,0),(0,0,1),edges=[[0,4]]))

    def test_validation(self):
        for faces,edges in (([[0,1]],[]),(F,[[0,1,2]]),(F,[[0,99]])):
            with self.assertRaises(ValueError):
                core.bisect_mesh(V,faces,(0,0,0),(0,0,1),edges=edges)


if __name__ == '__main__':
    unittest.main()
