# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded-memory upper-triangle traversal for modular Pulga forces.

This is still exhaustive: no spatial cutoff approximation. Every pass uses
the same lexicographic pair order as cross_indices3. Geometry is captured at
the start of the iteration, independently of later Fit or other force effects.
"""
import numpy as np


class BoundedRelations:
    def __init__(self,ps,block_pairs=65536):
        if block_pairs<1:
            raise ValueError("block_pairs must be positive")
        n=ps.v_len
        self.row_starts=np.r_[0,np.cumsum(np.arange(n-1,-1,-1,dtype=np.int64))]
        self.block_pairs=block_pairs
        self.pair_count=int(self.row_starts[-1])
        self.radii=ps.rads.copy()
        self.mass=ps.mass.copy()
        self.positions=None

    def snapshot(self,ps):
        self.positions=ps.verts.copy()
        if ps.size_change:
            self.radii=ps.rads.copy()
            self.mass=ps.mass.copy()

    def blocks(self):
        for start in range(0,self.pair_count,self.block_pairs):
            ids=np.arange(start,min(start+self.block_pairs,self.pair_count),dtype=np.int64)
            a=np.searchsorted(self.row_starts,ids,side='right')-1
            b=a+1+ids-self.row_starts[a]
            delta=self.positions[a]-self.positions[b]
            dist=np.linalg.norm(delta,axis=1)
            yield a,b,delta,dist

    def collision(self,ps,force):
        for endpoint in range(2):
            for a,b,delta,dist in self.blocks():
                sum_rad=self.radii[a]+self.radii[b]
                active=sum_rad>dist
                a,b=a[active],b[active]
                target,other=(a,b) if endpoint==0 else (b,a)
                normal=delta[active]/np.clip(dist[active],1e-6,1e4)[:,None]
                extension=(dist[active]-sum_rad[active])[:,None]
                strength=(force.f_magnitude if force.uniform_magnitude
                          else force.f_magnitude[other])[:,None]
                np.add.at(ps.force_resultant,target,
                          (-normal if endpoint==0 else normal)*extension*strength)

    def contacts(self,touch):
        touch.fill(False)
        for a,b,_,dist in self.blocks():
            active=self.radii[a]+self.radii[b]>dist
            touch[a[active]]=True
            touch[b[active]]=True

    def align(self,ps,force):
        for endpoint in range(2):
            for a,b,_,dist in self.blocks():
                active=dist<force.max_distance
                a,b=a[active],b[active]
                target,other=(a,b) if endpoint==0 else (b,a)
                dist2=np.power(np.clip(dist[active],1e-6,1e4),force.decay)
                strength=force.f_strength if force.uniform_strength else force.f_strength[target]
                scale=(strength/(dist2*ps.v_len))[:,None]
                np.add.at(ps.force_resultant,target,ps.vel[other]*scale)

    def attraction(self,ps,force):
        for endpoint in range(2):
            for a,b,delta,dist in self.blocks():
                active=(dist<force.max_distance)&(dist>0)
                if force.stop_on_collide:
                    if ps.size_change:
                        active &= dist>=ps.rads[a]+ps.rads[b]
                    else:
                        active &= ~(self.radii[a]+self.radii[b]>dist)
                a,b=a[active],b[active]
                target,other=(a,b) if endpoint==0 else (b,a)
                dist2=np.power(dist[active],force.decay)[:,None]
                normal=delta[active]/np.clip(dist[active],1e-6,1e4)[:,None]
                direction=normal/dist2*(self.mass[a]*self.mass[b])[:,None]
                strength=force.f_magnitude if force.uniform_magnitude else force.f_magnitude[other,None]
                np.add.at(ps.force_resultant,target,
                          (-direction if endpoint==0 else direction)*strength)
