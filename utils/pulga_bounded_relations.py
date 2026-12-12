# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded-memory upper-triangle traversal for modular Pulga forces.

This is still exhaustive: no spatial cutoff approximation. Every pass uses
the same lexicographic pair order as cross_indices3. Geometry is captured at
the start of the iteration, independently of later Fit or other force effects.
"""
import numpy as np
import warnings
from sverchok.dependencies import numba


def _bounded_force_loop(positions,radii,live_radii,mass,velocity,strength,
                        cutoff,decay,stop,changing,mode,resultant,touch):
    """Two endpoint passes over all unordered pairs, with constant scratch.

    Fit needs only one pass; all other modes preserve lexicographic
    endpoint scatter order. No force can change the snapshot geometry.
    """
    n=len(positions)
    for endpoint in range(1 if mode==3 else 2):
        for a in range(n-1):
            for b in range(a+1,n):
                x=positions[a,0]-positions[b,0]
                y=positions[a,1]-positions[b,1]
                z=positions[a,2]-positions[b,2]
                dist=np.sqrt(x*x+y*y+z*z)
                target,other=(a,b) if endpoint==0 else (b,a)
                if mode==3:
                    if radii[a]+radii[b]>dist:
                        touch[a]=True
                        touch[b]=True
                    continue
                corrected=np.minimum(1e4,np.maximum(1e-6,dist))
                if mode==0:
                    sum_rad=radii[a]+radii[b]
                    if not sum_rad>dist:
                        continue
                    extension=dist-sum_rad
                    k=strength[0 if len(strength)==1 else other]
                    for axis in range(3):
                        normal=(x if axis==0 else y if axis==1 else z)/corrected
                        resultant[target,axis]+=(-normal if endpoint==0 else normal)*extension*k
                elif mode==1:
                    if not dist<cutoff:
                        continue
                    scale=strength[0 if len(strength)==1 else target]/(corrected**decay*n)
                    for axis in range(3):
                        resultant[target,axis]+=velocity[other,axis]*scale
                else:
                    if not (dist>0. and dist<cutoff):
                        continue
                    if stop:
                        if changing:
                            if not dist>=live_radii[a]+live_radii[b]:
                                continue
                        elif radii[a]+radii[b]>dist:
                            continue
                    power=dist**decay
                    product=mass[a]*mass[b]
                    k=strength[0 if len(strength)==1 else other]
                    for axis in range(3):
                        normal=(x if axis==0 else y if axis==1 else z)/corrected
                        direction=normal/power*product
                        resultant[target,axis]+=(-direction if endpoint==0 else direction)*k


_bounded_force_numba=None
if numba is not None and not numba.config.DISABLE_JIT:
    _bounded_force_numba=numba.njit(cache=True,boundscheck=True,error_model="numpy")(_bounded_force_loop)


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
        self._jit_failed=False
        self._touch_scratch=np.empty(n,dtype=np.bool_)
        self._dummy_strength=np.ones(1,dtype=np.float64)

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

    def _try_force(self,ps,mode,strength=None,cutoff=0.,decay=0.,stop=False,touch=None):
        if (not getattr(ps,'use_numba_integration',False)
                or _bounded_force_numba is None or self._jit_failed):
            return False
        if strength is None:
            strength=self._dummy_strength
        if touch is None:
            touch=self._touch_scratch
        arrays=(self.positions,self.radii,ps.rads,self.mass,ps.vel,strength,ps.force_resultant)
        if (any(a.dtype!=np.float64 or not a.dtype.isnative for a in arrays)
                or self.positions.shape!=(ps.v_len,3)
                or ps.vel.shape!=self.positions.shape
                or ps.force_resultant.shape!=self.positions.shape
                or not ps.force_resultant.flags.writeable
                or any(a.shape!=(ps.v_len,) for a in (self.radii,ps.rads,self.mass))
                or strength.ndim!=1 or len(strength) not in (1,ps.v_len)
                or any(np.may_share_memory(ps.force_resultant,a) for a in arrays[:-1])
                or np.asarray(cutoff).ndim!=0 or np.asarray(decay).ndim!=0
                or np.asarray(cutoff).dtype.kind not in "bifu"
                or np.asarray(decay).dtype.kind not in "bifu"):
            return False
        args=(*arrays[:5],strength,float(cutoff),float(decay),bool(stop),
              bool(ps.size_change),mode,ps.force_resultant,touch)
        signature=tuple(numba.typeof(a) for a in args)
        if signature not in _bounded_force_numba.signatures:
            try:
                _bounded_force_numba.compile(signature)
            except numba.core.errors.NumbaError as error:
                self._jit_failed=True
                warnings.warn(f"Pulga bounded relation JIT failed; using NumPy: {error}",
                              RuntimeWarning,stacklevel=2)
                return False
        _bounded_force_numba(*args)
        return True

    def collision(self,ps,force):
        if self._try_force(ps,0,force.f_magnitude):
            return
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

    def contacts(self,touch,ps=None):
        touch.fill(False)
        if ps is not None and self._try_force(ps,3,touch=touch):
            return
        for a,b,_,dist in self.blocks():
            active=self.radii[a]+self.radii[b]>dist
            touch[a[active]]=True
            touch[b[active]]=True

    def align(self,ps,force):
        if self._try_force(ps,1,force.f_strength,force.max_distance,force.decay):
            return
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
        if self._try_force(ps,2,force.f_magnitude,force.max_distance,force.decay,force.stop_on_collide):
            return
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
