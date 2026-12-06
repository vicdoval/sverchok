# SPDX-License-Identifier: GPL-3.0-or-later
"""Experimental NumPy-only triangulation of planar caps with holes.

Strictly disjoint simple contours are interpreted by even/odd nesting.
No new vertices are introduced. A visibility bridge converts each hole to
a weakly simple ring, then ear clipping and topology/area checks validate
the triangulation. Invalid/touching contours are rejected, not filled.
This module is not yet enabled in the production Bisect node.
"""
from collections import Counter
import numpy as np

try:
    from . import mesh_bisect_numpy as core
except ImportError:
    import mesh_bisect_numpy as core


EPS = 1e-12


def cross(a, b, c):
    x, y = b - a
    u, v = c - a
    return float(x*v - y*u)


def area2(poly):
    return float(np.sum(poly[:,0]*np.roll(poly[:,1],-1) -
                        poly[:,1]*np.roll(poly[:,0],-1)))


def on_segment(a,b,p):
    return (abs(cross(a,b,p)) <= EPS and
            np.all(p >= np.minimum(a,b)-EPS) and
            np.all(p <= np.maximum(a,b)+EPS))


def intersects(a,b,c,d):
    if (np.any(np.maximum(a,b) < np.minimum(c,d)-EPS) or
            np.any(np.maximum(c,d) < np.minimum(a,b)-EPS)):
        return False
    ab_c,ab_d=cross(a,b,c),cross(a,b,d)
    cd_a,cd_b=cross(c,d,a),cross(c,d,b)
    if ((ab_c > EPS and ab_d < -EPS) or (ab_c < -EPS and ab_d > EPS)) and (
            (cd_a > EPS and cd_b < -EPS) or (cd_a < -EPS and cd_b > EPS)):
        return True
    return (on_segment(a,b,c) or on_segment(a,b,d) or
            on_segment(c,d,a) or on_segment(c,d,b))


def edge_pairs(ring):
    return zip(ring, ring[1:]+ring[:1])


def validate_contours(rings, xy):
    edges=[]
    for ring in rings:
        if len(ring)<3 or len(set(ring))!=len(ring) or abs(area2(xy[ring]))<=EPS:
            raise ValueError('Invalid or degenerate cap contour')
        for a,b in edge_pairs(ring):
            if np.linalg.norm(xy[a]-xy[b])<=EPS:
                raise ValueError('Coincident cap contour vertices')
            for c,d in edges:
                shared={a,b}&{c,d}
                if shared:
                    # Adjacent edges may touch only at their common endpoint.
                    if len(shared)!=1:
                        raise ValueError('Repeated cap contour edge')
                    s=next(iter(shared))
                    p=b if a==s else a
                    q=d if c==s else c
                    if on_segment(xy[s],xy[p],xy[q]) or on_segment(xy[s],xy[q],xy[p]):
                        raise ValueError('Overlapping cap contour edges')
                elif intersects(xy[a],xy[b],xy[c],xy[d]):
                    raise ValueError('Intersecting or touching cap contours')
            edges.append((a,b))
    return edges


def inside(p, ring, xy):
    return core._point_inside_2d(p,xy[ring])


def visible(a,b,edges,xy):
    for c,d in edges:
        shared={a,b}&{c,d}
        if shared:
            if len(shared)!=1:
                return False
            s=next(iter(shared))
            p=b if a==s else a
            q=d if c==s else c
            if on_segment(xy[s],xy[p],xy[q]) or on_segment(xy[s],xy[q],xy[p]):
                return False
        elif intersects(xy[a],xy[b],xy[c],xy[d]):
            return False
    return True


def bridge_holes(outer,holes,xy):
    ring=outer[:]
    edges=[edge for boundary in [outer]+holes for edge in edge_pairs(boundary)]
    # Process rightmost holes first. Other holes and previously added
    # bridges remain visibility obstacles.
    holes=sorted(holes,key=lambda h:max(xy[i,0] for i in h),reverse=True)
    for hole in holes:
        bridge=None
        counts=Counter(ring)
        for hpos in sorted(range(len(hole)),key=lambda i:(-xy[hole[i],0],xy[hole[i],1])):
            h=hole[hpos]
            candidates=sorted(range(len(ring)),key=lambda i:(
                counts[ring[i]]!=1,float(np.sum((xy[ring[i]]-xy[h])**2)),i))
            for opos in candidates:
                o=ring[opos]
                # Avoid attaching another bridge to an ambiguous duplicate
                # occurrence of an earlier bridge endpoint.
                if counts[o]!=1 or not visible(o,h,edges,xy):
                    continue
                mid=(xy[o]+xy[h])*.5
                if not inside(mid,outer,xy) or any(inside(mid,k,xy) for k in holes):
                    continue
                bridge=(opos,hpos,o,h)
                break
            if bridge is not None:
                break
        if bridge is None:
            raise ValueError('Cannot find a visible bridge for cap hole')
        opos,hpos,o,h=bridge
        cycle=hole[hpos:]+hole[:hpos]
        ring=ring[:opos+1]+cycle+[h,o]+ring[opos+1:]
        edges.append((o,h))
    return ring


def earclip_weak_ring(ring,xy):
    remaining=list(ring)
    triangles=[]
    while len(remaining)>3:
        found=False
        for i,b in enumerate(remaining):
            a,c=remaining[i-1],remaining[(i+1)%len(remaining)]
            if len({a,b,c})<3 or cross(xy[a],xy[b],xy[c])<=EPS:
                continue
            # Repeated bridge endpoints are the same geometric vertex.
            # All other boundary vertices, including collinear ones, must
            # remain outside the ear to preserve boundary segmentation.
            ids=np.asarray([v for v in remaining if v not in (a,b,c)],dtype=np.intp)
            p=xy[ids]
            def left(u,v):
                delta=xy[v]-xy[u]
                q=p-xy[u]
                return delta[0]*q[:,1]-delta[1]*q[:,0]
            if np.any((left(a,b)>=-EPS)&(left(b,c)>=-EPS)&(left(c,a)>=-EPS)):
                continue
            triangles.append([a,b,c])
            remaining.pop(i)
            found=True
            break
        if not found:
            raise ValueError('Cannot triangulate cap with holes; degenerate bridge or contour')
    if len(set(remaining))!=3 or cross(*xy[remaining])<=EPS:
        raise ValueError('Degenerate final cap triangle')
    triangles.append(remaining)
    return triangles


def triangulate_region(outer,holes,xy):
    outer=outer if area2(xy[outer])>0 else outer[::-1]
    holes=[h if area2(xy[h])<0 else h[::-1] for h in holes]
    triangles=earclip_weak_ring(bridge_holes(outer,holes,xy),xy)
    # Check every original boundary edge, every internal edge and total area.
    # An invalid result is never silently returned as a solid cap.
    expected={core._edge(a,b) for r in [outer]+holes for a,b in edge_pairs(r)}
    incidence=Counter(core._edge(a,b) for t in triangles for a,b in edge_pairs(t))
    if ({e for e,n in incidence.items() if n==1}!=expected or
            any(n not in (1,2) for n in incidence.values())):
        raise ValueError('Cap triangulation failed boundary incidence check')
    expected_area=area2(xy[outer])+sum(area2(xy[h]) for h in holes)
    actual_area=sum(area2(xy[t]) for t in triangles)
    if expected_area<=EPS or not np.isclose(actual_area,expected_area,rtol=1e-9,atol=EPS):
        raise ValueError('Cap triangulation failed area check')
    for t in triangles:
        p=xy[t].mean(axis=0)
        if not inside(p,outer,xy) or any(inside(p,h,xy) for h in holes):
            raise ValueError('Cap triangle outside filled region')
    return triangles


def triangulate_nested_loops(loops, projected, keep_positive):
    """Return original vertex IDs, using even/odd containment depth."""
    ids=[v for ring in loops for v in ring]
    if len(ids)!=len(set(ids)):
        raise ValueError('Cap contours share vertices')
    xy=np.concatenate(projected,axis=0).astype(np.float64,copy=True)
    if not np.isfinite(xy).all():
        raise ValueError('Cap contour coordinates must be finite')
    xy-=xy[0].copy()
    scale=float(np.max(np.ptp(xy,axis=0)))
    if scale<=0 or not np.isfinite(scale):
        raise ValueError('Degenerate cap contour extent')
    xy/=scale
    rings=[]
    start=0
    for ring in loops:
        rings.append(list(range(start,start+len(ring))))
        start+=len(ring)
    validate_contours(rings,xy)
    areas=[abs(area2(xy[r])) for r in rings]
    parents=[]
    for i,r in enumerate(rings):
        enclosing=[j for j,s in enumerate(rings)
                   if areas[j]>areas[i] and inside(xy[r[0]],s,xy)]
        parents.append(min(enclosing,key=areas.__getitem__) if enclosing else None)
    depths=[]
    for parent in parents:
        depth=0
        while parent is not None:
            depth+=1
            parent=parents[parent]
        depths.append(depth)
    result=[]
    for i,outer in enumerate(rings):
        if depths[i]%2:
            continue
        holes=[rings[j] for j,p in enumerate(parents) if p==i]
        if holes:
            faces=triangulate_region(outer,holes,xy)
        else:
            faces=[outer if area2(xy[outer])>0 else outer[::-1]]
        for face in faces:
            if keep_positive:
                face=face[::-1]
            result.append([ids[v] for v in face])
    return result


def cap_loops_with_holes(faces,coords,signed,normal,threshold,keep_positive):
    """Prototype replacement for core._cap_loops, retaining ordinary caps."""
    loops=core._boundary_loops(faces,signed,threshold)
    if not loops:
        return []
    axis=np.eye(3)[np.argmin(np.abs(normal))]
    u=np.cross(normal,axis)
    u/=np.linalg.norm(u)
    v=np.cross(normal,u)
    projected=[np.column_stack((coords[r]@u,coords[r]@v)) for r in loops]
    low=np.asarray([p.min(axis=0) for p in projected])
    high=np.asarray([p.max(axis=0) for p in projected])
    try:
        core._check_cap_nesting(projected,low,high)
    except ValueError as exc:
        if 'nested cut loops' not in str(exc):
            raise
        return triangulate_nested_loops(loops,projected,keep_positive)
    desired=-normal if keep_positive else normal
    caps=[]
    for ring in loops:
        poly=coords[ring]
        area=np.cross(poly,np.roll(poly,-1,axis=0)).sum(axis=0)
        caps.append(ring[::-1] if np.dot(area,desired)<0 else ring)
    return caps
