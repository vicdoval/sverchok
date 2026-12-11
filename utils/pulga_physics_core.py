# This file is part of project Sverchok. It's copyrighted by the contributors
# recorded in the version control history of the file, available from
# its original location https://github.com/nortikin/sverchok/commit/master
#
# SPDX-License-Identifier: GPL3
# License-Filename: LICENSE

import numpy as np
import warnings
from sverchok.dependencies import numba
from sverchok.utils.pulga_contact_bvh import (
    ContactBVHCache, _prepare_contact_bvh, _query_contact_bvh)

def cross_indices3(n):
    '''create crossed indices'''

    nu = np.sum(np.arange(n, dtype=np.int64))
    ind = np.zeros((nu, 2), dtype=np.int16 if n <= 32768 else np.int32)
    c = 0
    for i in range(n-1):
        l = n-i-1
        np_i = np.full(n-i-1, i, dtype=np.int32)
        np_j = np.arange(i+1, n, dtype=np.int32)
        np_a = np.stack((np_i, np_j), axis=-1)
        ind[c:c+l, :] = np_a
        c += l

    return ind


def numpy_match_long_repeat(p):
    '''match list length by repeating last one'''
    q = []
    maxl = 0
    for g in p:
        maxl = max(maxl, g.shape[0])
    for g in p:
        difl = maxl - g.shape[0]
        if difl > 0:
            rr = np.repeat(g[np.newaxis, -1], difl, axis=0)
            g = np.concatenate((g, rr))
        q.append(g)
    return q


def numpy_fit_long_repeat(p, maxl):
    '''match list length by repeating last one or removing end'''
    q = []
    for g in p:
        difl = maxl - g.shape[0]
        if difl > 0:
            rr = np.repeat(g[np.newaxis, -1], difl, axis=0)
            g = np.concatenate((g, rr))
        if difl < 0:
            g = g[:maxl]
        q.append(g)
    return q


def match_cylce(p, n):
    '''append cylcing till have n items'''
    difference = n - len(p)
    for i in range(difference):
        p.append(p[i % len(p)])


def expand_pols_numpy(p, len_max):
    '''to fit variable sided polygons in one array (cycling)'''
    np_match_cycle = np.vectorize(match_cylce)
    np_match_cycle(p, len_max)
    new_pols = np.zeros((len(p), len_max), dtype=np.int32)
    for i in range(len(p)):
        new_pols[i, :] = p[i]
    return new_pols


def _lite_pair_rows(verts, radii, mass, collision, attraction, decay,
                    use_collide, use_attract, use_grow, start, end, result, touch):
    """Independent directed rows, with all radii/masses frozen until Fit."""
    n = len(verts)
    for i in range(start,end):
        fx = fy = fz = 0.0
        touching = False
        for j in range(n):
            if i == j:
                continue
            x = verts[i,0]-verts[j,0]
            y = verts[i,1]-verts[j,1]
            z = verts[i,2]-verts[j,2]
            distance = np.sqrt(x*x+y*y+z*z)
            sum_rad = radii[i]+radii[j]
            if sum_rad > distance:
                touching = True
                if not use_collide:
                    if use_grow and not use_attract:
                        break
                    continue
                corrected = np.minimum(1e4,np.maximum(1e-6,distance))
                penetration = distance-sum_rad
                strength = collision[0 if len(collision)==1 else j]
                fx += -(x/corrected)*penetration*strength
                fy += -(y/corrected)*penetration*strength
                fz += -(z/corrected)*penetration*strength
            elif use_attract:
                corrected = np.minimum(1e4,np.maximum(1e-6,distance))
                power = corrected**decay
                product = mass[i]*mass[j]
                strength = attraction[0 if len(attraction)==1 else j]
                fx += -((x/corrected)/power*product)*strength
                fy += -((y/corrected)/power*product)*strength
                fz += -((z/corrected)/power*product)*strength
        touch[i] = touching
        result[i,0] = fx
        result[i,1] = fy
        result[i,2] = fz


_lite_pair_rows_jit = _lite_pair_parallel = None
if numba is not None and not numba.config.DISABLE_JIT:
    _lite_pair_rows_jit = numba.njit(cache=True,boundscheck=True,error_model="numpy")(_lite_pair_rows)

    @numba.njit(cache=True,parallel=True,boundscheck=True,error_model="numpy")
    def _lite_pair_parallel(verts,radii,mass,collision,attraction,decay,
                            use_collide,use_attract,use_grow,result,touch):
        block_size=32
        for block in numba.prange((len(verts)+block_size-1)//block_size):
            start=block*block_size
            _lite_pair_rows_jit(verts,radii,mass,collision,attraction,decay,
                use_collide,use_attract,use_grow,start,min(start+block_size,len(verts)),result,touch)

HAS_NUMBA_LITE = _lite_pair_rows_jit is not None


def _lite_spatial_contacts(verts, radii, collision, use_collide, use_grow,
                           cached_tree, cached_order, cached_base):
    """Stream spatial candidates per particle; never allocate a pair table."""
    n = len(verts)
    bounds = np.empty((n,6),dtype=np.float64)
    for i in range(n):
        for axis in range(3):
            x = verts[i,axis]
            # Conservative rounding at box boundaries; exact distance below.
            pad = 8*np.finfo(np.float64).eps*(abs(x)+radii[i])
            bounds[i,axis] = x-radii[i]-pad
            bounds[i,axis+3] = x+radii[i]+pad
    tree,order,base = _prepare_contact_bvh(bounds,True,cached_tree,cached_order,cached_base)
    result = np.zeros((n,3),dtype=np.float64)
    touch = np.zeros(n,dtype=np.bool_)
    stack = np.empty(64,dtype=np.int64)
    candidates = np.empty(n,dtype=np.int64)
    for i in range(n):
        px,py,pz = verts[i,0],verts[i,1],verts[i,2]
        count = (_query_contact_bvh(tree,order,base,px,py,pz,radii[i],stack,candidates)
                 if base else n)
        for k in range(count):
            j = candidates[k] if base else k
            if i == j:
                continue
            x,y,z = px-verts[j,0],py-verts[j,1],pz-verts[j,2]
            distance = np.sqrt(x*x+y*y+z*z)
            sum_rad = radii[i]+radii[j]
            if sum_rad <= distance:
                continue
            touch[i] = True
            if not use_collide:
                if use_grow:
                    break
                continue
            corrected = np.minimum(1e4,np.maximum(1e-6,distance))
            penetration = distance-sum_rad
            strength = collision[0 if len(collision)==1 else j]
            result[i,0] += -(x/corrected)*penetration*strength
            result[i,1] += -(y/corrected)*penetration*strength
            result[i,2] += -(z/corrected)*penetration*strength
    return result,touch,tree,order,base


_lite_spatial_contacts_jit = None
if HAS_NUMBA_LITE:
    _lite_spatial_contacts_jit = numba.njit(cache=True,boundscheck=True,error_model="numpy")(_lite_spatial_contacts)


def _try_lite_spatial(ps,radii,collision,use_collide,use_grow):
    """Return scratch forces and contact flags, or None for the dense loop."""
    n = ps.v_len
    if (_lite_spatial_contacts_jit is None or n < 512
            or getattr(ps,'_lite_spatial_failed',False)
            or not np.isfinite(ps.verts).all() or not np.isfinite(radii).all()
            or np.any(radii<0.) or np.any((radii>0.) & (radii<1e-150))
            or np.max(np.abs(ps.verts))>1e150
            or np.max(radii)>1e150):
        return None
    # A very compact cloud tends to benefit from the existing direct loop.
    if np.max(np.ptp(ps.verts,axis=0)) <= 8*np.max(radii):
        return None
    if not hasattr(ps,'_lite_contact_bvh'):
        ps._lite_contact_bvh=ContactBVHCache()
    cache=ps._lite_contact_bvh
    try:
        result,touch,tree,order,base = _lite_spatial_contacts_jit(
            ps.verts,radii,collision,use_collide,use_grow,*cache.arguments())
    except numba.core.errors.NumbaError as error:
        ps._lite_spatial_failed=True
        warnings.warn(f"Pulga Lite spatial JIT failed; using direct loop: {error}",
                      RuntimeWarning,stacklevel=2)
        return None
    cache.update(tree,order,base)
    return result,touch


def self_react_accelerated(params):
    """JIT the normal float64 path; preserve blocked NumPy for other inputs."""
    ps, collision, initial_radii, gates, att_params, fit_params = params
    use_collide,use_attract,use_grow = gates
    n = ps.v_len
    radii = ps.rads if use_grow else initial_radii
    if use_attract:
        attract,decay,initial_mass = att_params
        mass = ps.mass if use_grow else initial_mass
        attract = attract.reshape(-1)
    else:
        attract,decay,mass = np.zeros(1),0.,np.ones(n)
    if (not HAS_NUMBA_LITE or getattr(ps,'_lite_jit_failed',False)
            or not n or ps.verts.shape!=(n,3) or ps.verts.dtype!=np.float64
            or ps.r.shape!=(n,3) or ps.r.dtype!=np.float64
            or radii.shape!=(n,) or mass.shape!=(n,)
            or collision.ndim!=1 or (use_collide and len(collision)!=1 and len(collision)<n)
            or (use_attract and len(attract)!=1 and len(attract)<n)
            or any(a.dtype.kind not in "bifu" or a.dtype.itemsize>8
                   for a in (radii,mass,collision,attract))):
        return self_react_blocked(params)
    spatial = None if use_attract else _try_lite_spatial(ps,radii,collision,use_collide,use_grow)
    if spatial is not None:
        result,touch = spatial
        ps.r += result
        if use_grow:
            _fit_touch_mask(ps,touch,fit_params)
            ps.mass = ps.density * np.power(ps.rads,3)
        return
    result = np.empty((n,3),dtype=np.float64)
    touch = np.empty(n,dtype=np.bool_)
    args=(ps.verts,radii,mass,collision,attract,decay,
          use_collide,use_attract,use_grow)
    try:
        threads = numba.get_num_threads()
        if 2 <= threads <= 8 and n >= max(256,64*threads):
            try:
                _lite_pair_parallel(*args,result,touch)
            except numba.core.errors.NumbaError:
                # A failed parallel compilation has no solver-state effects.
                _lite_pair_rows_jit(*args,0,n,result,touch)
        else:
            _lite_pair_rows_jit(*args,0,n,result,touch)
    except numba.core.errors.NumbaError as error:
        # Only scratch arrays have been written, never solver state.
        ps._lite_jit_failed=True
        warnings.warn(f"Pulga Lite JIT failed; using NumPy: {error}",
                      RuntimeWarning,stacklevel=2)
        return self_react_blocked(params)
    ps.r += result
    if use_grow:
        _fit_touch_mask(ps,touch,fit_params)
        ps.mass = ps.density * np.power(ps.rads,3)


def self_react_blocked(params):
    """Compute the original directed force rows in bounded-size blocks.

    Each row retains vertex order (including a zero diagonal), just as the
    dense result.sum(axis=1) did. No persistent pair indices or pair matrices
    are needed. Forces are evaluated before Fit changes masses and radii.
    """
    ps, collision, initial_radii, gates, att_params, fit_params = params
    use_collide, use_attract, use_grow = gates
    radii = ps.rads if use_grow else initial_radii
    n = ps.v_len
    if not n:
        return
    touch = np.zeros(n, dtype=bool)
    # Keep at most roughly 65536 pair slots, except for one unavoidable row.
    rows = max(1, min(64, 65536 // n))
    if use_attract:
        attract, decay, initial_mass = att_params
        mass = ps.mass if use_grow else initial_mass
        attract = attract.reshape(-1)
    for start in range(0,n,rows):
        end = min(start+rows,n)
        ids = np.arange(start,end)
        diagonal = (np.arange(end-start),ids)
        dif = ps.verts[start:end,None,:] - ps.verts[None,:,:]
        dist = np.linalg.norm(dif,axis=2)
        sum_rad = radii[start:end,None]+radii[None,:]
        colliding = sum_rad > dist
        colliding[diagonal] = False
        if use_grow:
            touch[start:end] = np.any(colliding,axis=1)
        if not (use_collide or use_attract):
            continue
        corrected = np.clip(dist,1e-6,1e4)
        normal = dif / corrected[:,:,None]
        result = np.zeros((end-start,n,3),dtype=np.float64)
        if use_collide:
            row,col = np.nonzero(colliding)
            strength = collision[0] if len(collision)==1 else collision[col,None]
            result[row,col] = -normal[row,col] * (dist[row,col]-sum_rad[row,col])[:,None] * strength
        if use_attract:
            active = ~colliding
            active[diagonal] = False
            row,col = np.nonzero(active)
            strength = attract[0] if len(attract)==1 else attract[col,None]
            direction = normal[row,col] / np.power(corrected[row,col],decay)[:,None]
            direction = direction * (mass[ids[row]]*mass[col])[:,None]
            result[row,col] = -direction * strength
        ps.r[start:end] += result.sum(axis=1)
    if use_grow:
        _fit_touch_mask(ps,touch,fit_params)
        ps.mass = ps.density * np.power(ps.rads,3)


def _fit_touch_mask(ps, touch, fit_params):
    grow,min_rad,max_rad = fit_params
    free = ~touch
    grow_un,grow_tou = (grow[free],grow[touch]) if len(grow)>1 else (grow,grow)
    ps.rads[free] += grow_un*0.1
    ps.rads[touch] -= grow_tou*0.1
    ps.rads = np.clip(ps.rads,min_rad,max_rad)


def self_react(params):
    '''behaviors between particles: collide, attract and fit'''
    ps, collision, sum_rad, gates, att_params, fit_params = params
    use_collide, use_attract, use_grow = gates
    indexes = ps.params['indexes']
    if use_grow:
        sum_rad = ps.rads[indexes[:, 0]] + ps.rads[indexes[:, 1]]
        if use_attract:
            att_params[2] = ps.mass[indexes[:, 0]] * ps.mass[indexes[:, 1]]
    dif_v = ps.verts[indexes[:, 0], :] - ps.verts[indexes[:, 1], :]
    dist = np.linalg.norm(dif_v, axis=1)
    mask = sum_rad > dist

    index_inter = indexes[mask]
    some_collisions = use_collide and len(index_inter) > 0
    some_attractions = use_attract and(len(index_inter) < len(indexes))

    if some_collisions or some_attractions:
        result = np.zeros((ps.v_len, ps.v_len, 3), dtype=np.float64)
        dist_cor = np.clip(dist, 1e-6, 1e4)
        normal_v = dif_v/dist_cor[:, np.newaxis]

        if some_collisions:
            self_collision_force(result, dist, sum_rad, index_inter, mask, normal_v, collision)
        if some_attractions:
            antimask = np.invert(mask)
            attract_force(result, dist_cor, antimask, indexes, normal_v, att_params)

        ps.r += np.sum(result, axis=1)

    if use_grow:
        fit_force(ps, index_inter, fit_params)
        ps.mass = ps.density * np.power(ps.rads, 3)


def self_collision_force(result, dist, sum_rad, index_inter, mask, normal_v, self_collision):
    '''apply collision forces between particles'''

    id0 = index_inter[:, 0]
    id1 = index_inter[:, 1]

    le = dist[mask, np.newaxis] - sum_rad[mask, np.newaxis]
    no = normal_v[mask]
    variable_coll = len(self_collision) > 1
    sf = self_collision[:, np.newaxis]
    len0, len1 = [sf[id1], sf[id0]] if variable_coll else [sf, sf]

    result[id0, id1, :] = -no * le * len0
    result[id1, id0, :] = no * le * len1


def attract_force(result, dist, mask, index, norm_v, att_params):
    '''apply attractions between particles'''
    attract, att_decay, mass_product = att_params

    dist2 = np.power(dist, att_decay)[mask, np.newaxis]
    index_non_inter = index[mask]
    id0 = index_non_inter[:, 0]
    id1 = index_non_inter[:, 1]

    direction = norm_v[mask] / dist2 * mass_product[mask, np.newaxis]

    variable_att = len(attract) > 1

    att = attract
    len0, len1 = [att[id1], att[id0]] if variable_att else [att, att]

    result[id0, id1, :] = - direction * len0
    result[id1, id0, :] = direction * len1


def fit_force(ps, index_inter, fit_params):
    '''the untouched particles will grow, the ones that collide will shrink'''
    grow, min_rad, max_rad = fit_params
    touch = np.unique(index_inter)
    free = np.setdiff1d(np.arange(ps.v_len, dtype=np.intp), touch)
    v_grow = len(grow) > 1
    grow_un, grow_tou = [grow[free], grow[touch]] if v_grow else [grow, grow]
    ps.rads[free] += grow_un*0.1
    ps.rads[touch] -= grow_tou*0.1

    ps.rads = np.clip(ps.rads, min_rad, max_rad)


def self_react_setup(ps, dicti, forces_composite):
    '''prepare self reacting data'''
    local_func, local_gates, local_params = dicti
    collision, attract, att_decay, grow, min_rad, max_rad = local_params
    use_self_collision, use_attract, use_grow = local_gates

    np_collision = np.array(collision)
    use_self_collision = use_self_collision and np.any(np_collision > 0)
    np_attract = np.array(attract)[:, np.newaxis]
    use_attract = use_attract and np.any(np_attract != 0)
    np_grow = np.array(grow)
    use_grow = use_grow and np.any(np_grow != 0)

    use_self_react = (use_attract or use_self_collision or use_grow)

    if not use_self_react:
        return

    fit_params = fit_setup(use_grow, np_grow, min_rad, max_rad)
    gates = [use_self_collision, use_attract, use_grow]
    # The old NumPy implementation also accepted per-pair decay through
    # broadcasting; retain it for that unusual input instead of reinterpreting it.
    decay = np.asarray(att_decay)
    if not use_attract or (decay.ndim == 1 and decay.size == 1):
        att_params = [np_attract, decay[0], ps.mass.copy()] if use_attract else []
        params = [ps, np_collision, ps.rads.copy(), gates, att_params, fit_params]
        forces_composite[0].append(self_react_accelerated if ps.use_numba and HAS_NUMBA_LITE
                                   else self_react_blocked)
    else:
        ps.params['indexes'] = cross_indices3(ps.v_len)
        sum_rad = ps.rads[ps.params['indexes'][:, 0]] + ps.rads[ps.params['indexes'][:, 1]]
        att_params = att_setup(use_attract, ps, np_attract, att_decay)
        params = [ps, np_collision, sum_rad, gates, att_params, fit_params]
        forces_composite[0].append(local_func)
    forces_composite[1].append(params)


def att_setup(use_attract, ps, np_attract, attract_decay):
    '''Prepare self-attracting data'''
    if use_attract:
        np_att_decay = np.array(attract_decay)
        indexes = ps.params['indexes']
        mass_product = ps.mass[indexes[:, 0]] * ps.mass[indexes[:, 1]]
        att_params = [np_attract, np_att_decay, mass_product]
    else:
        att_params = []

    return att_params


def fit_setup(use_grow, np_grow, min_rad, max_rad):
    '''Prepare fitting data'''
    if use_grow:
        np_min_rad = np.array(min_rad)
        np_max_rad = np.array(max_rad)
        fit_params = [np_grow, np_min_rad, np_max_rad]
    else:
        fit_params = []

    return fit_params


def attractors_setup(ps, dicti, forces_composite):
    '''prepare attractors system and data'''
    local_func, use_attractors, local_params = dicti
    if use_attractors:
        attractors, att_force, att_clamp, att_decay_power = local_params
        np_attrac = np.array(attractors)
        np_attrac_f = np.array(att_force)
        np_attrac_clamp = np.array(att_clamp)
        np_attrac_decay_pow = np.array(att_decay_power)
        params = [np_attrac, np_attrac_f, np_attrac_clamp, np_attrac_decay_pow]

        forces_composite[0].append(local_func)
        forces_composite[1].append([ps] + numpy_match_long_repeat(params))


def attractors_force(params):
    '''apply attractors force (as planets)'''
    ps, np_attrac, np_attrac_f, np_attrac_clamp, decay = params
    v_attract = ps.verts[np.newaxis, :, :] - np_attrac[:, np.newaxis, :]
    dist_attract = np.linalg.norm(v_attract, axis=2)
    mask = dist_attract > np_attrac_clamp[:, np.newaxis]
    mask_true = np.invert(mask)
    dist_attract2 = np.power(dist_attract, decay[:, np.newaxis])
    dist_attract_cor = np.clip(dist_attract2[mask_true], 1e-2, 1e4)

    v_attract *= np_attrac_f[:, np.newaxis, np.newaxis]
    v_attract_normal = v_attract[mask_true] / dist_attract_cor[:, np.newaxis]

    v_attract[mask_true] = -v_attract_normal
    v_attract[mask, :] = 0

    r_attract = np.sum(v_attract, axis=0)
    ps.r += r_attract


def calc_rest_length(np_verts, np_springs):
    '''calculate edges length'''
    pairs_springs = np_verts[np_springs, :]
    vect_rest = (pairs_springs[:, 0, :] - pairs_springs[:, 1, :])
    dist_rest = np.linalg.norm(vect_rest, axis=1)
    return dist_rest


def _lite_springs_loop(verts, edges, rest, stiffness, result, contributions):
    for i in range(len(edges)):
        a,b = edges[i,0],edges[i,1]
        x,y,z = verts[a,0]-verts[b,0],verts[a,1]-verts[b,1],verts[a,2]-verts[b,2]
        length = np.sqrt(x*x+y*y+z*z)
        extension = length-rest[0 if len(rest)==1 else i]
        denominator = length if length != 0. else 1.
        k = stiffness[0 if len(stiffness)==1 else i]
        for axis in range(3):
            component = x if axis==0 else y if axis==1 else z
            value = (component/denominator)*extension*k
            result[a,axis] -= value
            contributions[i,axis] = value
    for i in range(len(edges)):
        for axis in range(3):
            result[edges[i,1],axis] += contributions[i,axis]


def _lite_drag_loop(velocity, magnitude, surface, radii, use_grow, result):
    for i in range(len(velocity)):
        x,y,z = velocity[i,0],velocity[i,1],velocity[i,2]
        speed = np.sqrt(x*x+y*y+z*z)
        if speed == 0.:
            speed = 1.
        strength = magnitude[0 if len(magnitude)==1 else i]
        area = radii[i]**2 if use_grow else surface[i]
        for axis in range(3):
            result[i,axis] += (-velocity[i,axis]/speed)*strength*speed*area


def _lite_integrate_loop(verts, velocity, result, mass, limit, use_limit):
    for i in range(len(verts)):
        x = velocity[i,0]+result[i,0]/mass[i]
        y = velocity[i,1]+result[i,1]/mass[i]
        z = velocity[i,2]+result[i,2]/mass[i]
        if use_limit:
            speed = np.sqrt(x*x+y*y+z*z)
            if speed > limit:
                x,y,z = x/speed*limit,y/speed*limit,z/speed*limit
        velocity[i,0],velocity[i,1],velocity[i,2] = x,y,z
        verts[i,0]+=x
        verts[i,1]+=y
        verts[i,2]+=z
        result[i,0]=result[i,1]=result[i,2]=0.


# Avoid dispatch overhead for small systems; conservative crossovers from CI.
_LITE_SPRING_MIN_EDGES = 1024
_LITE_PARTICLE_MIN_COUNT = 2048

_lite_springs_jit = _lite_drag_jit = _lite_integrate_jit = None
if HAS_NUMBA_LITE:
    _lite_springs_jit = numba.njit(cache=True,boundscheck=True,error_model="numpy")(_lite_springs_loop)
    _lite_drag_jit = numba.njit(cache=True,boundscheck=True,error_model="numpy")(_lite_drag_loop)
    _lite_integrate_jit = numba.njit(cache=True,boundscheck=True,error_model="numpy")(_lite_integrate_loop)


def _lite_kernel_ready(ps, name, kernel, args):
    # Compile before mutating state; a runtime failure is not retried.
    if not ps.use_numba or kernel is None or name in ps._local_jit_failed:
        return False
    signature = tuple(numba.typeof(arg) for arg in args)
    if signature not in kernel.signatures:
        try:
            kernel.compile(signature)
        except numba.core.errors.NumbaError as error:
            ps._local_jit_failed.add(name)
            warnings.warn(f"Pulga Lite {name} JIT failed; using NumPy: {error}",
                          RuntimeWarning,stacklevel=2)
            return False
    return True


def _lite_float64_vectors(ps, *arrays):
    return all(a.shape==(ps.v_len,3) and a.dtype==np.float64 for a in arrays)


def _lite_real_vector(value, count):
    return (value.ndim==1 and value.size in (1,count)
            and value.dtype.kind in "bifu" and value.dtype.itemsize<=8
            and (value.dtype.kind!="f" or value.dtype.itemsize in (4,8)))


def spring_setup(ps, dicti, forces_composite):
    '''prepare spring system and data'''
    local_func, local_gates, local_params = dicti
    use_springs, use_fix_len = local_gates
    if use_springs:
        springs, fixed_len, spring_k = local_params
        spring_k = np.array(spring_k)
        if np.any(spring_k != 0):
            springs = np.array(springs)

            if use_fix_len or fixed_len[0] > 0:
                dist_rest = fixed_len
            else:
                dist_rest = calc_rest_length(ps.verts, springs)
            spring_params = [ps, springs, dist_rest, spring_k]
            forces_composite[0].append(local_func)
            forces_composite[1].append(spring_params)


def spring_force(spring_params):
    '''apply spring forces related to edges resistance'''
    ps, np_springs, dist_rest, spring_k = spring_params

    if (ps.use_numba and _lite_springs_jit is not None
            and len(np_springs) >= _LITE_SPRING_MIN_EDGES
            and _lite_float64_vectors(ps,ps.verts,ps.r)
            and np_springs.ndim==2 and np_springs.shape[1]==2
            and np_springs.dtype.kind in "iu"):
        rest=np.asarray(dist_rest)
        if (_lite_real_vector(rest,len(np_springs))
                and _lite_real_vector(spring_k,len(np_springs))):
            result=np.zeros_like(ps.r)
            contributions=np.empty((len(np_springs),3),dtype=np.float64)
            args=(ps.verts,np_springs,rest,spring_k,result,contributions)
            if _lite_kernel_ready(ps,'springs',_lite_springs_jit,args):
                _lite_springs_jit(*args)
                ps.r+=result
                return

    pairs = ps.verts[np_springs, :]
    dif_v = pairs[:, 0, :] - pairs[:, 1, :]
    dist = np.linalg.norm(dif_v, axis=1)
    dif_l = dist - dist_rest
    dist[dist == 0] = 1
    normal_v = dif_v / dist[:, np.newaxis]
    x = dif_l[:, np.newaxis]
    k = spring_k[:, np.newaxis]

    result = np.zeros((ps.v_len, 3), dtype=np.float64)
    np.add.at(result, np_springs[:, 0], -normal_v * x * k)
    np.add.at(result, np_springs[:, 1], normal_v * x * k)

    ps.r += result


def inflate_setup(ps, dicti, forces_composite):
    '''Prepare pressure force using the same kernels as modular Inflate.'''
    local_func, use_inflate, local_params = dicti
    if not use_inflate:
        return
    pols, inflate = local_params
    if not len(pols):
        return
    # Reuse the tested polygon representation and dispatch rather than
    # duplicating the serial/parallel kernels in Lite. A private scratch
    # resultant preserves Lite's historical separate-force summation.
    from types import SimpleNamespace
    from sverchok.utils.pulga_physics_modular_core import SvInflateForce
    if any(np.asarray(p).ndim!=1 or np.asarray(p).dtype.kind not in "iu" for p in pols):
        raise IndexError("Inflate Force requires integer polygon indices")
    force=SvInflateForce(pols,inflate,use_numba=ps.use_numba and len(pols)>=256)
    state=SimpleNamespace(verts=ps.verts,v_len=ps.v_len,
                          force_resultant=np.zeros((ps.v_len,3),dtype=np.float64))
    force.setup(state)
    forces_composite[0].append(local_func)
    forces_composite[1].append([ps,force,state])


def pols_normals(pol_v, mag):
    '''get actual polygons normal with controlled magnitude'''
    v1 = pol_v[:, 1, :] - pol_v[:, 0, :]
    v2 = pol_v[:, 2, :] - pol_v[:, 0, :]
    pols_normal = np.cross(v1, v2)
    pols_normal_d = np.linalg.norm(pols_normal, axis=1)
    return pols_normal / pols_normal_d[:, np.newaxis] * mag


def inflate_force(inflate_params):
    '''apply force based on normals'''
    if len(inflate_params)==3:
        ps,force,state=inflate_params
        state.verts=ps.verts
        state.force_resultant.fill(0.)
        force.add(state)
        ps.r+=state.force_resultant
        return
    # Retain the old prepared-parameter route for callers of this utility.
    ps, np_pols, pol_side_max, pols_sides, inflate, p_regular = inflate_params

    pol_v = ps.verts[np_pols, :]
    pols_normal = pols_normals(pol_v, inflate)
    result = np.zeros((ps.v_len, 3), dtype=np.float64)

    if p_regular:
        p_area = calc_area(pol_side_max, pol_v, pols_normal)[:, np.newaxis]
        for i in range(pol_side_max):
            np.add.at(result, np_pols[:, i], pols_normal * p_area)

    else:
        p_area = calc_area_var_sides(pol_side_max, pols_sides, pol_v, pols_normal)[:, np.newaxis]
        for i in range(pol_side_max):
            mask = pols_sides > i
            np.add.at(result, np_pols[mask, i], pols_normal[mask] * p_area[mask])

    ps.r += result


def calc_area(pol_side_max, pol_v, pols_normal):
    '''calculate polygons area (equal sided polygons)'''
    prod = np.zeros((pol_side_max, len(pols_normal), 3), dtype=np.float32)
    for i in range(pol_side_max):
        prod[i, :, :] = np.cross(pol_v[:, i, :], pol_v[:, (i + 1) % pol_side_max, :])
    tot = np.sum(prod, axis=0)
    return abs(np.sum(tot * pols_normal, axis=1) / 2)


def calc_area_var_sides(pol_side_max, pols_sides, pol_v, pols_normal):
    '''calculate polygons area (variable sided polygons)'''
    prod = np.zeros((pol_side_max, len(pols_sides), 3), dtype=np.float32)
    for i in range(pol_side_max):
        mask = pols_sides > i
        prod[i, mask, :] = np.cross(pol_v[mask, i, :], pol_v[mask, (i + 1) % pol_side_max, :])

    tot = np.sum(prod, axis=0)
    return abs(np.sum(tot * pols_normal, axis=1) / 2)


def drag_setup(ps, dicti, forces_composite):
    '''prepare drag data'''
    local_func, local_gates, local_params = dicti
    use_drag, use_grow = local_gates
    if use_drag:
        drag_force = local_params
        np_drag_force = np.array(drag_force)[:, np.newaxis]
        use_drag = np.any(np_drag_force > 0)
        if use_drag:
            surf = np.power(ps.rads, 2)
            drag_params = [ps, use_grow, np_drag_force, surf]
            forces_composite[0].append(local_func)
            forces_composite[1].append(drag_params)


def drag_force_apply(params):
    '''apply drag force (resistance from environment)'''
    ps, use_grow, drag_mag, surf = params
    if (ps.use_numba and _lite_drag_jit is not None
            and ps.v_len >= _LITE_PARTICLE_MIN_COUNT
            and _lite_float64_vectors(ps,ps.vel,ps.r)
            and ps.r.flags.writeable and not np.may_share_memory(ps.vel,ps.r)
            and drag_mag.ndim==2 and drag_mag.shape[1]==1
            and _lite_real_vector(drag_mag[:,0],ps.v_len)
            and surf.shape==(ps.v_len,) and ps.rads.shape==(ps.v_len,)
            and surf.dtype==ps.rads.dtype==np.float64
            and not np.may_share_memory(ps.r,surf)
            and not np.may_share_memory(ps.r,ps.rads)
            and not np.may_share_memory(ps.r,drag_mag)):
        args=(ps.vel,drag_mag[:,0],surf,ps.rads,use_grow,ps.r)
        if _lite_kernel_ready(ps,'drag',_lite_drag_jit,args):
            _lite_drag_jit(*args)
            return
    vel_mag = np.linalg.norm(ps.vel, axis=1)
    vel_mag_zero = vel_mag == 0
    vel_mag[vel_mag_zero] = 1
    # squaring the speed is more accurate but harder to control
    # vel_mag2 = vel_mag * vel_mag
    vel_mag2 = vel_mag
    vel_norm = ps.vel/vel_mag[:, np.newaxis]
    if use_grow:
        surf = np.power(ps.rads, 2)
    drag = -vel_norm * drag_mag * vel_mag2[:, np.newaxis] * surf[:, np.newaxis]

    ps.r += drag


def random_setup(ps, dicti, forces_composite):
    '''initialize random force'''
    local_func, local_gate, local_params = dicti
    if local_gate:
        random_seed, random_force, random_variation = local_params
        np_random_force = np.array(random_force)
        if any(np_random_force != 0):
            np_random_variation = np.array(random_variation)
            random_force = np_random_force[:, np.newaxis]
            random_variation = np_random_variation[:, np.newaxis]
            random_variate = any(random_variation != 0)
            np.random.seed(random_seed[0])
            ps.random_v = random_force * np.random.random((ps.v_len, 3)) - random_force / 2
            random_params = [ps, random_force, random_variate, random_variation]
            forces_composite[0].append(local_func)
            forces_composite[1].append(random_params)


def random_force_apply(params):
    '''apply random vectors and change it'''
    ps, random_force, random_variate, random_variation = params
    if random_variate:
        random_var = 2 * random_force * np.random.random((ps.v_len, 3)) - random_force
        ps.random_v = ps.random_v * (1 - random_variation) + random_var * random_variation
    ps.r += ps.random_v


def baricentric_mask(p_triang, edges, np_pol_v, coll_normals, ed_id, rad_axis):
    '''helper function to mask which points are inside the triangles'''
    edge = edges[:, ed_id, :]
    v0 = np_pol_v[:, ed_id, :]
    vp0 = p_triang - v0[:, np.newaxis, :]
    cross = np.cross(edge[:, np.newaxis, :], vp0)
    return np.sum(coll_normals * cross, axis=2) > -rad_axis


def collisions_setup(ps, dicti, limits_composite):
    '''prepare collision data'''
    local_func, use_collide, local_params = dicti
    if use_collide:
        obstacles, obstacles_pols, obstacles_bounce = local_params

        np_collide_v = np.array(obstacles)
        np_collide_pol = np.array(obstacles_pols, dtype=np.int16)
        np_pol_v = np_collide_v[np_collide_pol]
        collide_v1 = np_pol_v[:, 1, :] - np_pol_v[:, 0, :]
        collide_v2 = np_pol_v[:, 2, :] - np_pol_v[:, 0, :]
        edges = np.zeros(np_pol_v.shape, dtype=np.float32)
        edges[:, 0, :] = collide_v1
        edges[:, 1, :] = np_pol_v[:, 2, :] - np_pol_v[:, 1, :]
        edges[:, 2, :] = np_pol_v[:, 0, :] - np_pol_v[:, 2, :]

        coll_norm = collide_normals_get(collide_v1, collide_v2)
        coll_p_co = np_pol_v[:, 0, :]
        bounce = np.array(obstacles_bounce)
        collide_params = [ps, coll_p_co, coll_norm, np_pol_v, bounce, edges]
        limits_composite[0].append(local_func)
        limits_composite[1].append(collide_params)


def collide_normals_get(collide_v1, collide_v2):
    '''get normalized normals'''
    collide_normals = np.cross(collide_v1, collide_v2)
    collide_normals_d = np.linalg.norm(collide_normals, axis=1)
    return collide_normals / collide_normals_d[:, np.newaxis]


def b_box_coll_filter(np_pol_v, verts, rad):
    '''filter intersections by checking bounding box overlap'''
    verts_x = verts[np.newaxis, :, :]
    rads_x = rad[np.newaxis, :, np.newaxis]
    keep = np.amin(np_pol_v, axis=1)[:, np.newaxis, :] < verts_x + rads_x
    keep2 = np.amax(np_pol_v, axis=1)[:, np.newaxis, :] > verts_x - rads_x
    keep3 = np.any(keep*keep2, axis=0)
    keep = np.any(keep*keep2, axis=1)
    verts_m = np.all(keep3, axis=1)
    pols_m = np.all(keep, axis=1)

    return pols_m, verts_m


def collisions_apply(collide_params):
    '''apply collisions with obstacles'''
    ps, collide_p_co, collide_normals, pol_v, bounce, edges = collide_params

    pols_m, verts_m = b_box_coll_filter(pol_v, ps.verts, ps.rads)

    verts = ps.verts[verts_m]
    rads = ps.rads[verts_m]
    vels = ps.vel[verts_m]
    index = ps.index[verts_m]

    coll_norm = collide_normals[pols_m, np.newaxis, :]
    coll_dist = collision_dist(verts, collide_p_co[pols_m], coll_norm)
    coll_inter = np.absolute(coll_dist) - rads[np.newaxis, :]
    coll_mask = coll_inter < 0
    if not np.any(coll_mask):
        return

    coll_sign = 2*(coll_dist > 0) - 1
    mask_none = np.any(coll_mask, axis=0)

    p_triang = verts[mask_none] + coll_dist[:, mask_none, np.newaxis] * coll_norm
    rad_axis = rads[np.newaxis, mask_none]
    index = index[mask_none]
    coll_mask = coll_mask[:, mask_none]
    coll_inter = coll_inter[:, mask_none]
    coll_sign = coll_sign[:, mask_none]
    vels = vels[mask_none]

    wuv = pts_in_tris(p_triang, edges[pols_m], pol_v[pols_m], coll_norm, rad_axis, coll_mask)
    num_int = np.maximum(np.sum(wuv, axis=0), 1)[:, np.newaxis]

    displace = np.zeros((ps.v_len, 3), dtype=np.float32)
    velocity = np.zeros((ps.v_len, 3), dtype=np.float32)
    displace[index, :] = coll_displace(coll_norm, coll_inter, coll_sign, wuv, num_int)
    velocity[index, :] = coll_vel(coll_norm, vels, wuv, num_int)
    ps.verts += displace
    ps.vel += velocity * bounce


def collision_dist(verts, collide_p_co, coll_norm):
    '''get collision distance and normal'''
    vector_coll = verts[np.newaxis, :, :] - collide_p_co[:, np.newaxis, :]
    coll_dist = np.sum(vector_coll * coll_norm, axis=2)
    return coll_dist


def pts_in_tris(p_triang, edges, pol_v, coll_normals, rad_axis, coll_mask):
    '''calculate if points are inside the triangles'''
    w = baricentric_mask(p_triang, edges, pol_v, coll_normals, 0, rad_axis)
    u = baricentric_mask(p_triang, edges, pol_v, coll_normals, 1, rad_axis)
    v = baricentric_mask(p_triang, edges, pol_v, coll_normals, 2, rad_axis)
    return w * u * v * coll_mask


def coll_displace(coll_normals, coll_inter, coll_sign, wuv, num_int):
    '''calculate resultant collision displacement'''
    rr = wuv[:, :, np.newaxis] * coll_normals * coll_inter[:, :, np.newaxis]*-coll_sign[:, :, np.newaxis]
    return np.sum(rr, axis=0) / num_int


def coll_vel(coll_normals, vels, wuv, num_int):
    '''calculate resultant collision speed'''
    new_vel_mag = np.sum(coll_normals * vels[np.newaxis, :, :], axis=-1)
    new_vel = new_vel_mag[:, :, np.newaxis] * coll_normals * wuv[:, :, np.newaxis]
    return np.sum(new_vel, axis=0)*-2 / num_int


def b_box_setup(ps, dicti, limits_composite):
    '''prepare b_box data'''
    local_func, use_b_box, b_box = dicti
    if use_b_box:
        np_bbox = np.array(b_box)
        bbox_max = np.amax(np_bbox, axis=0)
        bbox_min = np.amin(np_bbox, axis=0)
        b_box_params = [ps, bbox_min, bbox_max]
        limits_composite[0].append(local_func)
        limits_composite[1].append(b_box_params)


def b_box_apply(b_box_params):
    '''apply hard limit to verts'''
    ps, bbox_min, bbox_max = b_box_params
    ps.verts = np.clip(ps.verts, bbox_min + ps.rads[:, np.newaxis], bbox_max - ps.rads[:, np.newaxis])


def world_forces_setup(ps, dicti, forces_composite):
    '''prepare world forces data'''
    local_func, gates, params = dicti
    use_world_f, size_change = gates
    world_forces, wind = params
    if use_world_f:
        np_world_f = np.array(world_forces)
        np_wind = np.array(wind)
        if len(world_forces) > 1:
            np_world_f = numpy_fit_long_repeat([np_world_f], ps.v_len)[0]
        if not size_change:
            np_world_f = np_world_f * ps.mass[:, np.newaxis]
            func = local_func[0]
        else:
            func = local_func[1]
        if len(np_wind)> 1:
            np_wind = numpy_fit_long_repeat([np_wind], ps.v_len)[0]

        ps.params['gravity'] = np_world_f
        ps.params['wind'] = np_wind
        forces_composite[0].append(func)
        forces_composite[1].append(ps)


def world_forces_apply(ps):
    '''apply constant forces'''
    ps.r += ps.params['gravity'] + ps.params['wind']


def world_forces_apply_var(ps):
    '''apply constant forces'''

    ps.r += ps.params['gravity']  * ps.mass[:, np.newaxis] + ps.params['wind']


def pins_setup(ps, dicti, forces_composite):
    '''prepare pins data'''

    ps.pins_init(dicti, forces_composite)


def pins_apply(ps):
    '''apply pin mask'''
    ps.apply_pins()


def apply_forces_setup(ps, dicti, forces_composite):
    '''prepare applying all forces process'''
    local_func, _, _ = dicti
    forces_composite[0].append(local_func)
    forces_composite[1].append(ps)


def apply_all_forces(ps):
    '''applying forces and resetting resultant'''
    ps.apply_forces()


def limit_speed(np_vel, max_vel):
    ''''constrain speed magniture'''
    vel_mag = np.linalg.norm(np_vel, axis=1)
    vel_exceded = vel_mag > max_vel
    np_vel[vel_exceded] = np_vel[vel_exceded] / vel_mag[vel_exceded, np.newaxis] * max_vel

FORCE_CHAIN = ["self_react", "Springs", "drag", "inflate", "random", "attractors", "world_f", "Pins", "apply_f", "b_box", "Obstacles"]

class PulgaSystem():
    '''Store states'''
    verts, rads, vel, density = [[], [], [], []]
    v_len = []
    params = {}
    def __init__(self, init_params, use_numba=True):
        self.params = {}
        self.use_numba = use_numba
        self._lite_jit_failed = False
        self._local_jit_failed = set()
        self.main_setup(init_params)
        self.mass = self.density * np.power(self.rads, 3)
        self.random_v = []
        self.r = np.zeros((self.v_len, 3), dtype=np.float64)
        self.index = np.arange(self.v_len)

    def main_setup(self, local_params):
        '''prepare main data'''
        p = self.params
        initial_pos, rads_in, initial_vel, max_vel, density = local_params
        self.verts = np.array(initial_pos)
        self.rads = np.array(rads_in, dtype=np.float64)
        self.vel = np.array(initial_vel, dtype=np.float64)
        self.v_len = len(self.verts)
        p['max_vel'] = np.array(max_vel)
        self.rads, self.vel = numpy_fit_long_repeat([self.rads, self.vel], self.v_len)

        if len(p['max_vel']) > 1:
            p['max_vel'] = numpy_fit_long_repeat([p['max_vel']], self.v_len)[0]

        self.density = np.array(density)
        if len(density) > 1:
            self.density = numpy_fit_long_repeat([self.density], self.v_len)[0]
        p["Pins Reactions"] = []

    def hard_update(self, cache, size_change, pins_gates):
        '''replace verts, rads and vel (in NumPy)'''
        verts, rads, vel, react = cache
        if len(verts) == self.v_len:
            if pins_gates[0] and pins_gates[1]:
                unpinned = self.params['unpinned']
                self.verts[unpinned] = verts[unpinned]
            else:
                self.verts = verts
            self.vel = vel
            if not size_change:
                self.rads = rads

    def hard_update_list(self, cache, size_change, pins_gates):
        '''replace verts, rads and velocity'''
        verts, rads, vel, react = cache
        if type(verts) == list:
            if len(verts) == self.v_len:
                if pins_gates[0] and pins_gates[1]:
                    unpinned = self.params['unpinned']
                    self.verts[unpinned] = np.array(verts)[unpinned]
                else:
                    self.verts = np.array(verts)
                if not size_change:
                    self.rads = np.array(rads)
                self.vel = np.array(vel)
        else:
            self.hard_update(cache, size_change, pins_gates)

    def apply_forces(self):
        '''resultant --> acceleration --> speed --> position'''
        max_vel = self.params['max_vel']
        if (self.use_numba and _lite_integrate_jit is not None
                and self.v_len >= _LITE_PARTICLE_MIN_COUNT
                and _lite_float64_vectors(self,self.verts,self.vel,self.r)
                and all(a.flags.writeable for a in (self.verts,self.vel,self.r))
                and self.mass.shape==(self.v_len,) and self.mass.dtype==np.float64
                and max_vel.shape==(1,) and _lite_real_vector(max_vel,1)
                and not any(np.may_share_memory(a,b) for a,b in
                            ((self.verts,self.vel),(self.verts,self.r),(self.vel,self.r),
                             (self.verts,self.mass),(self.vel,self.mass),(self.r,self.mass)))):
            args=(self.verts,self.vel,self.r,self.mass,float(max_vel[0]),bool(np.any(max_vel)))
            if _lite_kernel_ready(self,'integration',_lite_integrate_jit,args):
                _lite_integrate_jit(*args)
                return
        acc = self.r / self.mass[:, np.newaxis]
        self.vel += acc

        if np.any(self.params['max_vel']) > 0:
            limit_speed(self.vel, self.params['max_vel'])

        self.verts += self.vel
        self.r[:] = 0

    def pins_init(self, dicti, forces_composite):
        local_func, local_gates, local_params = dicti
        pins, pins_goal_pos = local_params
        use_pins, use_pins_goal = local_gates
        
        if not use_pins:
            self.params["Pins Reactions"] = np.array([[]])
            return

        self.params['Pins'] = np.array(pins)

        if self.params['Pins'].dtype == np.int32:
            if len(self.params['Pins']) == len(self.verts):
                self.params['Pins'] = self.params['Pins'] == 1
                self.params['unpinned'] = np.invert(self.params['Pins'])
            else:
                self.params['unpinned'] = np.ones(len(self.verts), dtype=np.bool_)
                self.params['unpinned'][self.params['Pins']] = False

        self.vel[self.params['Pins'], :] = 0

        if use_pins_goal:
            self.verts[self.params['Pins'], :] = np.array(pins_goal_pos)
        forces_composite[0].append(local_func)
        forces_composite[1].append(self)
        return


    def apply_pins(self):
        '''cancel forces on pins'''
        self.params["Pins Reactions"] = -self.r[self.params["Pins"]]
        self.r[self.params["Pins"], :] = 0


FUNC_DICT = {
    "self_react": self_react,
    "Springs":    spring_force,
    "drag":       drag_force_apply,
    "inflate":    inflate_force,
    "random":     random_force_apply,
    "attractors": attractors_force,
    "world_f":    (world_forces_apply, world_forces_apply_var),
    "Pins":       PulgaSystem.apply_pins,
    "apply_f":    PulgaSystem.apply_forces,
    "b_box":      b_box_apply,
    "Obstacles":  collisions_apply

    }
INIT_FUNC_DICT = {
    "self_react": self_react_setup,
    "Springs":    spring_setup,
    "drag":       drag_setup,
    "inflate":    inflate_setup,
    "random":     random_setup,
    "attractors": attractors_setup,
    "world_f":    world_forces_setup,
    "Pins":       pins_setup,
    "apply_f":    apply_forces_setup,
    "b_box":      b_box_setup,
    "Obstacles":  collisions_setup

    }


PARAMS_GROUPS = {
    "main":    ("Initial_Pos", "rads_in", 'Initial Velocity', "max_vel", "Density"),
    "Springs": ("Springs", "fixed_len", "spring_k" ),
    "Pins": ("Pins", "Pins Goal Position"),
    "self_react": ("self_collision",  "self_attract", "attract_decay", "grow", "min_rad", "max_rad"),
    "inflate": ("Pols", "inflate"),
    "drag": ("drag_force"),
    "attractors": ("Attractors", "att_force", "att_clamp", "att_decay_power"),
    "random": ("random_seed", "random_force", "random_variation"),
    "world_f": ("Gravity", "Wind"),
    "b_box": ("Bounding Box"),
    "Obstacles": ("Obstacles", "Obstacles_pols", "obstacles_bounce"),

}
def fill_params_dict(p_dict, parameters, par):
    '''redistribute parameters'''
    for x in PARAMS_GROUPS:
        if type(PARAMS_GROUPS[x]) == tuple:
            p_dict[x] = [par[p] for p in PARAMS_GROUPS[x] ]
        else:
            p_dict[x] = par[PARAMS_GROUPS[x]]


    p_dict["apply_f"] = True


def local_dict(dictionaries, name):
    '''get all related to the name'''
    return [dictionaries[0][name], dictionaries[1][name], dictionaries[2][name]]


def pulga_system_init(params, parameters, gates, out_lists, cache):
    '''the main function of the engine'''

    dictionaries = [FUNC_DICT, gates, {}]
    fill_params_dict(dictionaries[2], parameters, params)
    force_map = []
    force_parameters = []
    forces_composite = [force_map, force_parameters]
    ps = PulgaSystem(dictionaries[2]["main"], use_numba=gates.get("use_numba",True))
    for force in FORCE_CHAIN:
        INIT_FUNC_DICT[force](ps, local_dict(dictionaries, force), forces_composite)

    iterations = parameters[1]
    iterations_max = max(iterations)
    iterations_rec = [i-1 for i in iterations]
    out_params = [iterations_rec, ps, dictionaries[1]["output"], out_lists]

    if dictionaries[1]["accumulate"]:
        if len(cache) > 0:
            ps.hard_update_list(cache, gates["self_react"][2], gates["Pins"])

    iterate(iterations_max, force_map, force_parameters, out_params)

    return ps.verts, ps.rads, ps.vel, ps.params["Pins Reactions"]


def iterate(iterations_max, force_map, force_parameters, out_params):
    ''' execute repeatedly the defined force map'''
    num_forces = len(force_map)
    for it in range(iterations_max):
        for i in range(num_forces):
            force_map[i](force_parameters[i])
        output_data(it, out_params)


def output_data(it, params):
    '''if is pertinent output the data'''
    iterations_rec, ps, gate, out_lists = params
    record_iteration = it in iterations_rec
    if record_iteration:
        data_out = prepare_output_data(ps, gate)
        record_data(data_out, out_lists)


def prepare_output_data(ps, gate):
    '''prepare data to output'''
    use_numpy_out = gate

    if use_numpy_out:
        return [ps.verts, ps.rads, ps.vel, ps.params["Pins Reactions"]]
    else:
        return [ps.verts.tolist(), ps.rads.tolist(), ps.vel.tolist(), ps.params["Pins Reactions"].tolist()]


def record_data(data_out, out_lists):
    '''save data to main list'''
    verts_out, rads_out, velocity_out, reactions_out = out_lists
    new_verts, new_rad, new_vel, new_react = data_out
    verts_out.append(new_verts)
    rads_out.append(new_rad)
    velocity_out.append(new_vel)
    reactions_out.append(new_react)
