# This file is part of project Sverchok. It's copyrighted by the contributors
# recorded in the version control history of the file, available from
# its original location https://github.com/nortikin/sverchok/commit/master
#
# SPDX-License-Identifier: GPL3
# License-Filename: LICENSE

from math import sqrt
from types import SimpleNamespace
from sverchok.utils.pulga_spatial_relations import SpatialPairQuery, VerletPairCache
from sverchok.utils.pulga_bounded_relations import BoundedRelations

_BOUNDED_RELATION_MIN_PARTICLES = 2048
_BOUNDED_RELATION_NUMPY_MIN_PARTICLES = 4096
import warnings

import numpy as np
from mathutils.bvhtree import BVHTree
from sverchok.utils.modules.vector_math_utils import angle_between, unit_vector
from sverchok.dependencies import FreeCAD
if FreeCAD is not None:
    import Part
    from  FreeCAD import Base
from sverchok.utils.surface.freecad import is_solid_face_surface
from sverchok.dependencies import numba, scipy
from sverchok.utils.sv_mesh_utils import polygons_to_edges_np


def _compile_numba(kernel, arguments):
    """Compile before calling a kernel which mutates particle state.

    Only compilation errors recover to NumPy. Runtime errors propagate; retrying
    after a kernel has started could apply some forces or steps twice.
    """
    try:
        kernel.compile(tuple(numba.typeof(value) for value in arguments))
    except numba.core.errors.NumbaError as error:
        warnings.warn(f"Pulga Numba compilation failed; using NumPy: {error}",
                      RuntimeWarning, stacklevel=2)
        return False
    return True

def _relation_geometry_loop(verts, pairs):
    """Gather differences and lengths in a single pass in input pair order."""
    delta=np.empty((len(pairs),3),dtype=np.float64)
    distance=np.empty(len(pairs),dtype=np.float64)
    for i in range(len(pairs)):
        a,b=pairs[i,0],pairs[i,1]
        x=verts[a,0]-verts[b,0]
        y=verts[a,1]-verts[b,1]
        z=verts[a,2]-verts[b,2]
        delta[i,0]=x
        delta[i,1]=y
        delta[i,2]=z
        distance[i]=sqrt(x*x+y*y+z*z)
    return delta,distance


_relation_geometry_numba=None
if numba is not None and not numba.config.DISABLE_JIT:
    _relation_geometry_numba=numba.njit(cache=True,boundscheck=True)(_relation_geometry_loop)


def _relation_geometry(ps,pairs):
    if (getattr(ps,'use_numba_integration',False)
            and _relation_geometry_numba is not None
            and not getattr(ps,'_relation_jit_failed',False)
            and len(pairs)>=2048 and ps.verts.dtype==np.float64
            and ps.verts.ndim==2 and ps.verts.shape[1]==3
            and pairs.ndim==2 and pairs.shape[1]==2 and pairs.dtype.kind in "iu"):
        try:
            return _relation_geometry_numba(ps.verts,pairs)
        except numba.core.errors.NumbaError as error:
            ps._relation_jit_failed=True
            warnings.warn(f"Pulga relation geometry JIT failed; using NumPy: {error}",
                          RuntimeWarning,stacklevel=2)
    delta=ps.verts[pairs[:,0],:]-ps.verts[pairs[:,1],:]
    return delta,np.linalg.norm(delta,axis=1)


def np_dot(u, v, axis=1):
    return np.sum(u * v, axis=axis)

def reflect(v1, mirror):

    dot2 = 2 * np.sum(mirror * v1, axis=1)
    return v1 - (dot2[:, np.newaxis] * mirror)

def _pair_index_dtype(n):
    return np.int16 if n <= np.iinfo(np.int16).max + 1 else np.int32


def cross_indices3(n):
    '''create crossed indices'''

    nu = np.sum(np.arange(n, dtype=np.int64))
    ind = np.zeros((nu, 2), dtype=_pair_index_dtype(n))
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


def calc_rest_length(np_verts, np_springs):
    '''calculate edges length'''
    pairs_springs = np_verts[np_springs, :]
    vect_rest = (pairs_springs[:, 0, :] - pairs_springs[:, 1, :])
    dist_rest = np.linalg.norm(vect_rest, axis=1)
    return dist_rest


def pols_normals(pol_v, mag):
    '''get actual polygons normal with controlled magnitude'''
    v1 = pol_v[:, 1, :] - pol_v[:, 0, :]
    v2 = pol_v[:, 2, :] - pol_v[:, 0, :]
    pols_normal = np.cross(v1, v2)
    pols_normal_d = np.linalg.norm(pols_normal, axis=1)
    return pols_normal / pols_normal_d[:, np.newaxis] * mag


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


def bvh_safe_check(verts, pols):
    len_v = len(verts)
    for p in pols:
        for c in p:
            if c > len_v:
                raise Exception(f"Index {c} should be less than vertices length ({len_v})")


def _accumulate_point_attractors(verts, points, strengths, cutoffs, decays, resultant):
    for i in range(len(verts)):
        sx = sy = sz = 0.0
        for j in range(len(points)):
            x = verts[i, 0] - points[j, 0]
            y = verts[i, 1] - points[j, 1]
            z = verts[i, 2] - points[j, 2]
            distance = sqrt(x*x + y*y + z*z)
            if distance > cutoffs[j] or distance == 0:
                continue
            denominator = min(1e4, max(1e-2, distance ** decays[j]))
            sx -= x * strengths[j] / denominator
            sy -= y * strengths[j] / denominator
            sz -= z * strengths[j] / denominator
        resultant[i, 0] += sx
        resultant[i, 1] += sy
        resultant[i, 2] += sz


_point_attractors_numba = None
if numba is not None and not numba.config.DISABLE_JIT:
    _point_attractors_numba = numba.njit(
        cache=True, boundscheck=True, error_model="numpy")(_accumulate_point_attractors)
HAS_NUMBA_ATTRACTORS = _point_attractors_numba is not None


class SvAttractorsForce():
    def __init__(self, location, strength, clamp, decay_power, use_numba=True):

        np_location = np.array(location)
        np_strength = np.array(strength)
        np_clamp = np.array(clamp)
        np_decay_pow = np.array(decay_power)
        params = numpy_match_long_repeat([np_location, np_strength, np_clamp, np_decay_pow])
        self.points = params[0]
        self.strength = params[1]
        self.use_attractors = np.any(params[1] != 0)
        self.clamp = params[2]
        self.decay = params[3]
        self.use_numba = use_numba



    def setup(self, ps):
        self._numba_ready = False
        self._numba_parameters = None
        if self.use_numba and HAS_NUMBA_ATTRACTORS:
            self._numba_parameters = tuple(np.ascontiguousarray(value, dtype=np.float64)
                for value in (self.points, self.strength, self.clamp, self.decay))


    def add(self, ps):
        if not self.use_attractors:
            return
        if (self._numba_parameters is not None and ps.verts.shape == (ps.v_len, 3)
                and ps.verts.dtype == np.float64 and ps.force_resultant.dtype == np.float64
                and ps.force_resultant.shape == ps.verts.shape
                and ps.force_resultant.flags.writeable):
            arguments = (ps.verts, *self._numba_parameters, ps.force_resultant)
            if not self._numba_ready:
                self._numba_ready = _compile_numba(_point_attractors_numba, arguments)
                if not self._numba_ready:
                    self._numba_parameters = None
            if self._numba_ready:
                _point_attractors_numba(*arguments)
                return
        v_attract = ps.verts[np.newaxis, :, :] - self.points[:, np.newaxis, :]
        dist_attract = np.linalg.norm(v_attract, axis=2)
        mask = dist_attract > self.clamp[:, np.newaxis]
        mask_true = np.invert(mask)
        dist_attract2 = np.power(np.where(dist_attract == 0, 1., dist_attract),
                                self.decay[:, np.newaxis])
        dist_attract_cor = np.clip(dist_attract2[mask_true], 1e-2, 1e4)

        v_attract *= self.strength[:, np.newaxis, np.newaxis]
        v_attract_normal = v_attract[mask_true] / dist_attract_cor[:, np.newaxis]

        v_attract[mask_true] = -v_attract_normal
        v_attract[mask, :] = 0

        r_attract = np.sum(v_attract, axis=0)
        ps.force_resultant += r_attract



def _accumulate_directed_attractors(verts, points, directions, strength,
                                   inflow, forward, cutoffs, decays, mode, resultant):
    # Each particle owns its output; no scatter or shared endpoint writes.
    for i in range(len(verts)):
        sx = sy = sz = 0.0
        for j in range(len(points)):
            nx, ny, nz = directions[j, 0], directions[j, 1], directions[j, 2]
            x = verts[i, 0] - points[j, 0]
            y = verts[i, 1] - points[j, 1]
            z = verts[i, 2] - points[j, 2]
            projection = x*nx + y*ny + z*nz
            if mode == 1:  # plane
                distance = abs(projection)
                if distance > cutoffs[j] or distance == 0.0:
                    continue
                denominator = np.minimum(1e4, np.maximum(1e-2, distance ** decays[j]))
                scale = -np.sign(projection) * strength[j] / denominator
                fx, fy, fz = nx*scale, ny*scale, nz*scale
            else:
                dx = points[j, 0] + projection*nx - verts[i, 0]
                dy = points[j, 1] + projection*ny - verts[i, 1]
                dz = points[j, 2] + projection*nz - verts[i, 2]
                distance = sqrt(dx*dx + dy*dy + dz*dz)
                if mode == 2:  # vortex: strict cutoff
                    if not distance < cutoffs[j]:
                        continue
                elif distance > cutoffs[j]:  # line: inclusive cutoff
                    continue
                denominator = np.minimum(1e4, np.maximum(1e-2, distance ** decays[j]))
                if mode == 0:
                    fx = dx * strength[j] / denominator
                    fy = dy * strength[j] / denominator
                    fz = dz * strength[j] / denominator
                else:
                    ux, uy, uz = dx/denominator, dy/denominator, dz/denominator
                    fx = (uy*nz-uz*ny)*strength[j] + nx*forward[j]/denominator + ux*inflow[j]
                    fy = (uz*nx-ux*nz)*strength[j] + ny*forward[j]/denominator + uy*inflow[j]
                    fz = (ux*ny-uy*nx)*strength[j] + nz*forward[j]/denominator + uz*inflow[j]
            sx += fx
            sy += fy
            sz += fz
        resultant[i, 0] += sx
        resultant[i, 1] += sy
        resultant[i, 2] += sz


_directed_attractors_numba = None
_directed_attractors_parallel = None
if numba is not None and not numba.config.DISABLE_JIT:
    _directed_attractors_numba = numba.njit(
        cache=True, boundscheck=True, error_model="numpy")(_accumulate_directed_attractors)

    @numba.njit(cache=True, parallel=True, boundscheck=True, error_model="numpy")
    def _directed_attractors_parallel(verts, points, directions, strength,
                                     inflow, forward, cutoffs, decays, mode, resultant):
        # Distinct dispatcher/cache; schedule contiguous independent blocks.
        block_size = 128
        for block in numba.prange((len(verts)+block_size-1)//block_size):
            start = block*block_size
            end = min(start+block_size, len(verts))
            _directed_attractors_numba(verts[start:end], points, directions,
                                      strength, inflow, forward, cutoffs, decays,
                                      mode, resultant[start:end])
HAS_NUMBA_DIRECTED_ATTRACTORS = _directed_attractors_numba is not None


class _DirectedAttractor:
    def _setup_directed(self, direction, strength, inflow, forward, mode):
        self._numba_ready = False
        self._parallel_ready = None
        self._numba_parameters = None
        if not self.use_numba or not HAS_NUMBA_DIRECTED_ATTRACTORS:
            return
        values = (self.points, direction, strength, inflow, forward, self.clamp, self.decay)
        count = len(self.points)
        if any(np.shape(v) != ((count, 3) if i < 2 else (count,))
               or np.asarray(v).dtype.kind not in "bifu"
               or not np.isfinite(v).all() for i, v in enumerate(values)):
            return
        self._numba_parameters = tuple(np.ascontiguousarray(v, dtype=np.float64)
                                       for v in values) + (mode,)

    def _add_directed(self, ps):
        if (self._numba_parameters is None or ps.verts.shape != (ps.v_len, 3)
                or ps.verts.dtype != np.float64 or ps.force_resultant.shape != ps.verts.shape
                or ps.force_resultant.dtype != np.float64
                or not ps.force_resultant.flags.writeable):
            return False
        arguments = (ps.verts, *self._numba_parameters, ps.force_resultant)
        if not self._numba_ready:
            self._numba_ready = _compile_numba(_directed_attractors_numba, arguments)
            if not self._numba_ready:
                self._numba_parameters = None
                return False
        # Parallel execution is worthwhile only with enough independent
        # particle-attractor work and enough blocks to occupy the threads.
        threads = numba.get_num_threads()
        if (2 <= threads <= 8 and ps.v_len >= 256*threads
                and ps.v_len*len(self.points) >= 16000
                and ps.verts.flags.c_contiguous
                and ps.force_resultant.flags.c_contiguous
                and not np.may_share_memory(ps.verts, ps.force_resultant)):
            if self._parallel_ready is None:
                self._parallel_ready = _compile_numba(_directed_attractors_parallel, arguments)
            if self._parallel_ready:
                _directed_attractors_parallel(*arguments)
                return True
        _directed_attractors_numba(*arguments)
        return True


class SvAttractorsLineForce(_DirectedAttractor):
    def __init__(self, location, direction, strength, clamp, decay_power, use_numba=True):

        np_location = np.array(location)
        np_direction = np.array(direction)
        np_strength = np.array(strength)
        np_clamp = np.array(clamp)
        np_decay_pow = np.array(decay_power)
        params = numpy_match_long_repeat([np_location, np_direction, np_strength, np_clamp, np_decay_pow])
        self.use_numba = use_numba
        self.points = params[0]
        self.direction = params[1]/np.linalg.norm(params[1], axis=1)[:, np.newaxis]
        self.strength = params[2]
        self.use_attractors = np.any(params[2] != 0)
        self.clamp = params[3]
        self.decay = params[4]



    def setup(self, ps):
        self._setup_directed(self.direction, self.strength,
                             np.zeros_like(self.strength), np.zeros_like(self.strength), 0)


    def add(self, ps):
        if not self.use_attractors:
            return
        if self._add_directed(ps):
            return
        v_attract = ps.verts[np.newaxis, :, :] - self.points[:, np.newaxis, :]
        vect_proy = np_dot(v_attract, self.direction[:, np.newaxis, :], axis=2)

        closest_point = self.points[:, np.newaxis, :] + vect_proy[:, :, np.newaxis] * self.direction[:, np.newaxis, :]

        dif_v = closest_point -  ps.verts[np.newaxis, :, :]
        dist_attract = np.linalg.norm(dif_v, axis=2)
        mask = dist_attract > self.clamp[:, np.newaxis]

        mask_true = np.invert(mask)
        dist_attract2 = np.power(dist_attract, self.decay[:, np.newaxis])
        dist_attract_cor = np.clip(dist_attract2[mask_true], 1e-2, 1e4)

        dif_v *= self.strength[:, np.newaxis, np.newaxis]
        v_attract_normal = dif_v[mask_true] / dist_attract_cor[:, np.newaxis]

        v_attract[mask_true] = v_attract_normal
        v_attract[mask, :] = 0

        r_attract = np.sum(v_attract, axis=0)
        ps.force_resultant += r_attract


class SvAttractorsPlaneForce(_DirectedAttractor):
    def __init__(self, location, normal, strength, clamp, decay_power, use_numba=True):

        np_location = np.array(location)
        np_normal = np.array(normal)
        np_strength = np.array(strength)
        np_clamp = np.array(clamp)
        np_decay_pow = np.array(decay_power)
        params = numpy_match_long_repeat([np_location, np_normal, np_strength, np_clamp, np_decay_pow])

        self.use_numba = use_numba
        self.points = params[0]
        self.normal = params[1]/np.linalg.norm(params[1], axis=1)[:, np.newaxis]
        self.strength = params[2]
        self.use_attractors = np.any(params[2] != 0)
        self.clamp = params[3]
        self.decay = params[4]



    def setup(self, ps):
        self._setup_directed(self.normal, self.strength,
                             np.zeros_like(self.strength), np.zeros_like(self.strength), 1)


    def add(self, ps):
        if not self.use_attractors:
            return
        if self._add_directed(ps):
            return

        v_attract = ps.verts[np.newaxis, :, :] - self.points[:, np.newaxis, :]
        signed_distance = np_dot(v_attract, self.normal[:, np.newaxis, :], axis=2)
        distance = np.abs(signed_distance)
        active = (distance <= self.clamp[:, np.newaxis]) & (distance != 0)
        # Substitute one only for inactive entries; negative/fractional powers
        # never evaluate at zero or at a signed distance.
        powered = np.power(np.where(active, distance, 1.), self.decay[:, np.newaxis])
        denominator = np.clip(powered, 1e-2, 1e4)
        scale = -np.sign(signed_distance) * self.strength[:, np.newaxis] / denominator
        scale[~active] = 0
        v_attract = self.normal[:, np.newaxis, :] * scale[:, :, np.newaxis]

        r_attract = np.sum(v_attract, axis=0)
        ps.force_resultant += r_attract


class SvVortexForce(_DirectedAttractor):

    def __init__(self, location, direction, rot_strength, inflow_strength, forward_strength, clamp, decay_power, use_numba=True):


        np_location = np.array(location)
        np_direction = np.array(direction)
        np_rot_strength = np.array(rot_strength)
        np_inflow_strength = np.array(inflow_strength)
        np_forward_strength = np.array(forward_strength)
        np_clamp = np.array(clamp)
        np_decay_pow = np.array(decay_power)
        params = numpy_match_long_repeat([np_location, np_direction, np_rot_strength, np_inflow_strength, np_forward_strength, np_clamp, np_decay_pow])
        self.use_numba = use_numba
        self.points = params[0]
        self.direction = params[1]/np.linalg.norm(params[1], axis=1)[:, np.newaxis]
        self.rot_strength = params[2]
        self.use_rotation = np.any(params[2] != 0)
        self.inflow_strength = params[3]
        self.use_inflow = np.any(params[3] != 0)
        self.forward_strength = params[4]
        self.use_forward = np.any(params[4] != 0)
        self.use_vortex = np.any([self.use_rotation, self.use_inflow, self.use_forward])
        self.clamp = params[5]
        self.decay = params[6]



    def setup(self, ps):
        self._setup_directed(self.direction, self.rot_strength,
                             self.inflow_strength, self.forward_strength, 2)


    def add(self, ps):

        if not self.use_vortex:
            return
        if self._add_directed(ps):
            return

        v_attract = ps.verts[np.newaxis, :, :] - self.points[:, np.newaxis, :]
        vect_proy = np_dot(v_attract, self.direction[:, np.newaxis, :],axis=2)

        closest_point = self.points[:, np.newaxis, :] +vect_proy[:, :, np.newaxis] * self.direction[:, np.newaxis, :]

        dif_v = closest_point -  ps.verts[np.newaxis, :, :]
        dist_attract = np.linalg.norm(dif_v, axis=2)
        mask_true = dist_attract < self.clamp[:, np.newaxis]

        dist_attract2 = np.power(dist_attract, self.decay[:, np.newaxis])
        dist_attract_cor = np.clip(dist_attract2, 1e-2, 1e4)


        v_attract_normal = dif_v/ dist_attract_cor[:, :,np.newaxis]
        v_attract[:] = 0

        if self.use_rotation:
            v_rotation = np.cross(v_attract_normal, self.direction[:, np.newaxis, :]) * self.rot_strength[:, np.newaxis, np.newaxis]
            v_attract[mask_true] += v_rotation[mask_true]

        if self.use_forward:
            v_forward = self.direction[:, np.newaxis, :] *  self.forward_strength[:, np.newaxis, np.newaxis] / dist_attract_cor[:, :,np.newaxis]
            v_attract[mask_true] += v_forward[mask_true]

        if self.use_inflow:
            v_attract_normal *= self.inflow_strength[:, np.newaxis, np.newaxis]
            v_attract[mask_true] += v_attract_normal[mask_true]


        r_attract = np.sum(v_attract, axis=0)
        ps.force_resultant += r_attract


class SvBoundingBoxForce():
    def __init__(self, b_box):

        np_bbox = np.array(b_box)
        bbox_max = np.amax(np_bbox, axis=0)
        bbox_min = np.amin(np_bbox, axis=0)
        self.bbox_min = bbox_min
        self.bbox_max = bbox_max

    def setup(self, ps):
        pass

    def add(self, ps):
        min_mask = ps.verts <= self.bbox_min + ps.rads[:, np.newaxis]
        max_mask = ps.verts >= self.bbox_max - ps.rads[:, np.newaxis]
        out_vals = np.any([min_mask, max_mask], axis=0)

        ps.vel[out_vals] = 0
        ps.force_resultant[out_vals] = 0

        ps.verts = np.clip(ps.verts, self.bbox_min + ps.rads[:, np.newaxis], self.bbox_max - ps.rads[:, np.newaxis])


def project_on_plane(vects, normal):
    distance = np.sum(vects * normal, axis=1)
    return vects - normal * distance[:,np.newaxis]


class SvBoundingSphereForce():
    def __init__(self, center, radius):


        self.center = center[0]
        self.radius = radius[0]



    def setup(self, ps):
        pass


    def add(self, ps):
        vs = ps.verts - self.center
        dist = np.linalg.norm(vs, axis=1)
        mask = dist + ps.rads > self.radius
        vs_normal = vs[mask]/dist[mask, np.newaxis]
        ps.verts[mask] = self.center + vs_normal*(self.radius - ps.rads[mask])[:,np.newaxis]

        ps.vel[mask] = project_on_plane(ps.vel[mask], vs_normal)
        ps.force_resultant[mask] = project_on_plane(ps.force_resultant[mask], vs_normal)


class SvBoundingSphereSurfaceForce():
    def __init__(self, center, radius):


        self.center = center[0]
        self.radius = radius[0]



    def setup(self, ps):
        pass


    def add(self, ps):
        vs = ps.verts - self.center
        dist = np.linalg.norm(vs, axis=1)
        mask = dist == 0
        vs[mask] = [1., 0., 0.]
        dist[mask] = 1
        vs_normal = vs/dist[:, np.newaxis]
        ps.verts = self.center + vs_normal * self.radius

        ps.vel = project_on_plane(ps.vel, vs_normal)
        ps.force_resultant = project_on_plane(ps.force_resultant, vs_normal)


class SvBoundingPlaneSurfaceForce():
    def __init__(self, center, normal):


        self.center = np.array(center[0])
        self.normal = np.array(normal[0])
        self.normal = self.normal/np.linalg.norm(self.normal)


    def setup(self, ps):
        pass


    def add(self, ps):

        vs = ps.verts - self.center
        distance = np.sum(vs * self.normal, axis=1)
        ps.verts = ps.verts - self.normal[np.newaxis, :] * distance[:, np.newaxis]

        ps.vel = project_on_plane(ps.vel, self.normal)
        ps.force_resultant = project_on_plane(ps.force_resultant, self.normal)


class SvBoundingMeshForce():
    def __init__(self, vertices, polygons, volume=False):

        bvh_safe_check(vertices, polygons)
        self.bvh = BVHTree.FromPolygons(vertices, polygons, all_triangles=False, epsilon=0.0)

        if volume:
            self.add = self.add_volume
        else:
            self.add = self.add_surface

    def setup(self, ps):
        self.nearest = np.zeros(ps.verts.shape, dtype=np.float64)
        self.normals = np.zeros(ps.verts.shape, dtype=np.float64)

    def find_nearest(self, verts):
        v_nearest = self.nearest
        v_normals = self.normals
        for v, near, norm in zip(verts, v_nearest, v_normals):
            nearest, normal, _, _ = self.bvh.find_nearest(v)

            near[0] = nearest[0]
            near[1] = nearest[1]
            near[2] = nearest[2]
            norm[0] = normal[0]
            norm[1] = normal[1]
            norm[2] = normal[2]

    def add_surface(self, ps):

        self.find_nearest(ps.verts)
        ps.verts = self.nearest
        ps.vel = project_on_plane(ps.vel, self.normals)
        ps.force_resultant = project_on_plane(ps.force_resultant, self.normals)

    def add_volume(self, ps):
        self.find_nearest(ps.verts)
        outer_mask = np_dot(self.nearest - ps.verts, self.normals) <= 0
        ps.verts[outer_mask] = self.nearest[outer_mask]

        ps.vel[outer_mask] = project_on_plane(ps.vel[outer_mask], self.normals[outer_mask])
        ps.force_resultant[outer_mask] = project_on_plane(ps.force_resultant[outer_mask], self.normals[outer_mask])


class SvBoundingSolidForce():
    def __init__(self, solid, volume=False):
        # Keep the full solid for reliable inside/outside tests.
        self.volume_shape = solid if isinstance(solid, Part.Solid) else None

        if isinstance(solid, Part.Solid):
            self.shape = solid.OuterShell
        elif is_solid_face_surface(solid):
            self.shape = solid.face
        else:
            self.shape = solid

        if volume:
            self.add = self.add_volume
        else:
            self.add = self.add_surface

    def find_closest(self,v):
        vertex = Part.Vertex(Base.Vector(v))

        dist = self.shape.distToShape(vertex)
        # 'Face'/'Edge'/'Vertex' or b'Face'/b'Edge'/b'Vertex'.
        # The old str(bytes) comparison mistakenly classified str 'Face'
        # as a vertex, causing "Sequence index out of range".
        if len(dist) < 3 or not dist[1] or not dist[2] or not dist[2][0]:
            raise RuntimeError(
                'Pulga Boundaries Solid: FreeCAD distToShape did not return '
                'a valid closest point and subelement.'
            )
        element_type = dist[2][0][0]
        if isinstance(element_type, bytes):
            element_type = element_type.decode('utf-8', errors='replace')
        elif not isinstance(element_type, str):
            element_type = str(element_type)
        if element_type.startswith("b'") and element_type.endswith("'"):
            element_type = element_type[2:-1]
        if element_type == 'Face':
            normal = self.shape.Faces[dist[2][0][1]].normalAt(*dist[2][0][2])
        elif element_type == 'Edge':
            edge = self.shape.Edges[dist[2][0][1]]
            vector = self.shape.Edges[dist[2][0][1]].valueAt(dist[2][0][2])
            face_list = self.shape.ancestorsOfType(edge, Part.Face)
            normal = [0,0,0]
            count = 0
            for face in face_list:
                for edge1 in face.Edges:

                    if edge1.isSame(edge):
                        param = face.Surface.parameter(vector)
                        normal_ed = face.normalAt(*param)
                        normal[0] += normal_ed[0]
                        normal[1] += normal_ed[1]
                        normal[2] += normal_ed[2]
                        count+=1
                        break
            if count > 0:
                normal[0] /= count
                normal[1] /= count
                normal[2] /= count
            else:
                normal = [0, 0, 1]
        elif element_type == 'Vertex':
            vertex = self.shape.Vertexes[dist[2][0][1]]
            face_list = self.shape.ancestorsOfType(vertex, Part.Face)
            normal = [0, 0, 0]
            count = 0
            for face in face_list:
                for vertex1 in face.Vertexes:

                    if vertex1.isSame(vertex):
                        param = face.Surface.parameter(vertex.Point)
                        normal_ed = face.normalAt(*param)
                        normal[0] += normal_ed[0]
                        normal[1] += normal_ed[1]
                        normal[2] += normal_ed[2]
                        count+=1
                        break
            if count > 0:
                normal[0] /= count
                normal[1] /= count
                normal[2] /= count
            else:
                normal = [0, 0, 1]
        else:
            raise RuntimeError(
                'Pulga Boundaries Solid: unsupported FreeCAD closest '
                f'subelement {element_type!r}'
            )
        return dist[1][0][0], normal

    def find(self, verts):
        v_nearest = self.nearest
        v_normals = self.normals
        for v, near, norm in zip(verts, v_nearest, v_normals):
            nearest, normal = self.find_closest(v)
            near[0] = nearest[0]
            near[1] = nearest[1]
            near[2] = nearest[2]
            norm[0] = normal[0]
            norm[1] = normal[1]
            norm[2] = normal[2]

    def find_masked(self, verts, mask):
        # Boolean indexing (self.nearest[mask]) returns a COPY in NumPy.
        # Write by the original particle index so add_volume reads the results.
        for i in np.flatnonzero(mask):
            nearest, normal = self.find_closest(verts[i])
            self.nearest[i] = nearest
            self.normals[i] = normal

    def is_outside(self, verts):

        inside_shape = self.volume_shape if self.volume_shape is not None else self.shape
        return np.array([not inside_shape.isInside(Base.Vector(v), 1e-6, False) for v in verts], dtype=np.bool_)
    def setup(self, ps):
        self.nearest = np.zeros(ps.verts.shape, dtype=np.float64)
        self.normals = np.zeros(ps.verts.shape, dtype=np.float64)


    def add_surface(self, ps):
        self.find(ps.verts)
        ps.verts = self.nearest
        ps.vel = project_on_plane(ps.vel, self.normals)
        ps.force_resultant = project_on_plane(ps.force_resultant, self.normals)

    def add_volume(self, ps):
        outside = self.is_outside(ps.verts)
        self.find_masked(ps.verts, outside)
        ps.verts[outside] =  self.nearest[outside]
        ps.vel[outside] = project_on_plane(ps.vel[outside], self.normals[outside])
        ps.force_resultant[outside] = project_on_plane(ps.force_resultant[outside], self.normals[outside])


class SvRandomForce():
    def __init__(self, random_force, random_variation, random_seed):

        # random_seed, random_force, random_variation = local_params
        np_random_force = np.array(random_force)

        np_random_variation = np.array(random_variation)
        random_force = np_random_force[:, np.newaxis]
        random_variation = np_random_variation[:, np.newaxis]
        random_variate = any(random_variation > 1e-6)
        self.seed = random_seed[0]
        self.random_force = random_force
        self.random_variate = random_variate
        self.random_variation = random_variation

    def setup(self, ps):
        self._random = np.random.RandomState(int(self.seed))
        self._force, self._variation = numpy_fit_long_repeat(
            [self.random_force, self.random_variation], ps.v_len)
        self.random_variate = np.any(self._variation > 1e-6)
        self.random_v = self._force * self._random.random_sample((ps.v_len, 3)) - self._force / 2


    def add(self, ps):

        if self.random_variate:
            random_var = 2 * self._force * self._random.random_sample((ps.v_len, 3)) - self._force
            self.random_v = self.random_v * (1 - self._variation) + random_var * self._variation
        ps.force_resultant += self.random_v


def _collision_accumulate_loop(pairs,delta,dist,sum_rad,mask,magnitude,resultant,normalized):
    """Preserve both ordered endpoint scatter passes of the NumPy reference."""
    for endpoint in range(2):
        for i in range(len(pairs)):
            if not mask[i]:
                continue
            target=pairs[i,endpoint]
            other=pairs[i,1-endpoint]
            strength=magnitude[0 if len(magnitude)==1 else other]
            extension=dist[i]-sum_rad[i]
            denominator=np.minimum(1e4,np.maximum(1e-6,dist[i]))
            for axis in range(3):
                normal=delta[i,axis] if normalized else delta[i,axis]/denominator
                value=(-normal if endpoint==0 else normal)*extension*strength
                resultant[target,axis]+=value


_collision_accumulate_numba=None
if numba is not None and not numba.config.DISABLE_JIT:
    _collision_accumulate_numba=numba.njit(cache=True,boundscheck=True,error_model="numpy")(_collision_accumulate_loop)


class SvCollisionForce():
    def __init__(self, magnitude, use_kdtree=False, use_spatial=False):

        self.magnitude = np.array(magnitude)
        self.uniform_magnitude = len(magnitude) < 2
        self.needs = ['dif_v', 'dist', 'dist_cor', 'collide', 'normal_v']
        self.use_kdtree = use_kdtree
        self.use_spatial = use_spatial
        if self.use_kdtree or self.use_spatial:
            self.needs = (['spatial_tree', 'max_radius', 'spatial_collisions'] if self.use_spatial
                          else ['kd_tree', 'max_radius', 'kd_collisions'])
            self.add = self.add_kdt
        else:
            self.needs = ['indexes', 'sum_rad', 'dif_v', 'dist', 'dist_cor', 'collide', 'normal_v']
            self.add = self.add_brute_force


    def setup(self, ps):
        self._collision_jit_failed=False
        ps.aware = True
        for need in self.needs:
            ps.relations.needed[need] = True
        if self.uniform_magnitude:
            self.f_magnitude = self.magnitude
        else:
            self.f_magnitude = numpy_fit_long_repeat([self.magnitude], ps.v_len)[0]

    def _try_accumulate(self,ps,pairs,delta,dist,sum_rad,mask,normalized):
        if (not getattr(ps,'use_numba_integration',False)
                or _collision_accumulate_numba is None or self._collision_jit_failed
                or len(pairs)<2048
                or pairs.shape!=(len(mask),2) or pairs.dtype.kind not in "iu"
                or delta.shape!=(len(pairs),3) or delta.dtype!=np.float64
                or dist.shape!=(len(pairs),) or dist.dtype!=np.float64
                or sum_rad.shape!=dist.shape or sum_rad.dtype!=np.float64
                or mask.dtype!=np.bool_ or mask.ndim!=1
                or self.f_magnitude.ndim!=1 or self.f_magnitude.size not in (1,ps.v_len)
                or self.f_magnitude.dtype!=np.float64
                or ps.force_resultant.shape!=(ps.v_len,3)
                or ps.force_resultant.dtype!=np.float64 or not ps.force_resultant.flags.writeable
                or any(np.may_share_memory(ps.force_resultant,a)
                       for a in (delta,dist,sum_rad,mask,pairs,self.f_magnitude))):
            return False
        args=(pairs,delta,dist,sum_rad,mask,self.f_magnitude,ps.force_resultant,normalized)
        signature=tuple(numba.typeof(value) for value in args)
        if signature not in _collision_accumulate_numba.signatures and not _compile_numba(_collision_accumulate_numba,args):
            self._collision_jit_failed=True
            return False
        _collision_accumulate_numba(*args)
        return True

    def add_brute_force(self, ps):
        bounded=getattr(ps,'_bounded_relations',None)
        if bounded is not None:
            bounded.collision(ps,self)
            return
        rel=ps.relations
        if self._try_accumulate(ps,rel.indexes,rel.normal_v,rel.dist,rel.sum_rad,rel.mask,True):
            return

        id0 = ps.relations.index_inter[:, 0]
        id1 = ps.relations.index_inter[:, 1]

        le = ps.relations.dist[ps.relations.mask, np.newaxis] - ps.relations.sum_rad[ps.relations.mask, np.newaxis]
        no = ps.relations.normal_v[ps.relations.mask]
        sf = self.f_magnitude[:, np.newaxis]
        len0, len1 = [sf, sf] if self.uniform_magnitude else [sf[id1], sf[id0]]

        np.add.at(ps.force_resultant, id0, -no * le * len0)
        np.add.at(ps.force_resultant, id1, no * le * len1)

    def add_kdt(self, ps):
        relations = ps.relations.spatial if self.use_spatial else ps.relations
        if len(relations.kd_indexes) > 0:
            if self._try_accumulate(ps,relations.kd_indexes,relations.kd_dif_v,
                                    relations.kd_dist,relations.kd_sum_rad,relations.kd_mask,False):
                return

            id0 = relations.kd_indexes[:, 0]
            id1 = relations.kd_indexes[:, 1]
            sum_rad = relations.kd_sum_rad
            dif_v = relations.kd_dif_v
            dist = relations.kd_dist
            mask = relations.kd_mask
            dist_cor = np.clip(dist[mask], 1e-6, 1e4)

            normal_v = dif_v[mask] / dist_cor[:, np.newaxis]



            le = (dist[mask] - sum_rad[mask])[:, np.newaxis]

            variable_coll = len(self.f_magnitude) > 1
            sf = self.f_magnitude[:, np.newaxis]
            len0, len1 = [sf[id1[mask]], sf[id0[mask]]] if variable_coll else [sf, sf]


            np.add.at(ps.force_resultant, id0[mask], -normal_v * le * len0)
            np.add.at(ps.force_resultant, id1[mask], normal_v * le * len1)


def _attraction_accumulate_loop(pairs,normal,dist2,mass_product,magnitude,resultant):
    # Keep the original division, multiplication and endpoint scatter order.
    # NumPy computes the decay separately (no change to power semantics).
    for endpoint in range(2):
        for i in range(len(pairs)):
            target,other=pairs[i,endpoint],pairs[i,1-endpoint]
            strength=magnitude[0 if len(magnitude)==1 else other]
            for axis in range(3):
                direction=normal[i,axis]/dist2[i]*mass_product[i]
                resultant[target,axis]+=(-direction if endpoint==0 else direction)*strength


_attraction_accumulate_numba=None
if numba is not None and not numba.config.DISABLE_JIT:
    _attraction_accumulate_numba=numba.njit(cache=True,boundscheck=True,error_model="numpy")(_attraction_accumulate_loop)


class SvAttractionForce():
    def __init__(self, magnitude, decay, max_distance, stop_on_collide=False, use_kdtree=False, use_spatial=False):

        self.magnitude = np.array(magnitude)
        self.uniform_magnitude = len(magnitude) < 2

        self.decay = np.array(decay[0])
        self.use_kdtree = use_kdtree
        self.use_spatial = use_spatial
        self.max_distance = max_distance[0]
        self.stop_on_collide = stop_on_collide
        if self.use_kdtree or self.use_spatial:
            self.needs = ['spatial_tree'] if self.use_spatial else ['kd_tree']
            self.add = self.add_kdt
        else:
            self.needs = ['indexes', 'sum_rad', 'mass_product', 'dif_v', 'dist', 'dist_cor', 'normal_v']
            if self.stop_on_collide:
                self.needs.append('attract_mask')
            self.add = self.add_brute_force

    def setup(self, ps):
        self._attraction_jit_failed=False
        ps.aware = True
        for need in self.needs:
            ps.relations.needed[need] = True
        if self.uniform_magnitude:
            self.f_magnitude = self.magnitude
        else:
            self.f_magnitude = numpy_fit_long_repeat([self.magnitude], ps.v_len)[0]

    def _try_accumulate(self,ps,pairs,normal,dist2,mass_product):
        if (not getattr(ps,'use_numba_integration',False)
                or _attraction_accumulate_numba is None or self._attraction_jit_failed
                or len(pairs)<1024
                or pairs.shape!=(len(dist2),2) or pairs.dtype.kind not in "iu"
                or normal.shape!=(len(pairs),3) or normal.dtype!=np.float64
                or dist2.shape!=(len(pairs),1) or dist2.dtype!=np.float64
                or mass_product.shape!=(len(pairs),) or mass_product.dtype!=np.float64
                or self.f_magnitude.dtype!=np.float64 or self.f_magnitude.ndim!=1
                or len(self.f_magnitude) not in (1,ps.v_len)
                or ps.force_resultant.shape!=(ps.v_len,3)
                or ps.force_resultant.dtype!=np.float64 or not ps.force_resultant.flags.writeable
                or any(np.may_share_memory(ps.force_resultant,a)
                       for a in (pairs,normal,dist2,mass_product,self.f_magnitude))):
            return False
        args=(pairs,normal,dist2[:,0],mass_product,self.f_magnitude,ps.force_resultant)
        signature=tuple(numba.typeof(value) for value in args)
        if signature not in _attraction_accumulate_numba.signatures and not _compile_numba(_attraction_accumulate_numba,args):
            self._attraction_jit_failed=True
            return False
        _attraction_accumulate_numba(*args)
        return True

    def add_brute_force(self, ps):
        bounded=getattr(ps,'_bounded_relations',None)
        if bounded is not None:
            bounded.attraction(ps,self)
            return
        relations = ps.relations
        mask = relations.dist < self.max_distance
        if self.stop_on_collide:
            if ps.size_change:
                # Fit can grow/shrink particles after relations_update. Use
                # the current radii, as the Kd-tree implementation does.
                first, second = relations.indexes.T
                mask &= relations.dist >= ps.rads[first] + ps.rads[second]
            else:
                mask &= relations.attract_mask
        mask &= relations.dist > 0
        index_non_inter = ps.relations.indexes[mask]
        id0 = index_non_inter[:, 0]
        id1 = index_non_inter[:, 1]
        dist2 = np.power(relations.dist[mask], self.decay)[:, np.newaxis]
        normal = relations.normal_v[mask]
        mass_product=relations.mass_product[mask]
        if self._try_accumulate(ps,index_non_inter,normal,dist2,mass_product):
            return
        direction = normal / dist2 * mass_product[:,np.newaxis]


        att = self.f_magnitude
        len0, len1 = [att, att] if self.uniform_magnitude else [att[id1], att[id0]]

        if not self.uniform_magnitude:
            len0, len1 = len0[:, np.newaxis], len1[:, np.newaxis]
        np.add.at(ps.force_resultant, id0, -direction * len0)
        np.add.at(ps.force_resultant, id1, direction * len1)

    def add_kdt(self, ps):
        relations = ps.relations.spatial if self.use_spatial else ps.relations
        indexes = relations.kd_tree.query_pairs(r=self.max_distance, output_type='ndarray')
        if len(indexes) > 0:

            id0 = indexes[:, 0]
            id1 = indexes[:, 1]
            dif_v, dist = _relation_geometry(ps,indexes)
            active = (dist > 0) & (dist < self.max_distance)
            if self.stop_on_collide:
                active &= dist >= ps.rads[id0] + ps.rads[id1]
            id0, id1 = id0[active], id1[active]
            mass_product = ps.mass[id0] * ps.mass[id1]
            dist_cor = np.clip(dist[active], 1e-6, 1e4)
            dist2 = np.power(dist[active], self.decay)[:, np.newaxis]
            normal_v = dif_v[active] / dist_cor[:, np.newaxis]

            if self._try_accumulate(ps,indexes[active],normal_v,dist2,mass_product):
                return
            direction = normal_v / dist2 * mass_product[:, np.newaxis]

            att = self.f_magnitude
            len0, len1 = [att, att] if self.uniform_magnitude else [att[id1], att[id0]]
            if not self.uniform_magnitude:
                len0, len1 = len0[:, np.newaxis], len1[:, np.newaxis]
            np.add.at(ps.force_resultant, id0, -direction * len0)
            np.add.at(ps.force_resultant, id1, direction * len1)


def _align_accumulate_loop(pairs,velocity,denominator,strength,resultant):
    # The denominator is prepared with NumPy power to retain the original
    # exponent semantics, including zero and unusual decay values.
    for endpoint in range(2):
        for i in range(len(pairs)):
            target,other=pairs[i,endpoint],pairs[i,1-endpoint]
            scale=strength[0 if len(strength)==1 else target]/denominator[i]
            for axis in range(3):
                resultant[target,axis]+=velocity[other,axis]*scale


_align_accumulate_numba=None
if numba is not None and not numba.config.DISABLE_JIT:
    _align_accumulate_numba=numba.njit(cache=True,boundscheck=True,error_model="numpy")(_align_accumulate_loop)


class SvAlignForce():
    def __init__(self, strength, decay, max_distance, use_kdtree=False, use_spatial=False):

        self.strength = np.array(strength)
        self.uniform_strength = len(strength) < 2
        self.decay = decay[0]


        self.f_strength = self.strength
        self.max_distance = np.array(max_distance[0])
        self.use_kdtree = use_kdtree
        self.use_spatial = use_spatial
        if self.use_kdtree or self.use_spatial:
            self.needs = ['spatial_tree'] if self.use_spatial else ['kd_tree']
            self.add = self.add_kdt
        else:
            self.needs = ['indexes', 'dif_v', 'dist', 'dist_cor']
            self.add = self.add_brute_force


    def setup(self, ps):

        self._align_jit_failed=False
        ps.aware = True
        for need in self.needs:
            ps.relations.needed[need] = True
        if self.uniform_strength:
            self.f_strength = self.strength
        else:
            self.f_strength = numpy_fit_long_repeat([self.strength], ps.v_len)[0]



    def _try_accumulate(self,ps,pairs,dist2):
        if (not getattr(ps,'use_numba_integration',False)
                or _align_accumulate_numba is None or self._align_jit_failed
                or len(pairs)<1024
                or pairs.shape!=(len(dist2),2) or pairs.dtype.kind not in "iu"
                or dist2.dtype!=np.float64 or dist2.ndim!=1
                or self.f_strength.dtype!=np.float64 or self.f_strength.ndim!=1
                or len(self.f_strength) not in (1,ps.v_len)
                or ps.vel.shape!=(ps.v_len,3) or ps.vel.dtype!=np.float64
                or ps.force_resultant.shape!=ps.vel.shape
                or ps.force_resultant.dtype!=np.float64 or not ps.force_resultant.flags.writeable
                or any(np.may_share_memory(ps.force_resultant,a)
                       for a in (ps.vel,dist2,pairs,self.f_strength))):
            return False
        args=(pairs,ps.vel,dist2*ps.v_len,self.f_strength,ps.force_resultant)
        signature=tuple(numba.typeof(value) for value in args)
        if signature not in _align_accumulate_numba.signatures and not _compile_numba(_align_accumulate_numba,args):
            self._align_jit_failed=True
            return False
        _align_accumulate_numba(*args)
        return True

    def add_brute_force(self, ps):
        bounded=getattr(ps,'_bounded_relations',None)
        if bounded is not None:
            bounded.align(ps,self)
            return
        relations = ps.relations
        mask = relations.dist < self.max_distance
        id0 = relations.indexes[mask, 0]
        id1 = relations.indexes[mask, 1]
        dist2 = np.power(relations.dist_cor[mask], self.decay)
        if self._try_accumulate(ps,relations.indexes[mask],dist2):
            return


        if self.uniform_strength:
            constant = (self.f_strength / (dist2 * ps.v_len))[:, np.newaxis]
            np.add.at(ps.force_resultant, id0, ps.vel[id1, :] * constant)
            np.add.at(ps.force_resultant, id1, ps.vel[id0, :] * constant)

        else:
            constant0 = (self.f_strength[id0] / (dist2 * ps.v_len))[:, np.newaxis]
            constant1 = (self.f_strength[id1] / (dist2 * ps.v_len))[:, np.newaxis]
            np.add.at(ps.force_resultant, id0, ps.vel[id1, :] * constant0)
            np.add.at(ps.force_resultant, id1, ps.vel[id0, :] * constant1)

    def add_kdt(self, ps):

        relations = ps.relations.spatial if self.use_spatial else ps.relations
        indexes = relations.kd_tree.query_pairs(r=self.max_distance, output_type='ndarray')
        if len(indexes) > 0:
            dif_v, dist = _relation_geometry(ps,indexes)
            active = dist < self.max_distance
            indexes = indexes[active]
            dist_cor = np.clip(dist[active], 1e-6, 1e4)
            id0 = indexes[:, 0]
            id1 = indexes[:, 1]
            dist2 = np.power(dist_cor, self.decay)
            if self._try_accumulate(ps,indexes,dist2):
                return


            if self.uniform_strength:
                constant = (self.f_strength / (dist2 * ps.v_len))[:, np.newaxis]
                np.add.at(ps.force_resultant, id0, ps.vel[id1, :] * constant)
                np.add.at(ps.force_resultant, id1, ps.vel[id0, :] * constant)

            else:
                constant0 = (self.f_strength[id0] / (dist2 * ps.v_len))[:, np.newaxis]
                constant1 = (self.f_strength[id1] / (dist2 * ps.v_len))[:, np.newaxis]
                np.add.at(ps.force_resultant, id0, ps.vel[id1, :] * constant0)
                np.add.at(ps.force_resultant, id1, ps.vel[id0, :] * constant1)


class SvFitForce():
    def __init__(self, magnitude, min_radius, max_radius, mode, use_kdtree=False, use_spatial=False):

        self.magnitude = np.array(magnitude)
        self.uniform_magnitude = len(magnitude) < 2
        self.min_radius = np.array(min_radius)
        self.max_radius = np.array(max_radius)
        if mode == 'Absolute':
            self.absolute = True
        else:
            self.absolute = False
            if mode == 'Percent':
                self.magnitude /= 100

        self.size_changer = True
        self.use_kdtree = use_kdtree
        self.use_spatial = use_spatial
        if self.use_kdtree or self.use_spatial:
            self.needs = (['spatial_tree', 'max_radius', 'spatial_collisions'] if self.use_spatial
                          else ['kd_tree', 'max_radius', 'kd_collisions'])
            self.add = self.add_kdt
        else:
            self.needs = ['indexes', 'sum_rad', 'dif_v', 'dist', 'collide']
            self.add = self.add_brute_force

    def setup(self, ps):
        ps.aware = True
        self._touch_mask = np.zeros(ps.v_len, dtype=bool)

        for need in self.needs:
            ps.relations.needed[need] = True
        if self.uniform_magnitude:
            self.f_magnitude = self.magnitude
        else:
            self.f_magnitude = numpy_fit_long_repeat([self.magnitude], ps.v_len)[0]

    def _apply_contacts(self, ps, pairs):
        # Mark both endpoints directly: sorting unique indices and computing
        # their set difference is unnecessary, even with repeated contacts.
        touch = self._touch_mask
        touch.fill(False)
        touch[pairs.reshape(-1)] = True
        self._apply_touch_mask(ps,touch)

    def _apply_touch_mask(self,ps,touch):
        free = ~touch
        grow_un, grow_tou = ((self.f_magnitude, self.f_magnitude)
                             if self.uniform_magnitude
                             else (self.f_magnitude[free], self.f_magnitude[touch]))
        if self.absolute:
            ps.rads[free] += grow_un
            ps.rads[touch] -= grow_tou
        else:
            ps.rads[free] += grow_un * ps.rads[free]
            ps.rads[touch] -= grow_tou * ps.rads[touch]
        ps.rads = np.clip(ps.rads, self.min_radius, self.max_radius)

    def add_brute_force(self, ps):
        bounded=getattr(ps,'_bounded_relations',None)
        if bounded is not None:
            bounded.contacts(self._touch_mask,ps)
            self._apply_touch_mask(ps,self._touch_mask)
            return
        self._apply_contacts(ps, ps.relations.index_inter)

    def add_kdt(self, ps):
        relations = ps.relations.spatial if self.use_spatial else ps.relations
        if len(relations.kd_indexes) > 0:
            self._apply_contacts(ps, relations.kd_indexes[relations.kd_mask])
        else:
            # Preserve the no-candidate fast path and its broadcasting.
            if self.absolute:
                ps.rads += self.f_magnitude
            else:
                ps.rads += self.f_magnitude * ps.rads
            ps.rads = np.clip(ps.rads, self.min_radius, self.max_radius)


class SvFitForceMk2(SvFitForce):
    def __init__(self, magnitude, min_radius, max_radius, mode, use_kdtree=False, use_spatial=False):
        super().__init__(np.asarray(magnitude, dtype=float), min_radius, max_radius,
                         mode, use_kdtree, use_spatial)

    def add_brute_force(self, ps):
        super().add_brute_force(ps)
        self._update_mass(ps)

    def add_kdt(self, ps):
        super().add_kdt(ps)
        self._update_mass(ps)

    def _update_mass(self, ps):
        ps.mass = ps.density * np.power(ps.rads, 3)
        # Relations are prepared before forces run. Later Attraction forces
        # must see the new masses in both Brute Force and Kd-tree modes.
        if 'mass_product' in ps.relations.needed:
            bounded=getattr(ps,'_bounded_relations',None)
            if bounded is not None:
                bounded.mass=ps.mass.copy()
                return
            first, second = ps.relations.indexes.T
            ps.relations.mass_product = ps.mass[first] * ps.mass[second]


def _accumulate_drag(velocity, radii, magnitude, exponent, linear, resultant):
    for i in range(len(velocity)):
        x, y, z = velocity[i, 0], velocity[i, 1], velocity[i, 2]
        radius = radii[0 if len(radii) == 1 else i]
        coefficient = magnitude[0 if len(magnitude) == 1 else i] * radius * radius
        if linear:
            resultant[i, 0] -= x * coefficient
            resultant[i, 1] -= y * coefficient
            resultant[i, 2] -= z * coefficient
        else:
            speed = sqrt(x*x + y*y + z*z)
            denominator = speed if speed else 1.
            power = denominator ** exponent[0 if len(exponent) == 1 else i]
            resultant[i, 0] -= (x / denominator) * power * coefficient
            resultant[i, 1] -= (y / denominator) * power * coefficient
            resultant[i, 2] -= (z / denominator) * power * coefficient


_drag_numba = None
if numba is not None and not numba.config.DISABLE_JIT:
    _drag_numba = numba.njit(cache=True, boundscheck=True, error_model="numpy")(_accumulate_drag)
HAS_NUMBA_DRAG = _drag_numba is not None


class SvDragForce():

    def __init__(self, drag_force, exponent, use_numba=True):

        self.magnitude = np.array(drag_force)
        self.surf = 0
        self.exponent = exponent
        self.use_numba = use_numba
        self.add = self.add_size_change


    def setup(self, ps):
        size_change = ps.size_change
        if len(self.magnitude) < 2:
            self.ap_magnitude = self.magnitude
        else:
            self.ap_magnitude = numpy_fit_long_repeat([self.magnitude], ps.v_len)[0]
        if len(self.exponent) < 2:
            self.ap_exponent = np.asarray(self.exponent)
        else:
            self.ap_exponent = numpy_fit_long_repeat([np.asarray(self.exponent)], ps.v_len)[0]

        self._linear = bool(np.all(self.ap_exponent == 1))
        self.surf = np.power(ps.rads, 2)
        if not size_change:
            self.constant = (self.ap_magnitude * self.surf)[:, np.newaxis]

            self._add_numpy = self.add_constant_size
        else:
            self._add_numpy = self.add_size_change
        self.add = self._add_numpy
        self._numba_ready = False
        if self.use_numba and HAS_NUMBA_DRAG:
            self._numba_parameters = tuple(np.ascontiguousarray(value, dtype=np.float64)
                for value in (self.ap_magnitude, self.ap_exponent))
            self.add = self.add_accelerated

    def add_accelerated(self, ps):
        if (ps.vel.shape != (ps.v_len, 3) or ps.vel.dtype != np.float64
                or ps.rads.ndim != 1 or ps.rads.size not in (1, ps.v_len)
                or ps.rads.dtype != np.float64
                or ps.force_resultant.shape != ps.vel.shape
                or ps.force_resultant.dtype != np.float64
                or not ps.force_resultant.flags.writeable):
            self._add_numpy(ps)
            return
        arguments = (ps.vel, ps.rads, *self._numba_parameters, self._linear, ps.force_resultant)
        if not self._numba_ready:
            self._numba_ready = _compile_numba(_drag_numba, arguments)
            if not self._numba_ready:
                self.add = self._add_numpy
        if self._numba_ready:
            _drag_numba(*arguments)
        else:
            self._add_numpy(ps)

    def add_size_change(self, ps):
        self.surf = np.power(ps.rads, 2)
        if self._linear:
            ps.force_resultant -= ps.vel * (self.ap_magnitude * self.surf)[:, np.newaxis]
            return
        vel_mag = np.linalg.norm(ps.vel, axis=1)
        vel_mag_zero = vel_mag == 0
        vel_mag[vel_mag_zero] = 1
        vel_mag2 = np.power(vel_mag, self.ap_exponent)
        vel_norm = ps.vel/vel_mag[:, np.newaxis]
        drag = -vel_norm * self.ap_magnitude[:, np.newaxis] * vel_mag2[:, np.newaxis] * self.surf[:, np.newaxis]

        ps.force_resultant += drag

    def add_constant_size(self, ps):
        if self._linear:
            ps.force_resultant -= ps.vel * self.constant
            return
        vel_mag = np.linalg.norm(ps.vel, axis=1)
        vel_mag_zero = vel_mag == 0
        vel_mag[vel_mag_zero] = 1

        vel_mag2 = np.power(vel_mag, self.ap_exponent)
        vel_norm = ps.vel/vel_mag[:, np.newaxis]

        drag = -vel_norm * vel_mag2[:, np.newaxis] *  self.constant

        ps.force_resultant += drag



class SvWorldForce():
    def __init__(self, force, strength, mass_proportional):

        self.strength, self.force = numpy_match_long_repeat([np.array(strength), np.array(force)])

        self.force *= self.strength[:, np.newaxis]
        self.func = self.apply_mass_proportional
        self.mass_proportional = mass_proportional

    def setup(self, ps):
        size_change = ps.size_change
        if len(self.force) > 1:
            self.force2 = numpy_fit_long_repeat([self.force], ps.v_len)[0]
        if size_change and self.mass_proportional:
            self.func = self.apply_mass_proportional

        elif self.mass_proportional:

            self.force_final = self.force * ps.mass[:, np.newaxis]
            self.add = self.apply_dependant
        else:

            self.force_final = self.force
            self.add = self.apply_dependant

    def apply_mass_proportional(self, ps):
        '''apply constant forces'''

        ps.force_resultant += self.force_final * ps.mass[:, np.newaxis]

    def apply_dependant(self, ps):
        '''apply constant forces'''

        ps.force_resultant += self.force_final


class SvWorldForceMk2():
    def __init__(self, force, strength, mass_proportional):
        strength, vectors = numpy_match_long_repeat([
            np.asarray(strength, dtype=float), np.asarray(force, dtype=float)])
        self.force = vectors * strength[:, np.newaxis]
        self.mass_proportional = mass_proportional

    def _matched_force(self, vertex_count):
        if len(self.force) == 1:
            return self.force
        return numpy_fit_long_repeat([self.force], vertex_count)[0]

    def load_for(self, vertex_count, mass):
        force = self._matched_force(vertex_count)
        return force * mass[:, np.newaxis] if self.mass_proportional else force

    def setup(self, ps):
        self.force_final = self._matched_force(ps.v_len)
        if self.mass_proportional and ps.size_change:
            self.add = self.apply_mass_proportional
        elif self.mass_proportional:
            self.force_final = self.force_final * ps.mass[:, np.newaxis]
            self.add = self.apply_constant
        elif self.force_final.shape == (1, 3) and np.count_nonzero(self.force_final) == 1:
            self.axis = int(np.flatnonzero(self.force_final[0])[0])
            self.component = self.force_final[0, self.axis]
            self.add = self.apply_axis
        else:
            self.add = self.apply_constant

    def apply_mass_proportional(self, ps):
        ps.force_resultant += self.force_final * ps.mass[:, np.newaxis]

    def apply_constant(self, ps):
        ps.force_resultant += self.force_final

    def apply_axis(self, ps):
        ps.force_resultant[:, self.axis] += self.component



class SvFieldForce():
    def __init__(self, field, strength, mass_proportional):

        self.field = field
        self.func = self.apply_mass_proportional
        self.mass_proportional = mass_proportional
        self.strength = np.array(strength)
        if self.mass_proportional:
            self.add_func = self.apply_dependant
        else:
            self.add_func = self.apply_mass_proportional


    def setup(self, ps):
        pass


    def apply_mass_proportional(self, ps):
        '''apply constant forces'''
        if not np.any(self.strength != 0):
            return
        xs = ps.verts[:, 0]
        ys = ps.verts[:, 1]
        zs = ps.verts[:, 2]
        rx, ry, rz = self.field.evaluate_grid(xs, ys, zs)
        ps.force_resultant[:, 0] += rx * ps.mass * self.strength
        ps.force_resultant[:, 1] += ry * ps.mass * self.strength
        ps.force_resultant[:, 2] += rz * ps.mass * self.strength

    def apply_dependant(self, ps):
        '''apply constant forces'''
        if not np.any(self.strength != 0):
            return
        xs = ps.verts[:, 0]
        ys = ps.verts[:, 1]
        zs = ps.verts[:, 2]
        rx, ry, rz = self.field.evaluate_grid(xs, ys, zs)
        ps.force_resultant[:, 0] += rx * self.strength
        ps.force_resultant[:, 1] += ry * self.strength
        ps.force_resultant[:, 2] += rz * self.strength

    def add(self, ps):
        self.add_func(ps)


class SvFieldForceMk2():
    def __init__(self, field, strength, mass_proportional):
        self.field = field
        self.mass_proportional = mass_proportional
        self.strength = np.asarray(strength)
        self.active = np.any(self.strength != 0)

    def setup(self, ps):
        self.strength_per_particle = numpy_fit_long_repeat([self.strength], ps.v_len)[0]

    def add(self, ps):
        if not self.active:
            return
        components = self.field.evaluate_grid(ps.verts[:, 0], ps.verts[:, 1], ps.verts[:, 2])
        for axis, values in enumerate(components):
            if self.mass_proportional:
                values = np.multiply(values, ps.mass)
            ps.force_resultant[:, axis] += values * self.strength_per_particle


def pin_type_get(pin_type):

    if isinstance(pin_type[0], str):
        axis = []
        for ch in pin_type[0]:
            if ch == "X":
                axis.append(0)
            elif ch == "Y":
                axis.append(1)
            else:
                axis.append(2)
        return np.array(axis)

    pin_types = [[0, 1, 2], [0, 1], [0, 2], [1, 2], [0], [1], [2]]

    return np.array(pin_types[pin_type[0]])


class SvPinForce():
    def __init__(self, indices, pin_type, pins_goal_pos, use_pins_goal):
        self.pins = np.array(indices)
        self.use_pins_goal = use_pins_goal
        self.pins_goal_pos = np.array(pins_goal_pos)
        self.pin_force = True
        self.pin_type = pin_type_get(pin_type)

    def setup(self, ps):
        pins = self.pins
        if pins.size == 0:
            pins = np.empty(0, dtype=np.intp)
        if pins.dtype == np.int32 and len(pins) == len(ps.verts):
            pins = pins == 1
        if pins.dtype == np.bool_ and pins.ndim == 1:
            if pins.size not in (0, len(ps.verts)):
                raise IndexError("Pin mask must match the number of vertices")
            pins = np.flatnonzero(pins)

        self._pin_indices = pins
        self._free_axes = tuple(axis for axis in range(3) if axis not in self.pin_type)
        if self._free_axes:
            self._pinned_components = (pins[..., np.newaxis], self.pin_type)
        else:
            self._pinned_components = (pins, slice(None))
        ps.vel[self._pinned_components] = 0

    def add(self, ps):
        if self.use_pins_goal:
            ps.verts[self._pin_indices, :] = self.pins_goal_pos
        components = self._pinned_components
        reactions = ps.params["Pins Reactions"]
        reactions[components] = -ps.force_resultant[components]
        # Preserve the order-dependent reactions of multiple Pin forces.
        for axis in self._free_axes:
            reactions[:, axis] = 0
        ps.vel[components] = 0
        ps.force_resultant[components] = 0
        ps.params['unpinned'][self._pin_indices] = False


def _spring_edge_value(verts, first, second, rest, stiffness, limits,
                       use_clamp, tension_only, edge):
    # prange can supply uint64; mixed signed/unsigned ternaries otherwise
    # promote array indices to float64 in Numba.
    edge = np.int64(edge)
    a, b = first[edge], second[edge]
    dx = verts[a, 0] - verts[b, 0]
    dy = verts[a, 1] - verts[b, 1]
    dz = verts[a, 2] - verts[b, 2]
    distance = sqrt(dx * dx + dy * dy + dz * dz)
    extension = distance - rest[0 if len(rest) == 1 else edge]
    if use_clamp:
        limit = limits[0 if len(limits) == 1 else edge]
        extension = np.minimum(np.maximum(extension, -limit), limit)

    if tension_only:
        extension = np.maximum(extension, 0.0)
    denominator = distance if distance != 0.0 else 1.0
    strength = extension * stiffness[0 if len(stiffness) == 1 else edge]
    fx = (dx / denominator) * strength
    fy = (dy / denominator) * strength
    fz = (dz / denominator) * strength
    return fx, fy, fz


def _accumulate_spring_forces(verts, first, second, rest, stiffness, limits,
                              use_clamp, resultant, contributions, tension_only=False):
    for edge in range(len(first)):
        a = first[edge]
        fx, fy, fz = _spring_edge_value(verts,first,second,rest,stiffness,limits,
                                       use_clamp,tension_only,edge)
        resultant[a, 0] -= fx
        resultant[a, 1] -= fy
        resultant[a, 2] -= fz
        contributions[edge, 0] = fx
        contributions[edge, 1] = fy
        contributions[edge, 2] = fz

    # NumPy subtracts all first endpoints before adding the second endpoints.
    # Preserve that order for vertices shared by several springs.
    for edge in range(len(second)):
        b = second[edge]
        resultant[b, 0] += contributions[edge, 0]
        resultant[b, 1] += contributions[edge, 1]
        resultant[b, 2] += contributions[edge, 2]


if numba is not None and not numba.config.DISABLE_JIT:
    _spring_edge_value = numba.extending.register_jitable(_spring_edge_value)
    _accumulate_spring_forces_numba = numba.njit(cache=True, boundscheck=True)(
        _accumulate_spring_forces)
else:
    _accumulate_spring_forces_numba = None


def _spring_vertex_adjacency(first, second, count):
    """Stable grouping of all first endpoints followed by all second endpoints."""
    ids=np.concatenate((first,second)).astype(np.intp,copy=False)
    if np.any(ids < -count) or np.any(ids >= count):
        raise IndexError("Spring vertex index out of range")
    ids=np.where(ids<0,ids+count,ids)
    order=np.argsort(ids,kind='stable')
    offsets=np.r_[0,np.cumsum(np.bincount(ids,minlength=count),dtype=np.intp)]
    return offsets,order


_springs_parallel = None
if numba is not None and not numba.config.DISABLE_JIT:
    @numba.njit(cache=True,parallel=True,boundscheck=True)
    def _springs_parallel(verts,first,second,rest,stiffness,limits,use_clamp,
                          tension_only,offsets,incidences,resultant,contributions):
        n=len(first)
        for edge in numba.prange(n):
            fx,fy,fz=_spring_edge_value(verts,first,second,rest,stiffness,limits,
                                        use_clamp,tension_only,edge)
            contributions[edge,0]=fx
            contributions[edge,1]=fy
            contributions[edge,2]=fz
        for vertex in numba.prange(len(resultant)):
            for j in range(offsets[vertex],offsets[vertex+1]):
                incidence=incidences[j]
                if incidence<n:
                    for axis in range(3):
                        resultant[vertex,axis]-=contributions[incidence,axis]
                else:
                    for axis in range(3):
                        resultant[vertex,axis]+=contributions[incidence-n,axis]


class SvSpringsForce():
    def __init__(self, springs, spring_k, fixed_len, clamp, use_fix_len, use_numba=True, tension_only=False):
        self.springs = np.array(springs)
        self.spring_k = np.array(spring_k)
        self.use_fix_len = use_fix_len
        self.use_numba = use_numba
        self.tension_only = tension_only
        self.fixed_len = fixed_len
        self.dist_rest = fixed_len
        self.clamp = np.array(clamp)
        self.use_clamp = np.any(self.clamp > 0)

    def setup(self, ps):
        if not self.springs.size:
            self.springs = np.empty((0, 2), dtype=np.intp)
        if self.use_fix_len or self.fixed_len[0] > 0:
            self.dist_rest = self.fixed_len
            self.clamp_distance = self.dist_rest * self.clamp
        else:
            self.dist_rest = calc_rest_length(ps.verts, self.springs)
            self.clamp_distance = self.dist_rest * self.clamp

        self._numba_parameters = None
        self._numba_ready = False
        self._serial_ready = False
        self._parallel_ready = None
        self._spring_adjacency = None
        self._spring_vertex_count = None
        self._parallel_steps = 0
        if self.use_numba and _accumulate_spring_forces_numba is not None:
            parameters = [np.asarray(value) for value in
                          (self.dist_rest, self.spring_k, self.clamp_distance)]
            if all(value.ndim == 1 and value.size in (1, len(self.springs))
                   and value.dtype.kind in "bifu" and value.dtype.itemsize <= 8
                   for value in parameters):
                self._numba_parameters = tuple(
                    np.ascontiguousarray(value, dtype=np.float64) for value in parameters)
                self._spring_contributions = np.empty((len(self.springs), 3), dtype=np.float64)

        self._id0, self._id1 = self.springs.T

    def add(self, ps):

        id0 = self._id0
        id1 = self._id1

        # Other dtypes and broadcasting shapes keep NumPy's existing semantics.
        if (self._numba_parameters is not None
                and self.springs.dtype.kind in "iu"
                and ps.verts.ndim == 2 and ps.verts.shape[1] == 3
                and ps.verts.dtype == np.float64):
            rest, stiffness, limits = self._numba_parameters
            arguments = (
                ps.verts, id0, id1, rest, stiffness, limits,
                self.use_clamp, ps.force_resultant, self._spring_contributions,
                self.tension_only)
            threads = numba.get_num_threads()
            # Adjacency setup costs roughly 25-35 warm iterations in CI.
            # Delay it until a sustained simulation has demonstrated reuse.
            if (self._parallel_ready is not False and 2 <= threads <= 8
                    and len(id0) >= max(4096,1024*threads)
                    and ps.verts.shape == ps.force_resultant.shape
                    and ps.force_resultant.dtype == np.float64
                    and ps.force_resultant.flags.c_contiguous
                    and ps.force_resultant.flags.writeable
                    and not np.may_share_memory(ps.verts,ps.force_resultant)
                    and len(ps.verts) <= 2*len(id0)):
                self._parallel_steps += 1
                if self._parallel_steps >= 32:
                    if self._spring_vertex_count != len(ps.verts):
                        self._spring_adjacency = _spring_vertex_adjacency(id0,id1,len(ps.verts))
                        self._spring_vertex_count = len(ps.verts)
                    parallel_args=(*arguments[:7],self.tension_only,*self._spring_adjacency,
                                   ps.force_resultant,self._spring_contributions)
                    if self._parallel_ready is None:
                        self._parallel_ready = _compile_numba(_springs_parallel,parallel_args)
                    if self._parallel_ready:
                        _springs_parallel(*parallel_args)
                        self._numba_ready = True
                        return
            if not self._serial_ready:
                self._serial_ready = _compile_numba(_accumulate_spring_forces_numba, arguments)
                if not self._serial_ready:
                    self._numba_parameters = None
            if self._serial_ready:
                _accumulate_spring_forces_numba(*arguments)
                self._numba_ready = True
                return

        dif_v = ps.verts[id0, :] - ps.verts[id1, :]
        dist = np.linalg.norm(dif_v, axis=1)

        if self.use_clamp:
            dif_l = np.clip(dist - self.dist_rest, -self.clamp_distance, self.clamp_distance)
        else:
            dif_l = dist - self.dist_rest
        if self.tension_only:
            dif_l = np.maximum(dif_l, 0.0)
        dist[dist == 0] = 1

        dif_v /= dist[:, np.newaxis]
        force = dif_v * (dif_l * self.spring_k)[:, np.newaxis]

        np.subtract.at(ps.force_resultant, id0, force)
        np.add.at(ps.force_resultant, id1, force)


def _edge_angle_value(verts,center,pairs,rest,stiffness,i):
    a, b = pairs[i, 0], pairs[i, 1]
    x = verts[a, 0] - verts[center, 0]
    y = verts[a, 1] - verts[center, 1]
    z = verts[a, 2] - verts[center, 2]
    u = verts[b, 0] - verts[center, 0]
    v = verts[b, 1] - verts[center, 1]
    w = verts[b, 2] - verts[center, 2]
    length = sqrt(x*x + y*y + z*z)
    other = sqrt(u*u + v*v + w*w)
    if length == 0.0:
        length = 1.0
    if other == 0.0:
        other = 1.0
    x, y, z = x/length, y/length, z/length
    u, v, w = u/other, v/other, w/other
    angle = np.arccos(np.minimum(1.0, np.maximum(-1.0, x*u+y*v+z*w)))
    scale = (rest[i] - angle) * stiffness[i] * 0.5
    return (x+u)*scale,(y+v)*scale,(z+w)*scale


def _accumulate_edge_angles(verts, targets, pairs, rest, stiffness, resultant):
    for i in range(len(targets)):
        center=targets[i]
        fx,fy,fz=_edge_angle_value(verts,center,pairs,rest,stiffness,i)
        resultant[center,0]+=fx
        resultant[center,1]+=fy
        resultant[center,2]+=fz


def _edge_angle_adjacency(targets,count):
    if np.any(targets < 0) or np.any(targets >= count):
        raise IndexError("Edge angle target out of range")
    order=np.argsort(targets,kind='stable')
    offsets=np.r_[0,np.cumsum(np.bincount(targets,minlength=count),dtype=np.intp)]
    return offsets,order


def _polygon_angle_normals(verts,polygons,normals,first,last):
    for i in range(first,last):
        a,b,c = polygons[i,0],polygons[i,1],polygons[i,2]
        x,y,z = verts[b,0]-verts[a,0],verts[b,1]-verts[a,1],verts[b,2]-verts[a,2]
        u,v,w = verts[c,0]-verts[a,0],verts[c,1]-verts[a,1],verts[c,2]-verts[a,2]
        nx,ny,nz = y*w-z*v,z*u-x*w,x*v-y*u
        length = sqrt(nx*nx+ny*ny+nz*nz)
        normals[i,0],normals[i,1],normals[i,2] = nx/length,ny/length,nz/length


def _polygon_angle_contributions(normals,adjacent,rest,stiffness,contributions,first,last):
    for i in range(first,last):
        a,b = adjacent[i,0],adjacent[i,1]
        x,y,z = normals[a,0],normals[a,1],normals[a,2]
        u,v,w = normals[b,0],normals[b,1],normals[b,2]
        angle = np.arccos(np.minimum(1.0, np.maximum(-1.0, x*u+y*v+z*w)))
        scale = (rest[i]-angle)*stiffness[i]*0.5
        contributions[i,0] = (x+u)*scale
        contributions[i,1] = (y+v)*scale
        contributions[i,2] = (z+w)*scale


def _accumulate_polygon_angles(verts, polygons, adjacent, edges, rest, stiffness, resultant):
    # As in pols_normals, use the first three vertices even for quads/n-gons.
    normals=np.empty((len(polygons),3),dtype=np.float64)
    _polygon_angle_normals(verts,polygons,normals,0,len(polygons))
    contributions=np.empty((len(edges),3),dtype=np.float64)
    _polygon_angle_contributions(normals,adjacent,rest,stiffness,contributions,0,len(edges))
    # Match the two separate np.add.at calls in the reference implementation.
    for endpoint in range(2):
        for i in range(len(edges)):
            target = edges[i,endpoint]
            for axis in range(3):
                resultant[target,axis] += contributions[i,axis]


_edge_angles_numba = _polygon_angles_numba = None
if numba is not None and not numba.config.DISABLE_JIT:
    _edge_angle_value = numba.extending.register_jitable(_edge_angle_value)
    _edge_angles_numba = numba.njit(cache=True, boundscheck=True, error_model="numpy")(_accumulate_edge_angles)
    _polygon_angle_normals = numba.extending.register_jitable(_polygon_angle_normals)
    _polygon_angle_contributions = numba.extending.register_jitable(_polygon_angle_contributions)
    _polygon_angles_numba = numba.njit(cache=True, boundscheck=True, error_model="numpy")(_accumulate_polygon_angles)
HAS_NUMBA_ANGLES = _edge_angles_numba is not None

_edge_angles_parallel=None
if HAS_NUMBA_ANGLES:
    @numba.njit(cache=True,parallel=True,boundscheck=True,error_model="numpy")
    def _edge_angles_parallel(verts,pairs,rest,stiffness,offsets,order,resultant):
        # Each worker owns a vertex; incident angle contributions are
        # evaluated in their original order, without scatter races.
        for center in numba.prange(len(resultant)):
            for slot in range(offsets[center],offsets[center+1]):
                i=order[slot]
                fx,fy,fz=_edge_angle_value(verts,center,pairs,rest,stiffness,i)
                resultant[center,0]+=fx
                resultant[center,1]+=fy
                resultant[center,2]+=fz



_polygon_angles_parallel=None
if HAS_NUMBA_ANGLES:
    @numba.njit(cache=True,parallel=True,boundscheck=True,error_model="numpy")
    def _polygon_angles_parallel(verts,polygons,adjacent,rest,stiffness,offsets,incidences,resultant):
        normals=np.empty((len(polygons),3),dtype=np.float64)
        contributions=np.empty((len(adjacent),3),dtype=np.float64)
        block_size=128
        for block in numba.prange((len(normals)+block_size-1)//block_size):
            first=block*block_size
            _polygon_angle_normals(verts,polygons,normals,first,min(first+block_size,len(normals)))
        for block in numba.prange((len(contributions)+block_size-1)//block_size):
            first=block*block_size
            _polygon_angle_contributions(normals,adjacent,rest,stiffness,contributions,
                                         first,min(first+block_size,len(contributions)))
        for vertex in numba.prange(len(resultant)):
            for j in range(offsets[vertex],offsets[vertex+1]):
                edge=incidences[j]%len(contributions)
                for axis in range(3):
                    resultant[vertex,axis]+=contributions[edge,axis]



class _AngleAcceleration:
    def _prepare_angle_kernel(self, rest, count):
        self._numba_ready = False
        self._angle_parameters = None
        if not self.use_numba or not HAS_NUMBA_ANGLES or not count:
            return
        arrays = (np.asarray(rest), self.spring_k)
        # Keep existing NumPy broadcasting/error behavior for unusual inputs.
        if any(a.ndim != 1 or a.size not in (1,count)
               or a.dtype.kind not in "bifu" for a in arrays):
            return
        self._angle_parameters = tuple(
            np.array(np.broadcast_to(a,(count,)),dtype=np.float64,copy=True)
            for a in arrays)

    def _add_angle_kernel(self, ps, kernel, topology):
        if (self._angle_parameters is None or ps.verts.shape != (ps.v_len,3)
                or ps.force_resultant.shape != ps.verts.shape
                or ps.verts.dtype != np.float64 or ps.force_resultant.dtype != np.float64
                or not ps.force_resultant.flags.writeable
                or np.may_share_memory(ps.verts,ps.force_resultant)):
            return False
        arguments = (ps.verts,*topology,*self._angle_parameters,ps.force_resultant)
        if not self._numba_ready:
            self._numba_ready = _compile_numba(kernel,arguments)
            if not self._numba_ready:
                self._angle_parameters = None
                return False
        kernel(*arguments)
        return True


class SvPolygonsAngleForce(_AngleAcceleration):
    def __init__(self, polygons, polygons_k, fixed_angle, use_fix_angle, use_numba=True):
        self.polygons = np.array(polygons)
        self.spring_k = np.array(polygons_k)
        self.use_fix_angle = use_fix_angle
        self.use_numba = use_numba
        self.fixed_angle = fixed_angle
        self.rest_angles = np.array(fixed_angle)
        self.edges = polygons_to_edges_np([polygons], True, False)[0]
        e_sorted = [sorted(e) for e in self.edges]
        edge_map = {}
        for idx, edge in enumerate(e_sorted):
            edge_map.setdefault(tuple(edge), idx)
        ad_faces = [[] for e in self.edges]
        for idp, pol in enumerate(polygons):
            for i, a in enumerate(pol):
                b = pol[(i + 1) % len(pol)]
                idx = edge_map.get((min(a, b), max(a, b)))
                if idx is not None:
                    ad_faces[idx].append(idp)

        self.adjacent_faces = ad_faces
        valid_adjecent_faces = []
        valid_edges = []
        for idx, edg in enumerate(self.adjacent_faces):
            if len(edg) > 1:
                faces_idx = [edg[0], edg[1]]
                valid_adjecent_faces.append(faces_idx)
                valid_edges.append(e_sorted[idx])
        self.np_adjecent_faces = np.asarray(valid_adjecent_faces, dtype=np.intp).reshape(-1, 2)
        self.valid_edges = np.asarray(valid_edges, dtype=np.intp).reshape(-1, 2)

    def setup(self, ps):
        if not self.use_fix_angle:
            pol_v = ps.verts[self.polygons, :]
            pols_normal = pols_normals(pol_v, 1)
            dot_p = np_dot(pols_normal[self.np_adjecent_faces[:, 0]], pols_normal[self.np_adjecent_faces[:, 1]])
            rest_angles = np.arccos(np.clip(dot_p, -1.0, 1.0))

            self.rest_angles = rest_angles
        self._prepare_angle_kernel(self.rest_angles,len(self.valid_edges))
        self._polygon_parallel_ready=None
        self._polygon_adjacency=None
        self._polygon_parallel_count=None
        self._polygon_parallel_steps=0

    def _try_parallel(self,ps):
        if (self._angle_parameters is None or _polygon_angles_parallel is None
                or self._polygon_parallel_ready is False
                or ps.verts.shape!=(ps.v_len,3) or ps.verts.dtype!=np.float64
                or ps.force_resultant.shape!=ps.verts.shape
                or ps.force_resultant.dtype!=np.float64
                or not ps.force_resultant.flags.c_contiguous
                or not ps.force_resultant.flags.writeable
                or np.may_share_memory(ps.verts,ps.force_resultant)):
            return False
        threads=numba.get_num_threads()
        if not (2<=threads<=8 and len(self.valid_edges)>=max(4096,1024*threads)
                and ps.v_len<=2*len(self.valid_edges)):
            return False
        self._polygon_parallel_steps+=1
        if self._polygon_parallel_steps<8:
            return False
        if self._polygon_parallel_count!=ps.v_len:
            self._polygon_adjacency=_spring_vertex_adjacency(
                self.valid_edges[:,0],self.valid_edges[:,1],ps.v_len)
            self._polygon_parallel_count=ps.v_len
        args=(ps.verts,self.polygons,self.np_adjecent_faces,*self._angle_parameters,
              *self._polygon_adjacency,ps.force_resultant)
        if self._polygon_parallel_ready is None:
            self._polygon_parallel_ready=_compile_numba(_polygon_angles_parallel,args)
        if self._polygon_parallel_ready:
            _polygon_angles_parallel(*args)
            return True
        return False

    def add(self, ps):
        if self._try_parallel(ps):
            return
        if self._add_angle_kernel(ps,_polygon_angles_numba,
                                  (self.polygons,self.np_adjecent_faces,self.valid_edges)):
            return
        pol_v = ps.verts[self.polygons, :]
        pols_normal = pols_normals(pol_v, 1)
        v1 = pols_normal[self.np_adjecent_faces[:, 0]]
        v2 = pols_normal[self.np_adjecent_faces[:, 1]]

        act_angles = np.arccos(np.clip(np_dot(v1, v2), -1.0, 1.0))
        average_vector = (v1 + v2)/2

        force = average_vector * ((self.rest_angles - act_angles) * self.spring_k)[:, np.newaxis]

        np.add.at(ps.force_resultant, self.valid_edges[:, 0], force)
        np.add.at(ps.force_resultant, self.valid_edges[:, 1], force)


class SvEdgesAngleForce(_AngleAcceleration):
    def __init__(self, springs, spring_k, fixed_angle, use_fix_angle, use_numba=True):
        self.springs = np.array(springs)
        self.spring_k = np.array(spring_k)
        self.use_fix_angle = use_fix_angle
        self.use_numba = use_numba
        self.fixed_angle = fixed_angle
        self.rest_ang = fixed_angle

    def setup(self, ps):
        rel=[[] for i in range(ps.v_len)]
        for (e0, e1) in self.springs:
            rel[e0].append(e1)
            rel[e1].append(e0)
        target_v = []
        rel_idx = []
        for idx, neighbors in enumerate(rel):
            if len(neighbors) == 2:
                target_v.append(idx)
                rel_idx.append(neighbors)
            elif len(neighbors) > 2:
                for first, second in zip(neighbors, neighbors[1:] + neighbors[:1]):
                    target_v.append(idx)
                    rel_idx.append([first, second])
        self.target_v = np.asarray(target_v, dtype=np.intp)
        self.rel_idx = np.asarray(rel_idx, dtype=np.intp).reshape(-1, 2)
        if self.use_fix_angle or self.fixed_angle[0] > 0:
            self.rest_ang = self.fixed_angle
        else:
            centers = ps.verts[self.target_v]
            self.rest_ang = angle_between(
                ps.verts[self.rel_idx[:, 0]] - centers,
                ps.verts[self.rel_idx[:, 1]] - centers)
        self._prepare_angle_kernel(self.rest_ang,len(self.target_v))
        self._edge_parallel_ready=None
        self._edge_adjacency=None
        self._edge_parallel_count=None
        self._edge_parallel_steps=0

    def _try_parallel(self,ps):
        if (self._angle_parameters is None or _edge_angles_parallel is None
                or self._edge_parallel_ready is False
                or ps.verts.shape!=(ps.v_len,3) or ps.verts.dtype!=np.float64
                or ps.force_resultant.shape!=ps.verts.shape
                or ps.force_resultant.dtype!=np.float64
                or not ps.force_resultant.flags.c_contiguous
                or not ps.force_resultant.flags.writeable
                or np.may_share_memory(ps.verts,ps.force_resultant)):
            return False
        threads=numba.get_num_threads()
        if not (2<=threads<=8 and len(self.target_v)>=max(4096,1024*threads)
                and ps.v_len<=2*len(self.target_v)):
            return False
        self._edge_parallel_steps+=1
        if self._edge_parallel_steps<8:
            return False
        if self._edge_parallel_count!=ps.v_len:
            self._edge_adjacency=_edge_angle_adjacency(self.target_v,ps.v_len)
            self._edge_parallel_count=ps.v_len
        args=(ps.verts,self.rel_idx,*self._angle_parameters,
              *self._edge_adjacency,ps.force_resultant)
        if self._edge_parallel_ready is None:
            self._edge_parallel_ready=_compile_numba(_edge_angles_parallel,args)
        if self._edge_parallel_ready:
            _edge_angles_parallel(*args)
            # _numba_ready tracks serial compilation in the parent class.
            return True
        return False

    def add(self, ps):
        if self._try_parallel(ps):
            return
        if self._add_angle_kernel(ps,_edge_angles_numba,(self.target_v,self.rel_idx)):
            return


        vs = ps.verts[self.target_v, :]
        v1_u = unit_vector(ps.verts[self.rel_idx[:,0]] - vs)
        v2_u = unit_vector(ps.verts[self.rel_idx[:,1]] - vs)
        act_ang = np.arccos(np.clip(np_dot(v1_u, v2_u), -1.0, 1.0))


        average_vector = (v1_u + v2_u)/2
        f = average_vector * ((self.rest_ang - act_ang)*self.spring_k)[:, np.newaxis]
        np.add.at(ps.force_resultant, self.target_v, f)


class SvTimedForce():
    def __init__(self, force, start, end):

        self.force = force
        self.start = start
        self.end = end
        if hasattr(force,'size_changer'):
            self.size_changer = True
        if hasattr(force,'pin_force'):
            self.pin_force = True
            self.use_pins_goal = force.use_pins_goal

    def setup(self, ps):
        if hasattr(self, 'pin_force') and not (self.start <= ps.iteration < self.end):
            velocity = ps.vel.copy()
            self.force.setup(ps)
            ps.vel[:] = velocity
        else:
            self.force.setup(ps)


    def add(self, ps):
        iteration = ps.iteration
        if self.end > iteration >= self.start:

            self.force.add(ps)


class SvObstaclesBVHForce():
    def __init__(self, verts, pols, absorption):


        bvh_safe_check(verts, pols)
        self.bvh = BVHTree.FromPolygons(verts, pols, all_triangles=False, epsilon=0.0)
        self.absorption = 1 - max(min(absorption[0],1),0)

    def setup(self, ps):
        self.nearest = np.zeros(ps.verts.shape, dtype=np.float64)
        self.normals = np.zeros(ps.verts.shape, dtype=np.float64)
        self.distance = np.zeros(len(ps.verts), dtype=np.float64)

    def find_nearest(self, verts):
        v_nearest = self.nearest
        v_normals = self.normals
        v_dist = self.distance
        for v, near, norm, idx in zip(verts, v_nearest, v_normals, range(len(verts))):
            nearest, normal, _, distance = self.bvh.find_nearest(v)

            near[0] = nearest[0]
            near[1] = nearest[1]
            near[2] = nearest[2]
            norm[0] = normal[0]
            norm[1] = normal[1]
            norm[2] = normal[2]
            v_dist[idx] = distance

    def add(self, ps):

        self.find_nearest(ps.verts)
        mask = self.distance < ps.rads
        outer_mask = np_dot(self.nearest[mask] - ps.verts[mask], self.normals[mask]) >= 0
        sign = np.ones(outer_mask.shape, dtype=np.int32)
        sign[outer_mask] = -1
        ps.verts[mask] = self.nearest[mask] + self.normals[mask] * ps.rads[mask, np.newaxis] * sign[:, np.newaxis]
        ps.vel[mask] = reflect(ps.vel[mask], self.normals[mask]) * self.absorption
        ps.force_resultant[mask] = reflect(ps.force_resultant[mask], self.normals[mask]) * self.absorption


def _inflate_face_rows(verts, corners, offsets, magnitude, contributions, first, last):
    # Preserve the historical area convention: project onto the already
    # magnitude-scaled normal, and round each cross product to float32.
    for i in range(first,last):
        start,end = offsets[i],offsets[i+1]
        a,b,c = corners[start],corners[start+1],corners[start+2]
        x,y,z = verts[b,0]-verts[a,0],verts[b,1]-verts[a,1],verts[b,2]-verts[a,2]
        u,v,w = verts[c,0]-verts[a,0],verts[c,1]-verts[a,1],verts[c,2]-verts[a,2]
        nx,ny,nz = y*w-z*v,z*u-x*w,x*v-y*u
        length = sqrt(nx*nx+ny*ny+nz*nz)
        nx,ny,nz = nx/length*magnitude[i,0],ny/length*magnitude[i,1],nz/length*magnitude[i,2]
        sx=sy=sz=np.float32(0.)
        for k in range(start,end):
            a=corners[k]
            b=corners[k+1] if k+1<end else corners[start]
            x,y,z=verts[a,0],verts[a,1],verts[a,2]
            u,v,w=verts[b,0],verts[b,1],verts[b,2]
            sx=np.float32(sx+np.float32(y*w-z*v))
            sy=np.float32(sy+np.float32(z*u-x*w))
            sz=np.float32(sz+np.float32(x*v-y*u))
        area=abs((sx*nx+sy*ny+sz*nz)/2.)
        contributions[i,0]=nx*area
        contributions[i,1]=ny*area
        contributions[i,2]=nz*area


def _inflate_faces(verts, corners, offsets, magnitude, targets, face_ids, resultant):
    contributions = np.empty((len(offsets)-1,3),dtype=np.float64)
    _inflate_face_rows(verts,corners,offsets,magnitude,contributions,0,len(contributions))
    # The reference visits all faces for corner 0, then corner 1, etc.
    for j in range(len(targets)):
        target,face=targets[j],face_ids[j]
        for axis in range(3):
            resultant[target,axis]+=contributions[face,axis]


_inflate_numba = _inflate_parallel = None
if numba is not None and not numba.config.DISABLE_JIT:
    _inflate_face_rows = numba.extending.register_jitable(_inflate_face_rows)
    _inflate_numba = numba.njit(cache=True,boundscheck=True,error_model="numpy")(_inflate_faces)

    @numba.njit(cache=True,parallel=True,boundscheck=True,error_model="numpy")
    def _inflate_parallel(verts,corners,offsets,magnitude,vertex_offsets,vertex_faces,resultant):
        # Distinct face contributions, then distinct vertex rows. The order
        # of additions within each vertex is unchanged from the serial path.
        contributions=np.empty((len(offsets)-1,3),dtype=np.float64)
        block_size=128
        for block in numba.prange((len(contributions)+block_size-1)//block_size):
            first=block*block_size
            _inflate_face_rows(verts,corners,offsets,magnitude,contributions,
                               first,min(first+block_size,len(contributions)))
        for i in numba.prange(len(resultant)):
            for j in range(vertex_offsets[i],vertex_offsets[i+1]):
                face=vertex_faces[j]
                for axis in range(3):
                    resultant[i,axis]+=contributions[face,axis]

HAS_NUMBA_INFLATE = _inflate_numba is not None


def _inflate_vertex_adjacency(targets,face_ids,count):
    """Stable grouping retains the reference scatter order for each vertex."""
    if np.any(targets < -count) or np.any(targets >= count):
        raise IndexError("Inflate Force vertex index out of range")
    ids=np.where(targets<0,targets+count,targets)
    order=np.argsort(ids,kind='stable')
    offsets=np.r_[0,np.cumsum(np.bincount(ids,minlength=count),dtype=np.intp)]
    return offsets,face_ids[order]


class SvInflateForce():
    def __init__(self, pols, inflate, use_numba=True):
        self.use_numba=use_numba
        self.inflate=inflate
        self.pols_sides=np.asarray([len(p) for p in pols],dtype=np.intp)
        self.pols_side_max=int(self.pols_sides.max()) if len(pols) else 0
        self.p_regular=bool(np.all(self.pols_sides==self.pols_side_max))
        if len(pols) and np.any(self.pols_sides<3):
            raise ValueError("Inflate Force requires polygons with at least three vertices")
        self.offsets=np.r_[0,np.cumsum(self.pols_sides)]
        self.corners=np.asarray([v for p in pols for v in p],dtype=np.intp)
        # Precompute the original scatter order without padding variable faces.
        order=np.argsort(np.concatenate([np.arange(k) for k in self.pols_sides])
                         if len(pols) else np.empty(0,dtype=np.intp),kind='stable')
        self.targets=self.corners[order]
        self.face_ids=np.repeat(np.arange(len(pols),dtype=np.intp),self.pols_sides)[order]
        self.pols=None

    def setup(self, ps):
        self._numba_ready=False
        self._serial_ready=False
        self._parallel_ready=None
        self._vertex_adjacency=None
        self._vertex_count=None
        self._magnitude=None
        if not self.use_numba or not HAS_NUMBA_INFLATE:
            return
        try:
            self._magnitude=np.array(np.broadcast_to(self.inflate,(len(self.pols_sides),3)),
                                     dtype=np.float64,copy=True)
        except (ValueError,TypeError):
            pass

    def add(self, ps):
        if not len(self.pols_sides):
            return
        if (self._magnitude is not None and ps.verts.shape==(ps.v_len,3)
                and ps.verts.dtype==np.float64 and ps.force_resultant.shape==ps.verts.shape
                and ps.force_resultant.dtype==np.float64 and ps.force_resultant.flags.writeable
                and not np.may_share_memory(ps.verts,ps.force_resultant)):
            args=(ps.verts,self.corners,self.offsets,self._magnitude,
                  self.targets,self.face_ids,ps.force_resultant)
            threads=numba.get_num_threads()
            if (self._parallel_ready is not False and 2 <= threads <= 8
                    and len(self.pols_sides)>=max(4096,1024*threads)
                    and ps.v_len<=4*len(self.targets)
                    and ps.force_resultant.flags.c_contiguous):
                if self._vertex_count!=ps.v_len:
                    self._vertex_adjacency=_inflate_vertex_adjacency(
                        self.targets,self.face_ids,ps.v_len)
                    self._vertex_count=ps.v_len
                parallel_args=(*args[:4],*self._vertex_adjacency,ps.force_resultant)
                if self._parallel_ready is None:
                    self._parallel_ready=_compile_numba(_inflate_parallel,parallel_args)
                if self._parallel_ready:
                    _inflate_parallel(*parallel_args)
                    self._numba_ready=True
                    return
            if not self._serial_ready:
                self._serial_ready=_compile_numba(_inflate_numba,args)
                if not self._serial_ready:
                    self._magnitude=None
            if self._serial_ready:
                _inflate_numba(*args)
                self._numba_ready=True
                return
        # Construct the padded reference only when needed. Explicit cycling
        # also handles ragged polygon lists on modern NumPy.
        if self.pols is None:
            self.pols=np.empty((len(self.pols_sides),self.pols_side_max),dtype=np.intp)
            for i,size in enumerate(self.pols_sides):
                self.pols[i]=np.resize(self.corners[self.offsets[i]:self.offsets[i+1]],
                                       self.pols_side_max)
        pol_v=ps.verts[self.pols,:]
        pols_normal=pols_normals(pol_v,self.inflate)
        if self.p_regular:
            area=calc_area(self.pols_side_max,pol_v,pols_normal)[:,None]
            for i in range(self.pols_side_max):
                np.add.at(ps.force_resultant,self.pols[:,i],pols_normal*area)
        else:
            area=calc_area_var_sides(self.pols_side_max,self.pols_sides,pol_v,pols_normal)[:,None]
            for i in range(self.pols_side_max):
                mask=self.pols_sides>i
                np.add.at(ps.force_resultant,self.pols[mask,i],pols_normal[mask]*area[mask])


def limit_speed(np_vel, max_vel):
    ''''constrain speed magniture'''
    vel_mag = np.linalg.norm(np_vel, axis=1)
    vel_exceded = vel_mag > max_vel
    limits = max_vel if len(max_vel) == 1 else max_vel[vel_exceded, np.newaxis]
    np_vel[vel_exceded] = np_vel[vel_exceded] / vel_mag[vel_exceded, np.newaxis] * limits


def _integrate_particles(verts, vel, force, mass, max_vel, limit_velocity):
    """Advance one solver step while keeping particle data in a single loop."""
    for i in range(len(verts)):
        particle_mass = mass[0 if len(mass) == 1 else i]
        vx = vel[i, 0] + force[i, 0] / particle_mass
        vy = vel[i, 1] + force[i, 1] / particle_mass
        vz = vel[i, 2] + force[i, 2] / particle_mass

        if limit_velocity:
            limit = max_vel[0 if len(max_vel) == 1 else i]
            speed = sqrt(vx * vx + vy * vy + vz * vz)
            if speed > limit:
                vx = vx / speed * limit
                vy = vy / speed * limit
                vz = vz / speed * limit

        vel[i, 0], vel[i, 1], vel[i, 2] = vx, vy, vz
        verts[i, 0] += vx
        verts[i, 1] += vy
        verts[i, 2] += vz
        force[i, 0], force[i, 1], force[i, 2] = 0.0, 0.0, 0.0


_integrate_particles_numba = None
if numba is not None and not numba.config.DISABLE_JIT:
    _integrate_particles_numba = numba.njit(
        cache=True, boundscheck=True, error_model="numpy")(_integrate_particles)

# The node uses the same availability check as the solver.
HAS_NUMBA_INTEGRATION = _integrate_particles_numba is not None


class PulgaSystem():
    '''Store states'''
    verts, rads, vel, density = [[], [], [], []]
    v_len = []
    params = {}
    def __init__(self, init_params, use_numba=True):
        self.params = {}
        self.main_setup(init_params)
        self.use_numba_integration = use_numba and HAS_NUMBA_INTEGRATION
        self._numba_ready = False
        self.mass = self.density * np.power(self.rads, 3)
        self.random_v = []
        self.force_resultant = np.zeros((self.v_len, 3), dtype=np.float64)
        self.index = np.arange(self.v_len)
        self.size_change = False
        self.aware = False
        self.iteration = 0
        self.aware = False
        self.pinned = False
        self.goal_pins = True
        self.relations = lambda: None
        self.relations.needed = {}
        self._verlet_pairs = VerletPairCache()
        self._bounded_relations = None
        for force in self.forces:
            if hasattr(force, 'pin_force'):
                self.pinned = True
                self.params['unpinned'] = np.ones(self.v_len, dtype=np.bool_)
                if force.use_pins_goal:
                    self.goal_pins = True
                    break
        if self.pinned:
            self.params["Pins Reactions"] = np.zeros(self.verts.shape, dtype=np.float64)
        else:
            self.params["Pins Reactions"] = np.array([[]])
            self.params['unpinned'] = True

        for force in self.forces:
            if hasattr(force, 'size_changer'):
                self.size_change = True


    def relations_setup(self):
        # Only known exhaustive force combinations may bypass the shared
        # quadratic arrays; external/custom and mixed engines keep the reference.
        supported=(SvCollisionForce,SvFitForce,SvFitForceMk2,SvAlignForce,SvAttractionForce)
        local=(SvWorldForce,SvWorldForceMk2,SvDragForce,SvPinForce,SvSpringsForce,
               SvInflateForce,SvEdgesAngleForce,SvPolygonsAngleForce,SvRandomForce)
        minimum=(_BOUNDED_RELATION_MIN_PARTICLES if self.use_numba_integration
                 else _BOUNDED_RELATION_NUMPY_MIN_PARTICLES)
        if (self.v_len>=minimum
                and 'indexes' in self.relations.needed
                and self.verts.shape==(self.v_len,3) and self.verts.dtype==np.float64
                and self.rads.shape==(self.v_len,) and self.mass.shape==(self.v_len,)
                and all(type(force) in local or
                        (type(force) in supported and not force.use_kdtree
                         and not force.use_spatial) for force in self.forces)):
            self._bounded_relations=BoundedRelations(self)
            return
        self._bounded_relations=None
        if 'indexes' in self.relations.needed:
            self.relations.indexes = cross_indices3(self.v_len)
        if 'cross_matrix' in self.relations.needed:
            self.relations.result = np.zeros((self.v_len, self.v_len, 3), dtype=np.float64)
        if not self.size_change:
            if 'sum_rad' in self.relations.needed:
                self.relations.sum_rad = self.rads[self.relations.indexes[:, 0]] + self.rads[self.relations.indexes[:, 1]]
            if 'mass_product' in self.relations.needed:
                self.relations.mass_product = self.mass[self.relations.indexes[:, 0]] * self.mass[self.relations.indexes[:, 1]]

    def relations_update(self):
        if self._bounded_relations is not None:
            self._bounded_relations.snapshot(self)
            return
        if 'max_radius' in self.relations.needed:
            self.relations.max_radius = np.amax(self.rads)
        if 'kd_tree' in self.relations.needed:
            self.relations.kd_tree = scipy.spatial.cKDTree(self.verts)
        if 'spatial_tree' in self.relations.needed:
            self.relations.spatial = SimpleNamespace(
                kd_tree=SpatialPairQuery(self.verts,self._verlet_pairs))
        if 'spatial_collisions' in self.relations.needed:
            spatial = self.relations.spatial
            indexes = spatial.kd_tree.query_pairs(r=self.relations.max_radius*2)
            spatial.kd_indexes = indexes
            if len(indexes) > 0:
                spatial.kd_dif_v, spatial.kd_dist = _relation_geometry(self,indexes)
                spatial.kd_sum_rad = self.rads[indexes[:, 0]] + self.rads[indexes[:, 1]]
                spatial.kd_mask = spatial.kd_dist < spatial.kd_sum_rad
        if 'kd_collisions' in self.relations.needed:
            indexes = self.relations.kd_tree.query_pairs(r=self.relations.max_radius*2, output_type='ndarray')
            self.relations.kd_indexes = indexes
            if len(indexes) > 0:
                self.relations.kd_dif_v, self.relations.kd_dist = _relation_geometry(self,indexes)
                self.relations.kd_sum_rad = self.rads[indexes[:, 0]] + self.rads[indexes[:, 1]]
                self.relations.kd_mask = self.relations.kd_dist < self.relations.kd_sum_rad
        if self.size_change:
            if 'sum_rad' in self.relations.needed:
                self.relations.sum_rad = self.rads[self.relations.indexes[:, 0]] + self.rads[self.relations.indexes[:, 1]]
            if 'mass_product' in self.relations.needed:
                self.relations.mass_product = self.mass[self.relations.indexes[:, 0]] * self.mass[self.relations.indexes[:, 1]]


        if 'dif_v' in self.relations.needed and 'dist' in self.relations.needed:
            self.relations.dif_v, self.relations.dist = _relation_geometry(self,self.relations.indexes)
        else:
            if 'dif_v' in self.relations.needed:
                self.relations.dif_v = self.verts[self.relations.indexes[:, 0], :] - self.verts[self.relations.indexes[:, 1], :]
            if 'dist' in self.relations.needed:
                self.relations.dist = np.linalg.norm(self.relations.dif_v, axis=1)
        if 'collide' in self.relations.needed or 'attract_mask' in self.relations.needed:
            self.relations.mask = self.relations.sum_rad > self.relations.dist
            self.relations.index_inter = self.relations.indexes[self.relations.mask]
        if 'collide' in self.relations.needed:
            self.relations.some_collisions = len(self.relations.index_inter) > 0
        if 'attract_mask' in self.relations.needed:
            self.relations.attract_mask = np.invert(self.relations.mask)

        if 'dist_cor' in self.relations.needed or 'normal_v' in self.relations.needed:
            self.relations.dist_cor = np.clip(self.relations.dist, 1e-6, 1e4)

        if 'normal_v' in self.relations.needed:
            self.relations.normal_v = self.relations.dif_v / self.relations.dist_cor[:, np.newaxis]
        if 'cross_matrix' in self.relations.needed:
            self.relations.result[:] = 0

    def main_setup(self, local_params):
        '''prepare main data'''
        params = self.params
        initial_pos, _, rads_in, initial_vel, max_vel, density, forces = local_params
        self.forces = forces
        self.verts = np.array(initial_pos)
        self.rads = np.array(rads_in, dtype=np.float64)
        self.vel = np.array(initial_vel, dtype=np.float64)
        self.v_len = len(self.verts)
        params['max_vel'] = np.array(max_vel)
        self.rads, self.vel = numpy_fit_long_repeat([self.rads, self.vel], self.v_len)

        if len(params['max_vel']) > 1:
            params['max_vel'] = numpy_fit_long_repeat([params['max_vel']], self.v_len)[0]

        self.density = np.array(density)
        self._limit_velocity = bool(np.any(params['max_vel']))

        if len(density) > 1:
            self.density = numpy_fit_long_repeat([self.density], self.v_len)[0]

    def hard_update(self, cache):
        '''replace verts, rads and vel (in NumPy)'''

        size_change = self.size_change
        verts, rads, vel, react = cache
        if len(verts) == self.v_len:

            if self.pinned and self.goal_pins:
                unpinned = self.params['unpinned']
                self.verts[unpinned] = verts[unpinned]
            else:
                self.verts = verts
            self.vel = vel
            if size_change:
                self.rads = rads
                self.mass = self.density * np.power(self.rads, 3)

    def hard_update_list(self, cache):
        '''replace verts, rads and velocity'''
        size_change = self.size_change
        verts, rads, vel, react = cache
        if type(verts) == list:
            if len(verts) == self.v_len:
                if self.pinned and self.goal_pins:
                    unpinned = self.params['unpinned']
                    self.verts[unpinned] = np.array(verts)[unpinned]
                else:
                    self.verts = np.array(verts)
                if size_change:
                    self.rads = np.array(rads)
                    self.mass = self.density * np.power(self.rads, 3)
                self.vel = np.array(vel)
        else:
            self.hard_update(cache)

    def apply_forces(self):
        '''resultant --> acceleration --> speed --> position'''
        acc = self.force_resultant / self.mass[:, np.newaxis]
        self.vel += acc

        if np.any(self.params['max_vel']) > 0:
            limit_speed(self.vel, self.params['max_vel'])

        self.verts += self.vel
        self.force_resultant[:] = 0

    def integrate(self):
        if self.use_numba_integration:
            max_vel = self.params['max_vel']
            limit_velocity = self._limit_velocity
            arrays = (self.verts, self.vel, self.force_resultant)
            xyz_shape = (self.v_len, 3)
            # Keep NumPy's existing semantics for inputs with other data types
            # or broadcasting shapes. Forces can replace arrays during a step.
            if (all(data.shape == xyz_shape and data.dtype == np.float64
                    and data.flags.writeable for data in arrays)
                    and self.mass.dtype == np.float64 and self.mass.ndim == 1
                    and self.mass.size in (1, self.v_len)
                    and max_vel.ndim == 1 and max_vel.size in (1, self.v_len)
                    and max_vel.dtype.kind in "bifu" and max_vel.dtype.itemsize <= 8):
                arguments = (
                    self.verts, self.vel, self.force_resultant, self.mass,
                    max_vel, limit_velocity)
                if not self._numba_ready:
                    self._numba_ready = _compile_numba(_integrate_particles_numba, arguments)
                    if not self._numba_ready:
                        self.use_numba_integration = False
                if self._numba_ready:
                    _integrate_particles_numba(*arguments)
                    return
        self.apply_forces()

    def setup_forces(self):
        for force in self.forces:
            if hasattr(force, 'size_changer'):
                self.size_change = True
                break

        for force in self.forces:
            force.setup(self)
        if self.aware:
            self.relations_setup()

    def iterate(self):
        if self.aware:
            self.relations_update()
        if self.pinned:
            self.params['unpinned'][:] = True
        for force in self.forces:

            force.add(self)
        self.iteration += 1
        self.integrate()


def local_dict(dictionaries, name):
    '''get all related to the name'''
    return [dictionaries[0][name], dictionaries[1][name], dictionaries[2][name]]


def pulga_system_init(parameters, gates, out_lists, cache):
    '''the main function of the engine'''

    ps = PulgaSystem(parameters, use_numba=gates.get("use_numba", True))

    iterations = parameters[1]
    iterations_max = max(iterations)
    iterations_rec = [i-1 for i in iterations]
    out_params = [iterations_rec, ps, gates["output"], out_lists]
    ps.setup_forces()

    if gates["accumulate"] and len(cache) > 0:
        ps.hard_update_list(cache)

    iterate(iterations_max, out_params)

    return ps.verts, ps.rads, ps.vel, ps.params["Pins Reactions"][np.invert(ps.params['unpinned'])]


def iterate(iterations_max, out_params):
    ''' execute repeatedly the defined force map'''
    ps = out_params[1]

    for it in range(iterations_max):
        ps.iterate()
        output_data(it, out_params)


def output_data(it, params):
    '''if is pertinent output the data'''
    iterations_rec, ps, gate, out_lists = params
    record_iteration = it in iterations_rec
    if record_iteration:
        data_out = prepare_output_data(ps, gate)
        record_data(data_out, out_lists)


def prepare_output_data(ps, use_numpy_out):
    '''prepare data to output'''

    if use_numpy_out:
        return [ps.verts.copy(), ps.rads.copy(), ps.vel.copy(),
                ps.params["Pins Reactions"][np.invert(ps.params['unpinned'])].copy()]

    return [ps.verts.tolist(), ps.rads.tolist(), ps.vel.tolist(), ps.params["Pins Reactions"][np.invert(ps.params['unpinned'])].tolist()]


def record_data(data_out, out_lists):
    '''save data to main list'''
    verts_out, rads_out, velocity_out, reactions_out = out_lists
    new_verts, new_rad, new_vel, new_react = data_out
    verts_out.append(new_verts)
    rads_out.append(new_rad)
    velocity_out.append(new_vel)
    reactions_out.append(new_react)
