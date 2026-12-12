# ##### BEGIN GPL LICENSE BLOCK #####
#
#  This program is free software; you can redistribute it and/or
#  modify it under the terms of the GNU General Public License
#  as published by the Free Software Foundation; either version 2
#  of the License, or (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program; if not, write to the Free Software Foundation,
#  Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
#
# ##### END GPL LICENSE BLOCK #####

from math import sin, cos, pi, sqrt, pow
from functools import reduce
from itertools import cycle, chain
from collections import OrderedDict
from numpy import (array as np_array,
                   asarray as np_asarray,
                   newaxis as np_newaxis,
                   cross as np_cross,
                   zeros as np_zeros,
                   empty as np_empty,
                   sqrt as np_sqrt,
                   float64 as np_float64,
                   float32 as np_float32,
                   dot as np_dot,
                   max as np_max,
                   min as np_min)
from numpy.linalg import (norm as np_norm,
                          inv as np_inv)
import bpy
from bpy.props import FloatProperty, EnumProperty, BoolProperty, IntProperty, FloatVectorProperty
from mathutils import Vector, Matrix
from mathutils.geometry import barycentric_transform

from sverchok.node_tree import SverchCustomTreeNode
from sverchok.data_structure import (updateNode,
                                     match_long_repeat,
                                     numpy_list_match_modes,
                                     cycle_for_length, make_repeaters, make_cyclers,
                                     get_data_nesting_level,
                                     rotate_list)

from sverchok.ui.sv_icons import custom_icon
from sverchok.ui.utils import enum_split
from sverchok.utils.sv_bmesh_utils import bmesh_from_pydata, remove_doubles
from sverchok.utils.geom import diameter, LineEquation2D, center
from numpy import concatenate as np_concatenate, ndarray
from sverchok.utils.nodes_mixins.sockets_config import ModifierNode
from sverchok.utils.mesh.adaptive_polygons import triangle_weights, quad_weights, map_patch
from sverchok.utils.mesh.adaptive_polygons_batch import map_patch_batch, auto_z_scale_batch
from sverchok.utils.mesh.adaptive_polygons_topology import join_topology, topology_array
from sverchok.utils.mesh.adaptive_polygons_recipient import prepare_recipient_faces, prepare_vertex_normals
# "coauthor": "Alessandro Zomparelli (sketchesofcode)"

cos_pi_6 = cos(pi/6)
sin_pi_6 = sin(pi/6)
sqrt_3 = sqrt(3)
sqrt_3_6 = sqrt_3/6
sqrt_3_3 = sqrt_3/3
sqrt_3_2 = sqrt_3/2

def join(vertices, edges, faces, output_numpy=False, numpy_topology=False,
         joined_buffer=None):
    """Join independent topology domains, with dense arrays only on request."""
    counts = [len(v) for v in vertices]
    joined_edges = join_topology(edges, counts, numpy_topology, legacy_edges=True) if edges else []
    joined_faces = join_topology(faces, counts, numpy_topology) if faces else []
    if joined_buffer is not None:
        joined_vertices = joined_buffer
    elif output_numpy:
        joined_vertices = np_concatenate([np_asarray(v).reshape(-1, 3) for v in vertices], axis=0)
    elif all(isinstance(v, ndarray) for v in vertices):
        joined_vertices = np_concatenate([v.reshape(-1, 3) for v in vertices], axis=0).tolist()
    else:
        joined_vertices = list(chain.from_iterable(
            v.tolist() if isinstance(v, ndarray) else v for v in vertices))
    return [joined_vertices], [joined_edges] if edges else [], [joined_faces] if faces else []


def matrix_def(triangle):
    '''Creation of Transform matrix from triangle'''
    tri0, tri1, tri2 = triangle[0, :], triangle[1, :], triangle[2, :]
    tri_normal = np_cross(tri1 - tri0, tri2 - tri0)
    magnitude = np_norm(tri_normal)
    tri_area = 0.5 * magnitude
    tri3 = tri0+ (tri_normal / magnitude)* np_sqrt(tri_area)

    transform_matrix = np_zeros([3, 3], dtype=np_float64)
    transform_matrix[0, :] = tri0 - tri3
    transform_matrix[1, :] = tri1 - tri3
    transform_matrix[2, :] = tri2 - tri3

    return transform_matrix, tri3

def prepare_source_data(src_verts):
    '''Create the inverted Transformation Matrix and 4th point of the tetrahedron'''
    matrix_trasform_s, tri3_src = matrix_def(src_verts)
    inverted_matrix_s = np_inv(matrix_trasform_s).T

    return inverted_matrix_s, tri3_src

def prepare_dest_data(dst_verts):
    '''Create Transformation Matrix and 4th point of the tetrahedron'''
    matrix_trasform, tri3_dest = matrix_def(dst_verts)

    return matrix_trasform, tri3_dest

def barycentric_transform_np(verts, src_verts, dst_verts):
    '''NumPy Implementation of a barycentric transform'''

    inverted_matrix_s, tri3_src = prepare_source_data(src_verts)
    matrix_transform_d, tri3_dest = prepare_dest_data(dst_verts)


    barycentric_co = np_dot(inverted_matrix_s, (verts - tri3_src).T)
    cartesian_co = np_dot(barycentric_co.T, matrix_transform_d) + tri3_dest

    return cartesian_co


def donor_by_index(verts_donor, edges_donor, faces_donor, face_data_donor, donor_index, n_faces_recpt):
    verts_donor_m, edges_donor_m, faces_donor_m, face_data_m = [], [], [], []
    for i, idx in zip(range(n_faces_recpt), cycle(donor_index)):
        verts_donor_m.append(verts_donor[idx % len(verts_donor)])
        edges_donor_m.append(edges_donor[idx % len(edges_donor)])
        faces_donor_m.append(faces_donor[idx % len(faces_donor)])
        face_data_m.append(face_data_donor[idx % len(face_data_donor)])

    return verts_donor_m, edges_donor_m, faces_donor_m, face_data_m


DIRECT_BUFFER_MIN_VERTICES = 65536
INDEXED_PATCH_MIN_FACES = 100


class OutputData():
    def __init__(self, node, recipient_faces=0):
        self.recipient_faces = recipient_faces
        self.implementation = node.implementation
        self.verts_out = []
        self.joined_buffer = None
        self.buffer_cursor = 0
        self.buffer_starts = []
        self.pending_patches = {}
        self.pending_vertices = 0
        self.pending_count = 0
        self.output_numpy = node.output_numpy
        self.keep_patch_arrays = node.output_numpy or node.join
        self.numpy_topology = node.output_numpy_topology
        self.weld_backend = node.weld_backend
        self.unit_normals = node.normal_interp_mode == 'SMOOTH'
        self.compiled_backend = None
        self.parallel_backend = node.implementation == 'NumbaParallel'
        if node.implementation in ('Numba', 'NumbaParallel'):
            from sverchok.dependencies import numba
            if numba is not None:
                from sverchok.utils.mesh.adaptive_polygons_numba import map_patch_batch_numba
                self.compiled_backend = map_patch_batch_numba
        self.edges_out = []
        self.faces_out = []
        self.face_data_out = []
        self.vert_recpt_idx_out = []
        self.edge_recpt_idx_out = []
        self.face_recpt_idx_out = []

        weld = node.join and node.remove_doubles
        legacy_weld = weld and self.weld_backend == 'BMESH'
        self.get_edges = node.outputs['Edges'].is_linked or legacy_weld or node.outputs['EdgeRecptIdx'].is_linked
        self.get_faces = (node.outputs['Polygons'].is_linked or legacy_weld or
                          node.outputs['FaceRecptIdx'].is_linked or node.outputs['FaceData'].is_linked or
                          (weld and self.get_edges))
        self.get_face_data = node.outputs['FaceData'].is_linked
        self.get_vert_recpt_idx = node.outputs['VertRecptIdx'].is_linked
        self.get_edge_recpt_idx = node.outputs['EdgeRecptIdx'].is_linked
        self.get_face_recpt_idx = node.outputs['FaceRecptIdx'].is_linked

        self.edges_add = self.edges_out.append
        self.faces_add = self.faces_out.append
        self.face_data_add = self.face_data_out.append
        self.vert_idx_add = self.vert_recpt_idx_out.append
        self.edge_idx_add = self.edge_recpt_idx_out.append
        self.face_idx_add = self.face_recpt_idx_out.append

    def allocate_joined_buffer(self, vertex_count):
        self.joined_buffer = np_empty((vertex_count, 3), dtype=np_float64)

    def reserve_vertices(self, count):
        start = self.buffer_cursor
        end = start + count
        if end > len(self.joined_buffer):
            raise RuntimeError("Adaptive Polygons: joined buffer capacity exceeded")
        self.buffer_cursor = end
        self.buffer_starts.append(start)
        view = self.joined_buffer[start:end]
        self.verts_out.append(view)
        return view

    def verts_add(self, vertices):
        if self.joined_buffer is None:
            self.verts_out.append(vertices)
        else:
            self.reserve_vertices(len(vertices))[:] = vertices

    def use_array_backend(self, mode, donor_vertices):
        if self.implementation == 'Auto':
            return self.recipient_faces >= 100 or donor_vertices > (50 if mode == 'TRI' else 12)
        return self.implementation != 'Mathutils'

    def queue_patch(self, weights, corners, heights, z_scale, z_offset,
                    normals, face_normal, indexed_source=None, source_lengths=None):
        # Bound both patch count and generated vertices. The geometry is copied
        # out of BMesh before queuing, and results keep the original output order.
        if self.pending_count and (self.pending_count >= 2048 or
                                   self.pending_vertices + len(weights) > 262144):
            self.flush_patches()
        source_key = tuple(source_lengths) if source_lengths is not None else None
        key = (id(weights), normals is not None, id(indexed_source), source_key)
        group = self.pending_patches.get(key)
        if group is None:
            group = (weights, heights, [], indexed_source, source_key)
            self.pending_patches[key] = group
        index = len(self.verts_out)
        if self.joined_buffer is None:
            self.verts_out.append(None)
        else:
            self.reserve_vertices(len(weights))
        group[2].append((index, corners, z_scale, z_offset, normals, face_normal))
        self.pending_count += 1
        self.pending_vertices += len(weights)

    def flush_patches(self):
        for weights, heights, patches, indexed_source, source_lengths in self.pending_patches.values():
            if len(patches) == 1 and self.compiled_backend is None:
                index, corners, scale, offset, normals, face_normal = patches[0]
                if indexed_source is not None:
                    gather = list(corners)
                    corners = indexed_source[0][gather]
                    normals = indexed_source[1][gather] if normals is not None else None
                if source_lengths is not None:
                    scale *= auto_z_scale_batch(corners[None, ...], source_lengths)[0]
                result = map_patch(weights, corners, heights * scale + offset,
                                   normals, face_normal, self.unit_normals)
                if self.joined_buffer is not None:
                    self.verts_out[index][:] = result
                else:
                    self.verts_out[index] = result if self.keep_patch_arrays else result.tolist()
                continue
            indices, corners, scales, offsets, normals, face_normals = zip(*patches)
            if indexed_source is not None:
                gather = np_asarray(corners)
                corners = indexed_source[0][gather]
                normals = indexed_source[1][gather] if normals[0] is not None else None
            else:
                normals = normals if normals[0] is not None else None
            if source_lengths is not None:
                scales = np_asarray(scales) * auto_z_scale_batch(corners, source_lengths)
            backend = self.compiled_backend or map_patch_batch
            options = {'parallel': self.parallel_backend and len(patches) > 1} if self.compiled_backend else {}
            # A contiguous run of compatible patches can write directly into
            # its final slice. Interleaved groups retain their original order
            # by copying the bounded temporary into the reserved views.
            direct = self.joined_buffer is not None and all(
                index == indices[0] + i for i, index in enumerate(indices))
            if direct:
                start = self.buffer_starts[indices[0]]
                count = len(indices) * len(weights)
                options['out'] = self.joined_buffer[start:start+count].reshape(
                    len(indices), len(weights), 3)
            result = backend(weights, corners, heights, scales, offsets,
                             normals, face_normals, self.unit_normals, **options)
            if not direct:
                for index, vertices in zip(indices, result):
                    if self.joined_buffer is not None:
                        self.verts_out[index][:] = vertices
                    else:
                        self.verts_out[index] = vertices if self.keep_patch_arrays else vertices.tolist()
        self.pending_patches.clear()
        self.pending_count = self.pending_vertices = 0

    def set_topology_data(self, donor, idx):
        if self.get_edges:
            self.edges_add(donor.edges_i)
        if self.get_faces:
            self.faces_add(donor.faces_i)
        if self.get_face_data:
            self.face_data_add(donor.face_data_i)
        if self.get_vert_recpt_idx:
            self.vert_idx_add([idx] * len(donor.verts_v))
        if self.get_edge_recpt_idx:
            self.edge_idx_add([idx] * len(donor.edges_i))
        if self.get_face_recpt_idx:
            self.face_idx_add([idx] * len(donor.faces_i))

    def add_sigle_face(self, verts, sides_n, recpt_face_idx):
        self.verts_add(verts)
        if self.get_edges:
            self.edges_add([(i, (i + 1)%sides_n) for i in range(sides_n)])
        if self.get_faces:
            self.faces_add([list(range(sides_n))])
        if self.get_face_data:
            self.face_data_add([recpt_face_idx])
        if self.get_vert_recpt_idx:
            self.vert_idx_add([recpt_face_idx] * len(verts))
        if self.get_edge_recpt_idx:
            self.edge_idx_add([recpt_face_idx] * sides_n)
        if self.get_face_recpt_idx:
            self.face_idx_add([recpt_face_idx])

    def finalize_topology(self):
        if self.numpy_topology:
            # Preserve ragged polygon lists and do not mutate donor data.
            converted = {}
            def convert(block):
                key = id(block)
                if key not in converted:
                    converted[key] = (block, topology_array(block))
                return converted[key][1]
            self.edges_out = [convert(block) for block in self.edges_out]
            self.faces_out = [convert(block) for block in self.faces_out]

    def extend(self, new):
        self.verts_out.extend(new.verts_out)
        self.edges_out.extend(new.edges_out)
        self.faces_out.extend(new.faces_out)
        self.face_data_out.extend(new.face_data_out)
        self.vert_recpt_idx_out.extend(new.vert_recpt_idx_out)
        self.edge_recpt_idx_out.extend(new.edge_recpt_idx_out)
        self.face_recpt_idx_out.extend(new.face_recpt_idx_out)

    def weld_grid(self, threshold):
        # Use the same portable kernel as the Merge by Distance node.
        # Avoid the optional, potentially expensive provenance reconstruction
        # when only geometry (or FaceData) is requested.
        from sverchok.utils.mesh.merge_numpy import merge_by_distance

        need_origins = (self.get_vert_recpt_idx or self.get_edge_recpt_idx or
                        self.get_face_recpt_idx)
        source_face_indices = self.face_recpt_idx_out
        result = merge_by_distance(
            self.verts_out[0], self.faces_out[0] if self.faces_out else [],
            threshold, edges=self.edges_out[0] if self.edges_out else [],
            face_data=self.face_data_out if self.get_face_data else (),
            vert_data=self.vert_recpt_idx_out if self.get_vert_recpt_idx else (),
            edge_data=self.edge_recpt_idx_out if self.get_edge_recpt_idx else (),
            backend='AUTO', reference_version='4.3' if bpy.app.version[:2] == (4, 3) else '5.1',
            output_numpy=True, output_doubles=False, output_mask=False,
            output_edges=self.get_edges, output_polygons=self.get_faces,
            output_face_data=self.get_face_data, output_mesh_data=need_origins)
        vertices, edges, faces, face_data = result[:4]
        self.verts_out = [vertices.astype(np_float64, copy=False) if self.output_numpy
                          else vertices.tolist()]
        self.edges_out = [edges if self.numpy_topology and len(edges) else edges.tolist()]
        # Keep regular topology numeric all the way through the output socket;
        # the portable weld returns ragged polygon storage.
        lengths = faces.offsets[1:] - faces.offsets[:-1]
        if self.numpy_topology and len(lengths) and (lengths == lengths[0]).all():
            self.faces_out = [faces.indices.reshape(len(lengths), int(lengths[0]))]
        else:
            self.faces_out = [faces.to_list()]
        self.face_data_out = face_data if self.get_face_data else []
        if need_origins:
            vertex_data, edge_data, _, _, face_origins = result[6:]
            self.vert_recpt_idx_out = vertex_data if self.get_vert_recpt_idx else None
            self.edge_recpt_idx_out = edge_data if self.get_edge_recpt_idx else None
            self.face_recpt_idx_out = (
                [source_face_indices[origins[0]] if origins else None for origins in face_origins]
                if self.get_face_recpt_idx else None)

    def join(self, rem_doubles, threshold):

        if not self.verts_out:
            self.verts_out = [np_zeros((0, 3), dtype=np_float64)] if self.output_numpy else [[]]
            self.edges_out = [[]] if self.get_edges else []
            self.faces_out = [[]] if self.get_faces else []
            self.face_data_out = [[]] if self.get_face_data else []
            self.vert_recpt_idx_out = [[]] if self.get_vert_recpt_idx else []
            self.edge_recpt_idx_out = [[]] if self.get_edge_recpt_idx else []
            self.face_recpt_idx_out = [[]] if self.get_face_recpt_idx else []
            return
        grid_weld = rem_doubles and self.weld_backend == 'GRID'
        self.verts_out, self.edges_out, self.faces_out = join(self.verts_out, self.edges_out, self.faces_out,
                                                                   self.output_numpy or grid_weld,
                                                                   grid_weld or (self.numpy_topology and not rem_doubles),
                                                                   self.joined_buffer[:self.buffer_cursor] if self.joined_buffer is not None else None)
        self.face_data_out = list(chain.from_iterable(self.face_data_out))
        if self.get_vert_recpt_idx:
            self.vert_recpt_idx_out = list(chain.from_iterable(self.vert_recpt_idx_out))
        else:
            self.vert_recpt_idx_out = None
        if self.get_edge_recpt_idx:
            self.edge_recpt_idx_out = list(chain.from_iterable(self.edge_recpt_idx_out))
        else:
            self.edge_recpt_idx_out = None
        if self.get_face_recpt_idx:
            self.face_recpt_idx_out = list(chain.from_iterable(self.face_recpt_idx_out))
        else:
            self.face_recpt_idx_out = None
        if grid_weld:
            self.weld_grid(threshold)
        elif rem_doubles:
            doubles_res = remove_doubles(self.verts_out[0],
                                         self.edges_out[0] if self.edges_out else [],
                                         self.faces_out[0] if self.faces_out else [],
                                         threshold,
                                         face_data=self.face_data_out if self.face_data_out else self.face_recpt_idx_out,
                                         vert_data=self.vert_recpt_idx_out,
                                         edge_data=self.edge_recpt_idx_out)

            if len(doubles_res) == 4:
                self.verts_out, self.edges_out, self.faces_out, data_out = doubles_res
            else:
                self.verts_out, self.edges_out, self.faces_out = doubles_res
                data_out = dict()

            self.vert_recpt_idx_out = data_out.get('verts', [])
            self.edge_recpt_idx_out = data_out.get('edges', [])
            if self.face_data_out:
                self.face_data_out = data_out.get('faces', [])
                if self.face_recpt_idx_out:
                    self.face_recpt_idx_out = [self.face_recpt_idx_out[idx] for idx in data_out['face_init_index']]
            elif self.face_recpt_idx_out:
                self.face_recpt_idx_out = data_out.get('faces', [])
            self.verts_out = [np_array(self.verts_out).reshape(-1, 3) if self.output_numpy else self.verts_out]
            self.edges_out = [self.edges_out]
            self.faces_out = [self.faces_out]
        if self.get_edges and not self.edges_out:
            self.edges_out = [[]]
        if self.get_faces and not self.faces_out:
            self.faces_out = [[]]
        self.face_data_out = [self.face_data_out]
        self.vert_recpt_idx_out = [self.vert_recpt_idx_out]
        self.edge_recpt_idx_out = [self.edge_recpt_idx_out]
        self.face_recpt_idx_out = [self.face_recpt_idx_out]

class RecipientNormalCache:
    """Lazy per-recipient vertex normals, including the optional shell factor.

    Construct after applying custom normals. A shared vertex's shell factor
    depends on the unchanged BMesh, not on the recipient patch using it.
    """
    def __init__(self, vertices, use_shell_factor):
        self.vertices = vertices
        self.use_shell_factor = use_shell_factor
        self.cache = {}
        self.array_cache = {}
        self.indexed_normals = None
        self.indexed_filled = set()

    def for_face(self, indices):
        result = []
        for i in indices:
            if i not in self.cache:
                vert = self.vertices[i]
                normal = vert.normal.copy()
                if self.use_shell_factor:
                    normal *= vert.calc_shell_factor()
                self.cache[i] = normal
            result.append(self.cache[i])
        return result

    def indexed_array(self):
        if self.indexed_normals is None:
            self.indexed_normals = np_empty((len(self.vertices), 3), dtype=np_float64)
        return self.indexed_normals

    def fill_indices(self, indices):
        array = self.indexed_array()
        for i in indices:
            if i not in self.indexed_filled:
                array[i] = tuple(self.for_face([i])[0])
                self.indexed_filled.add(i)

    def for_face_array(self, indices):
        # Convert a shared Mathutils normal only once, then gather tuples.
        result = []
        for i in indices:
            if i not in self.array_cache:
                self.array_cache[i] = tuple(self.for_face([i])[0])
            result.append(self.array_cache[i])
        return np_array(result, dtype=np_float64)


class RecptFaceData():
    def __init__(self):
        self.vertices_co = []
        self.vertices_normal = []
        self.vertices_idxs = []
        self.index = 0
        self.normal = None
        self.normal_mode = None
        self.center = None
        self.frame_width = None

    def copy(self):
        r = RecptFaceData()
        r.vertices_co = self.vertices_co[:]
        r.vertices_normal = self.vertices_normal[:]
        r.vertices_idxs = self.vertices_idxs[:]
        r.normal = self.normal
        r.normal_mode = self.normal_mode
        r.center = self.center
        r.frame_width = self.frame_width
        r.index = self.index
        return r

class DonorData():
    def __init__(self):
        self.min_x = None
        self.max_x = None
        self.min_y = None
        self.max_y = None
        self.tri_vert_1 = None
        self.tri_vert_2 = None
        self.tri_vert_3 = None
        self.verts_v = []
        self.quad_verts_np = None
        self.raw_verts_np = None
        self.input_refs = None
        self.z_size = 0.0
        self.weights = OrderedDict()
        self.source_lengths = OrderedDict()
        self.faces_i = []
        self.edges_i = []
        self.face_data_i = []

    def interpolation_weights(self, mode, axes, width):
        key = (mode, axes, width)
        if key in self.weights:
            self.weights.move_to_end(key)
            return self.weights[key]
        if mode == 'TRI':
            source = [self.tri_vert_1, self.tri_vert_2, self.tri_vert_3]
            result = triangle_weights(self.raw_verts_np, source, axes, width)
        else:
            result = quad_weights(self.quad_verts_np, axes, width)
        self.weights[key] = result
        if len(self.weights) > 8:
            self.weights.popitem(last=False)
        return result


class SvAdaptivePolygonsNodeMk3(ModifierNode, SverchCustomTreeNode, bpy.types.Node):
    """
    Triggers: Tessellate (Tissue)
    Tooltip: Generate an adapted copy of donor object along each face of recipient object.
    """
    bl_idname = 'SvAdaptivePolygonsNodeMk3'
    bl_label = 'Adaptive Polygons'
    bl_icon = 'OUTLINER_OB_EMPTY'
    sv_icon = 'SV_ADAPTATIVE_POLS'

    axes = [
        ("X", "X", "Orient donor's X axis along normal", 0),
        ("Y", "Y", "Orient donor's Y axis along normal", 1),
        ("Z", "Z", "Orient donor's Z axis along normal", 2)
        ]

    normal_axis: EnumProperty(
        name="Normal axis",
        description="Donor object axis to be oriented along recipient face normal",
        items=axes,
        default='Z',
        update=updateNode)

    width_coef: FloatProperty(
        name='Width coeff',
        description="Donor object width coefficient",
        default=1.0, max=3.0, min=0.5, update=updateNode)

    frame_width: FloatProperty(
        name='Frame width',
        description="Frame width coefficient for Frame / Fan mode",
        default=0.5, max=1.0, min=0.0, update=updateNode)

    z_coef: FloatProperty(
        name='Z coeff',
        description="Coefficient for donor object size along recipient object face normal",
        default=1.0, max=3.0, min=0.0, update=updateNode)

    z_offset: FloatProperty(
        name="Z offset",
        description="Offset of donor objects along the normal of recipient object face",
        default=0.0,
        update=updateNode)

    normal_interp_modes = [
        ("LINEAR", "Linear", "Exact / linear normals interpolation", 0),
        ("SMOOTH", "Unit length", "Use normals of unit length", 1)
        ]

    normal_interp_mode: EnumProperty(
        name="Interpolate normals",
        description="Normals interpolation mode",
        items=normal_interp_modes, default="LINEAR",
        update=updateNode)

    normal_modes = [
        ("MAP", "Map", "Interpolate from donor vertex normals", 0),
        ("FACE", "Face", "Use donor face normals", 1)
        ]
    implementation_modes = [
        ("NumPy", "NumPy", "Vectorized and batched interpolation", 0),
        ("Mathutils", "Mathutils", "Legacy scalar implementation", 1),
        ("Auto", "Auto", "Select NumPy for large recipients or donors; Mathutils for small cases", 2),
        ("Numba", "Numba (Experimental)", "Compiled patch mapping; NumPy fallback if Numba is unavailable", 3),
        ("NumbaParallel", "Numba Parallel (Experimental)", "Multithreaded patch mapping; NumPy fallback if Numba is unavailable", 4)
        ]

    normal_mode: EnumProperty(
        name="Use normals",
        description="Normals mapping mode",
        items=normal_modes, default="MAP",
        update=updateNode)

    use_shell_factor: BoolProperty(
        name="Use shell factor",
        description="Use shell factor to make shell thickness constant",
        default=False,
        update=updateNode)

    implementation: EnumProperty(
        name="Implementation",
        description="Algorithm used for computation",
        items=implementation_modes, default="Auto",
        update=updateNode)

    z_scale_modes = [
        ("PROP", "Proportional", "Scale along normal proportionally with the donor object", 0),
        ("CONST", "Constant", "Constant scale along normal", 1),
        ("AUTO", "Auto", "Try to calculate the correct scale automatically", 2)
        ]

    z_scale: EnumProperty(
        name="Z Scale",
        description="Mode of scaling along the normals",
        items=z_scale_modes, default="PROP",
        update=updateNode)

    z_rotation: FloatProperty(
        name="Z Rotation",
        description="Rotate donor object around recipient's face normal",
        min=0, max=2*pi, default=0,
        update=updateNode)

    poly_rotation: IntProperty(
        name="Polygons rotation",
        description="Rotate indexes in polygons definition",
        min=0, default=0,
        update=updateNode)

    donor_index: IntProperty(
        name="Donor Index",
        description="Donor index to use",
        min=0, default=0,
        update=updateNode)

    xy_modes = [
        ("BOUNDS", "Bounds", "Map donor object bounds to recipient face", 0),
        ("PLAIN", "As Is", "Map donor object's coordinate space to recipient face as-is", 1)
        ]

    xy_mode: EnumProperty(
        name="Coordinates",
        description="Donor object coordinates mapping",
        items=xy_modes, default="BOUNDS",
        update=updateNode)

    tri_bound_modes = [
        ("EQUILATERAL", "Equilateral", "Use unit-sided equilateral triangle as a base area",
         custom_icon("SV_EQUILATERAL_TRIANGLE"), 0),
        ("RECTANGULAR", "Rectangular", "Use rectangular triangle with hypotenuse of 2 as a base area",
         custom_icon("SV_RECTANGULAR_TRIANGLE"), 1)
        ]

    tri_bound_mode: EnumProperty(
        name="Bounding triangle",
        description="Type of triangle to use as a bounding triangle",
        items=tri_bound_modes,
        default="EQUILATERAL",
        update=updateNode)

    transform_modes = [("SKIP", "Skip", "Don't Output Anything", 0),
                       ("ASIS", "As Is", "Output the receiver face", 1),
                       ("TRI", "Tris", "Perform Tris Transform", 2),
                       ("QUAD", "Quads", "Perform Quad Transform", 3),
                       ("FAN", "Fan", "Perform Fan Transform", 4),
                       ("SUB_QUADS", "SubQuads", "Divides the face in 4 + Quad Transform", 5),
                       ("FRAME", "Frame", "Perform Frame Transform", 6),
                       ("FRAME_FAN", "Auto Frame Fan", "Perform Frame transform if Frame With is lower than 1 otherwise perform Fan", 7),
                       ("FRAME_QUADS", "Auto Frame Sub Quads", "Frame transform if Frame With is lower than 1 otherwise perform Sub Quads transform", 8),
                       ("FAN_QUAD", "Fan (Quad)", "Fan Subdivision + Quad Transform", 9),
                       ("FRAME_TRI", "Frame (Tri)", "Frame Subdivision + Tri Transform", 10),
                       ("SUB_QUADS_TRI", "Sub Quads (Tri)", "Quads Subdivision + Tri Transform", 11),
                       ]

    transform_description = ''.join([f'{p[3]} = {p[1]} ({p[2]})\n' for p in transform_modes])
    transform_dict = {p[0]: p[3] for p in transform_modes}

    def update_sockets(self, context):
        show_width = self.mask_mode == 'TRANSFORM' or 'FRAME' in self.quads_as or 'FRAME'in self.tris_as or 'FRAME'in self.ngons_as
        self.inputs['FrameWidth'].hide_safe = not show_width
        self.inputs['Threshold'].hide_safe = not self.join or not self.remove_doubles
        self.inputs['Donor Index'].hide_safe = self.donor_matching_mode != "INDEX"
        self.inputs['Custom Normals'].hide_safe = self.custom_normal == "NONE"
        if self.mask_mode == 'TRANSFORM':
            self.inputs['PolyMask'].prop_name = 'transform_mask'
            self.inputs['PolyMask'].label = 'Transform Mode'
        else:
            self.inputs['PolyMask'].prop_name = ''
            self.inputs['PolyMask'].label = 'Polygon Mask'
        updateNode(self, context)

    skip_modes = [
        ("SKIP", "Skip", "Do not output anything", 0),
        ("ASIS", "As Is", "Output these faces as is", 1),
        ("TRANSFORM", "Transform Control", transform_description, 2)
        ]

    mask_mode: EnumProperty(
        name="Mask mode",
        description="What to do with masked out faces",
        items=skip_modes, default="SKIP",
        update=update_sockets)

    matching_modes = [
            ("LONG", "Match longest", "Make an iteration for each donor or recipient object - depending on which list is longer", 0),
            ("PERFACE", "Donor per face", "If there are many donor objects, match each donor object with corresponding recipient object face", 1)
        ]

    matching_mode: EnumProperty(
        name="Matching",
        description="How to match list of recipient objects with list of donor objects",
        items=matching_modes, default="LONG",
        update=update_sockets)

    donor_matching_modes = numpy_list_match_modes[1:] + [("INDEX", "By Index", "Specify donor index with input", 4)]

    donor_matching_mode: EnumProperty(
        name="Donor Matching",
        description="How to match list of recipient objects with list of donor objects",
        items=donor_matching_modes, default="REPEAT",
        update=update_sockets)

    tris_as: EnumProperty(
        name="Tris Transform",
        description="How to transform on triangular faces",
        items=transform_modes, default="TRI",
        update=update_sockets
    )
    quads_as: EnumProperty(
        name="Quad Transform",
        description="How to transform on triangular faces",
        items=transform_modes, default="QUAD",
        update=update_sockets
    )
    ngons_as: EnumProperty(
        name="Ngons Transform",
        description="How to transform on triangular faces",
        items=transform_modes, default="FRAME",
        update=update_sockets
    )

    transform_mask: EnumProperty(
        name="Transform",
        description="Transform method:\n"+ transform_description + 'Selected',
        items=transform_modes, default="QUAD",
        update=update_sockets
    )
    custom_normal_modes=[
            ("NONE", "None", "Use Mesh Normals", 0),
            ("VERTEX", "Normal per Vertex", "Replace Vertex Normals", 1),
            ("FACE", "Normal per Face", "Replace Faces Normals", 2)
        ]
    custom_normal: EnumProperty(
        name="Custom Normal",
        description="Use Custom Normals",
        items=custom_normal_modes, default="NONE",
        update=update_sockets
    )
    c_normal: FloatVectorProperty(
        name='Custom Normal', description='Normal Direction',
        size=3, default=(0, 0, 1),
        update=updateNode)
    join: BoolProperty(
        name="Join",
        description="Output one joined mesh",
        default=False,
        update=updateNode)

    remove_doubles: BoolProperty(
        name="Remove doubles",
        description="Merge vertices at the same location",
        default=False,
        update=update_sockets)

    weld_backend: EnumProperty(
        name="Merge Doubles Implementation",
        description="Select the portable GRID weld or preserve legacy BMesh ordering and survivor behavior",
        items=[('BMESH', 'BMesh (Legacy)', 'Preserve the historical welding behavior'),
               ('GRID', 'GRID', 'Portable Merge by Distance algorithm; element order and survivor selection may differ')],
        default='BMESH',
        update=updateNode)

    threshold: FloatProperty(
        name="Threshold",
        description="Threshold for vertices to be considered as identical",
        precision=4, min=0,
        default=1e-4,
        update=updateNode)

    experimental_dense_recipient: BoolProperty(
        name="Experimental NumPy Recipient",
        description="Avoid BMesh preparation for triangles, quads and supported convex planar n-gons without custom normals or shell factor; otherwise use BMesh",
        default=False,
        update=updateNode)

    output_numpy_topology: BoolProperty(
        name="Output NumPy Topology",
        description="Output regular edges and polygons as integer arrays; keep mixed polygon sizes as lists",
        default=False,
        update=updateNode)

    output_numpy: BoolProperty(
        name="Output Numpy",
        description="Output Arrays",
        default=False,
        update=update_sockets)

    tri_vert_idxs = [0, 1, 2]
    quad_vert_idxs = [0, 1, 2, -1]

    def sv_init(self, context):
        self.width = 200
        self.inputs.new('SvVerticesSocket', "Vertices Recipient")
        self.inputs.new('SvStringsSocket', "Polygons Recipient")
        self.inputs.new('SvVerticesSocket', "Vertices Donor")
        self.inputs.new('SvStringsSocket', "Edges Donor")
        self.inputs.new('SvStringsSocket', "Polygons Donor")
        self.inputs.new('SvStringsSocket', "FaceData Donor")
        self.inputs.new('SvStringsSocket', "W_Coef").prop_name = 'width_coef'
        self.inputs.new('SvStringsSocket', "FrameWidth").prop_name = 'frame_width'
        self.inputs.new('SvStringsSocket', "Z_Coef").prop_name = 'z_coef'
        self.inputs.new('SvStringsSocket', "Z_Offset").prop_name = 'z_offset'
        self.inputs.new('SvStringsSocket', "Z_Rotation").prop_name = 'z_rotation'
        self.inputs.new('SvStringsSocket', "PolyRotation").prop_name = 'poly_rotation'
        mask = self.inputs.new('SvStringsSocket', "PolyMask")
        mask.label = 'Polygon Mask'
        mask.custom_draw = 'draw_enum_socket'
        self.inputs.new('SvStringsSocket', "Threshold").prop_name = 'threshold'
        self.inputs.new('SvStringsSocket', "Donor Index").prop_name = 'donor_index'
        nm = self.inputs.new('SvStringsSocket', "Normal Mode")
        nm.prop_name = 'normal_mode'
        nm.label = 'Normal Mode'
        nm.custom_draw = 'draw_enum_socket'
        cn = self.inputs.new('SvVerticesSocket', "Custom Normals")
        cn.prop_name = 'c_normal'
        cn.hide_safe = True
        self.outputs.new('SvVerticesSocket', "Vertices")
        self.outputs.new('SvStringsSocket', "Edges")
        self.outputs.new('SvStringsSocket', "Polygons")
        self.outputs.new('SvStringsSocket', "FaceData")
        self.outputs.new('SvStringsSocket', "VertRecptIdx")
        self.outputs.new('SvStringsSocket', "EdgeRecptIdx")
        self.outputs.new('SvStringsSocket', "FaceRecptIdx")

        self.update_sockets(context)

    @property
    def sv_internal_links(self):
        return [
            (self.inputs['Vertices Donor'], self.outputs[0]),
            (self.inputs['Edges Donor'], self.outputs[1]),
            (self.inputs['Polygons Donor'], self.outputs[2]),
            (self.inputs['FaceData Donor'], self.outputs[3]),
        ]

    def draw_enum_socket(self, socket, context, layout):

        if socket.is_linked:
            layout.label(text=socket.label + f". {socket.objects_number or ''}")
        elif socket.prop_name:
            enum_split(layout, self, socket.prop_name, socket.label, 0.45)

        else:
            layout.label(text=socket.label)

    def draw_buttons(self, context, layout):
        join_row = layout.split(factor=0.45)
        join_row.prop(self, "join")
        if self.join:
            join_row.prop(self, "remove_doubles", text='Merge Doubles')
        enum_split(layout, self, 'matching_mode', 'Matching Mode', 0.45)

        if self.matching_mode == 'PERFACE':
            enum_split(layout, self, 'donor_matching_mode', 'Donor Matching', 0.45)

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)

        layout.label(text="Normal axis:")
        layout.prop(self, "normal_axis", expand=True)
        layout.prop(self, "z_scale")
        layout.prop(self, "custom_normal")
        layout.prop(self, "normal_interp_mode")
        layout.prop(self, "use_shell_factor")
        layout.prop(self, "xy_mode")
        layout.label(text="Bounding triangle:")
        layout.prop(self, "tri_bound_mode", expand=True)
        layout.prop(self, "mask_mode")
        if self.mask_mode != 'TRANSFORM':
            b = layout.box()
            b.label(text="Transform:")
            b.prop(self, 'tris_as', text="Tris as")
            b.prop(self, 'quads_as', text="Quads as")
            b.prop(self, 'ngons_as', text="NGons as")
        layout.prop(self, "implementation")
        if self.join and self.remove_doubles:
            layout.prop(self, "weld_backend")
        layout.prop(self, "output_numpy")
        layout.prop(self, "output_numpy_topology")
        layout.prop(self, "experimental_dense_recipient")

    def migrate_from(self, old_node):
        if old_node.map_mode == 'QUADTRI':
            self.tris_as = 'TRI'
            self.quads_as = 'QUAD'
        else:
            self.tris_as = 'QUAD'
            self.quads_as = 'QUAD'
        if old_node.frame_mode == 'ALWAYS':
            self.tris_as = 'FRAME'
            self.quads_as = 'FRAME'
            self.ngons_as = 'FRAME'
        elif old_node.frame_mode == 'NGONQUAD':
            self.quads_as = 'FRAME'
            self.ngons_as = 'FRAME'
        elif old_node.frame_mode == 'NGONS':
            self.ngons_as = 'FRAME'
        else:
            if old_node.ngon_mode == 'QUADS':
                self.ngons_as = 'QUAD'
            elif old_node.ngon_mode == 'ASIS':
                self.ngons_as = 'ASIS'
            else:
                self.ngons_as = 'SKIP'




    def get_triangle_directions(self):
        """
        Three normal of unit triangle's edges.
        This is not constant just because the normal can be X or Y or Z.
        """
        if self.tri_bound_mode == 'EQUILATERAL':
            triangle_direction_1 = Vector((cos_pi_6, sin_pi_6, 0))
            triangle_direction_2 = Vector((-cos_pi_6, sin_pi_6, 0))
            triangle_direction_3 = Vector((0, -1, 0))
        else:
            triangle_direction_1 = Vector((1, 1, 0))
            triangle_direction_2 = Vector((-1, 1, 0))
            triangle_direction_3 = Vector((0, -1, 0))

        if self.normal_axis == 'X':
            return triangle_direction_1.zxy, triangle_direction_2.zxy, triangle_direction_3.zxy

        if self.normal_axis == 'Y':
            return triangle_direction_1.xzy, triangle_direction_2.xzy, triangle_direction_3.xzy

        return triangle_direction_1, triangle_direction_2, triangle_direction_3

    def to2d(self, vec):
        """
        Convert vector to 2D.
        Remove the coordinate which is responsible for normal axis.
        """
        if self.normal_axis == 'X':
            return vec.yz
        if self.normal_axis == 'Y':
            return vec.xz

        return vec.xy

    def from2d(self, x_co, y_co):
        """
        Make 3D vector from X and Y.
        Add zero for the coordinate which is responsible for normal axis.
        """
        if self.normal_axis == 'X':
            return Vector((0, x_co, y_co))
        if self.normal_axis == 'Y':
            return Vector((x_co, 0, y_co))

        return Vector((x_co, y_co, 0))

    def bounding_triangle(self, vertices):
        """
        Return three vertices of a triangle with equal sides / rectangular triangle,
        which contains all provided vertices.
        """
        _, Y = self.get_other_axes()

        triangle_direction_1, triangle_direction_2, triangle_direction_3 = self.get_triangle_directions()
        max_1 = self.to2d(max(vertices, key=lambda vertex: triangle_direction_1.dot(vertex)))
        max_2 = self.to2d(max(vertices, key=lambda vertex: triangle_direction_2.dot(vertex)))
        max_3 = self.to2d(min(vertices, key=lambda vertex: vertex[Y]))

        side_1 = LineEquation2D.from_normal_and_point(self.to2d(triangle_direction_1), max_1)
        side_2 = LineEquation2D.from_normal_and_point(self.to2d(triangle_direction_2), max_2)
        side_3 = LineEquation2D.from_normal_and_point(self.to2d(triangle_direction_3), max_3)

        p1 = side_2.intersect_with_line(side_3)
        p2 = side_1.intersect_with_line(side_3)
        p3 = side_1.intersect_with_line(side_2)

        p1 = self.from2d(p1[0], p1[1])
        p2 = self.from2d(p2[0], p2[1])
        p3 = self.from2d(p3[0], p3[1])

        return p1, p2, p3

    def interpolate_quad_2d(self, dst_vert_1, dst_vert_2, dst_vert_3, dst_vert_4, vert, x_coef, y_coef):
        """
        Map the provided `vert` vertex, considering only two of it's coordinates,
        from the [-1/2; 1/2] x [-1/2; 1/2] square to the face defined by
        four `dst_vert_n` vertices.
        """
        X, Y = self.get_other_axes()
        v12 = dst_vert_1 + (dst_vert_2 - dst_vert_1) * vert[X] * x_coef + ((dst_vert_2 - dst_vert_1) / 2)
        v43 = dst_vert_4 + (dst_vert_3 - dst_vert_4) * vert[X] * x_coef + ((dst_vert_3 - dst_vert_4) / 2)
        return v12 + (v43 - v12) * vert[Y] * y_coef + ((v43 - v12) / 2)

    def interpolate_quad_3d(self, dst_vert_1, dst_vert_2, dst_vert_3, dst_vert_4,
                            dst_normal_1, dst_normal_2, dst_normal_3, dst_normal_4,
                            face_normal, normal_mode,
                            vert,
                            x_coef, y_coef, z_coef, z_offset):
        """
        Map the provided `vert` vertex from the source
        [-1/2; 1/2] x [-1/2; 1/2] x [-1/2; 1/2] cube
        to the space defined by `dst_vert_n` vertices.
        """
        loc = self.interpolate_quad_2d(dst_vert_1,
                                       dst_vert_2,
                                       dst_vert_3,
                                       dst_vert_4,
                                       vert, x_coef, y_coef)
        if normal_mode:
            if self.normal_interp_mode == 'SMOOTH':
                normal = self.interpolate_quad_2d(dst_normal_1,
                                                  dst_normal_2,
                                                  dst_normal_3,
                                                  dst_normal_4,
                                                  vert, x_coef, y_coef)
                normal.normalize()
            else:
                normal = self.interpolate_quad_2d(dst_vert_1 + dst_normal_1,
                                                  dst_vert_2 + dst_normal_2,
                                                  dst_vert_3 + dst_normal_3,
                                                  dst_vert_4 + dst_normal_4,
                                                  vert, x_coef, y_coef)
                normal = normal - loc
        else:

            normal = face_normal
        Z = self.normal_axis_idx()
        return loc + normal * (vert[Z] * z_coef + z_offset)

    def interpolate_quad_2d_np(self, dst_verts, verts, x_coef, y_coef):
        """
        Map the provided `verts` vertex, considering only two of it's coordinates,
        from the [-1/2; 1/2] x [-1/2; 1/2] square to the face defined by
        four `dst_vert_n` vertices.
        """
        dst_vert_1, dst_vert_2, dst_vert_3, dst_vert_4 = dst_verts
        X, Y = self.get_other_axes()
        v10 = dst_vert_1 + ((dst_vert_2-dst_vert_1)/2)
        v02 = (dst_vert_2 - dst_vert_1)[np_newaxis] * (verts[:, X] * x_coef)[:, np_newaxis]
        v12 = v10 + v02


        v40 = dst_vert_4 + ((dst_vert_3-dst_vert_4)/2)
        v03 = (dst_vert_3 - dst_vert_4)[np_newaxis] * (verts[:, X] * x_coef)[:, np_newaxis]
        v43 = v40 + v03

        return v12  + ((v43-v12)/2) + (v43-v12) * (verts[:, Y] * y_coef)[:, np_newaxis]

    def queue_numpy_patch(self, mode, output, recpt_face_data, donor,
                          w_coef, z_coef, z_offset, indexes):
        weights = donor.interpolation_weights(mode, self.get_other_axes(), w_coef)
        corners = (recpt_face_data.vertices_co if isinstance(recpt_face_data.vertices_co, ndarray)
                   else np_array(recpt_face_data.vertices_co))[indexes]
        normals = ((recpt_face_data.vertices_normal if isinstance(recpt_face_data.vertices_normal, ndarray)
                    else np_array(recpt_face_data.vertices_normal))[indexes]
                   if recpt_face_data.normal_mode else None)
        heights = donor.raw_verts_np[:, self.normal_axis_idx()]
        output.queue_patch(weights, corners, heights, z_coef, z_offset,
                           normals, tuple(recpt_face_data.normal))

    def interpolate_tri_2d(self, dst_vert_1, dst_vert_2, dst_vert_3,
                           src_vert_1, src_vert_2, src_vert_3,
                           vert):
        """
        Map the provided `vert` vertex, considering only two of it's coordinates,
        from the source triangle (defined by `src_vert_n` vertices) to the face defined by
        three `dst_vert_n` vertices.
        """
        X, Y = self.get_other_axes()
        vert = self.from2d(vert[X], vert[Y])
        return barycentric_transform(vert,
                                     src_vert_1, src_vert_2, src_vert_3,
                                     dst_vert_1, dst_vert_2, dst_vert_3)

    def interpolate_tri_3d(self, dst_vert_1, dst_vert_2, dst_vert_3,
                           dst_normal_1, dst_normal_2, dst_normal_3,
                           src_vert_1, src_vert_2, src_vert_3,
                           face_normal, normal_mode,
                           vert, z_coef, z_offset):
        """
        Map the provided `vert` vertex from the source triangle
        to the space defined by `dst_vert_n` vertices.
        """
        v_at_triangle = self.interpolate_tri_2d(dst_vert_1, dst_vert_2, dst_vert_3,
                                                src_vert_1, src_vert_2, src_vert_3,
                                                vert)
        if normal_mode:
            if self.normal_interp_mode == 'SMOOTH':
                normal = self.interpolate_tri_2d(dst_normal_1, dst_normal_2, dst_normal_3,
                                                 src_vert_1, src_vert_2, src_vert_3,
                                                 vert)
                normal.normalize()
            else:
                normal = self.interpolate_tri_2d(dst_vert_1 + dst_normal_1,
                                                 dst_vert_2 + dst_normal_2,
                                                 dst_vert_3 + dst_normal_3,
                                                 src_vert_1, src_vert_2, src_vert_3,
                                                 vert)
                normal = normal - v_at_triangle
        else:
            normal = face_normal
        Z = self.normal_axis_idx()
        return (v_at_triangle + normal * (vert[Z] * z_coef + z_offset))[:]

    def interpolate_tri_2d_np(self, dst_verts, src_verts, verts):
        """
        Map the provided `verts` vertex, considering only two of it's coordinates,
        from the source triangle (defined by `src_vert_n` vertices) to the face defined by
        three `dst_vert_n` vertices.
        """
        Z = self.normal_axis_idx()
        v2d = np_array(verts)
        v2d[:, Z] *= 0
        return barycentric_transform_np(v2d, src_verts, dst_verts)

    def get_other_axes(self):
        if self.normal_axis == 'X':
            return 1, 2
        if self.normal_axis == 'Y':
            return 0, 2

        return 0, 1

    def normal_axis_idx(self):
        return "XYZ".index(self.normal_axis)

    def map_bounds(self, min_v, max_v, x):
        c = (min_v + max_v) / 2.0
        span = max_v - min_v
        return (x - c) / span if span != 0 else (x - c) * 0.0

    def rotate_z(self, verts, angle):
        if abs(angle) < 1e-6:
            return verts
        projection = [self.to2d(vert) for vert in verts]
        x0, y0 = center(projection)
        c = self.from2d(x0, y0)
        rot = Matrix.Rotation(angle, 4, self.normal_axis)
        result = [(rot @ (vert - c)) + c for vert in verts]
        return result

    @staticmethod
    def cyclic_lengths(verts):
        return [(v - verts[(i+1) % len(verts)]).length for i, v in enumerate(verts)]

    def donor_source_lengths(self, donor, mode, width):
        # Triangle source coordinates depend on width; the existing quad
        # scale convention depends only on the unscaled donor bounds.
        key = (mode, width if mode == 'TRI' else None)
        if key in donor.source_lengths:
            donor.source_lengths.move_to_end(key)
            return donor.source_lengths[key]
        if mode == 'TRI':
            source = [donor.tri_vert_1/width, donor.tri_vert_2/width,
                      donor.tri_vert_3/width]
        else:
            source = [self.from2d(donor.min_x, donor.min_y),
                      self.from2d(donor.min_x, donor.max_y),
                      self.from2d(donor.max_x, donor.max_y),
                      self.from2d(donor.max_x, donor.min_y)]
        lengths = self.cyclic_lengths(source)
        donor.source_lengths[key] = lengths
        if len(donor.source_lengths) > 8:
            donor.source_lengths.popitem(last=False)
        return lengths

    def calc_z_scale(self, dst_verts, src_verts=None, *, src_lens=None):
        if src_lens is None:
            src_lens = self.cyclic_lengths(src_verts)
        dst_lens = self.cyclic_lengths(dst_verts)

        scales = [dst_len / src_len for src_len, dst_len in zip(src_lens, dst_lens) if abs(src_len) > 1e-6 and abs(dst_len) > 1e-6]
        n = len(scales)
        prod = reduce(lambda x,y: x*y, scales, 1.0)
        return pow(prod, 1.0/n) if n else 0.0

    def interpolate_quads(self, recpt_face_data, donor, w_coef, z_coef, z_offset, X, Y, Z, i0, i1, i2, i3):
        new_verts = []

        for vert in donor.verts_v:
            if self.xy_mode == 'BOUNDS':
                # Map the `vert` vertex's X, Y coordinates
                # from it's bounding square to
                # [-1/2; 1/2] square.
                # Leave Z coordinate as it was.
                x = self.map_bounds(donor.min_x, donor.max_x, vert[X])
                y = self.map_bounds(donor.min_y, donor.max_y, vert[Y])
                z = vert[Z]

                vert = Vector((0, 0, 0))
                vert[X] = x
                vert[Y] = y
                vert[Z] = z

            new_verts.append(self.interpolate_quad_3d(
                                recpt_face_data.vertices_co[i0],
                                recpt_face_data.vertices_co[i1],
                                recpt_face_data.vertices_co[i2],
                                recpt_face_data.vertices_co[i3],
                                recpt_face_data.vertices_normal[i0],
                                recpt_face_data.vertices_normal[i1],
                                recpt_face_data.vertices_normal[i2],
                                recpt_face_data.vertices_normal[i3],
                                recpt_face_data.normal,
                                recpt_face_data.normal_mode,
                                vert,
                                w_coef, w_coef,
                                z_coef, z_offset)[:])
        return new_verts

    def interpolate_tris(self, recpt_face_data, donor, w_coef, z_coef, z_offset, i0, i1, i2):
        new_verts = []
        for vert in donor.verts_v:
            new_verts.append(self.interpolate_tri_3d(
                                recpt_face_data.vertices_co[i0],
                                recpt_face_data.vertices_co[i1],
                                recpt_face_data.vertices_co[i2],
                                recpt_face_data.vertices_normal[i0],
                                recpt_face_data.vertices_normal[i1],
                                recpt_face_data.vertices_normal[i2],
                                donor.tri_vert_1 / w_coef,
                                donor.tri_vert_2 / w_coef,
                                donor.tri_vert_3 / w_coef,
                                recpt_face_data.normal, recpt_face_data.normal_mode,
                                vert, z_coef, z_offset))
        return new_verts

    def verts_of_unit_triangle(self, donor):
        # Vertices of the unit triangle.
        # In case xy_mode != BOUNDS, we will never
        # have to recalculate these.
        if self.tri_bound_mode == 'EQUILATERAL':
            donor.tri_vert_1 = self.from2d(-0.5, -sqrt_3_6)
            donor.tri_vert_2 = self.from2d(0.5, -sqrt_3_6)
            donor.tri_vert_3 = self.from2d(0, sqrt_3_3)
        else:
            donor.tri_vert_1 = self.from2d(-1, 0)
            donor.tri_vert_2 = self.from2d(1, 0)
            donor.tri_vert_3 = self.from2d(0, 1)

    def queue_subpatches(self, mode, sub_map_mode, output, face, donor,
                         z_coef, z_offset, w_coef, face_rot):
        # Automatic Z scaling still uses per-subpatch Mathutils lengths.
        if self.z_scale == 'AUTO' or not output.use_array_backend(sub_map_mode, len(donor.verts_v)):
            return False
        # On small polygons the overhead of roll/stack and repeated NumPy
        # allocations outweighs the arithmetic. Prepare the few corners
        # with Mathutils, then queue them together without recursion.
        if sub_map_mode == 'TRI' and donor.tri_vert_1 is None:
            donor.tri_vert_1, donor.tri_vert_2, donor.tri_vert_3 = self.bounding_triangle(donor.verts_v)
        n = len(face.vertices_co)
        def patches(values, center):
            if mode == 'FAN':
                return [(values[i], values[(i+1)%n], center) for i in range(n)]
            if mode == 'SUB_QUADS':
                mids = [(values[i] + values[(i+1)%n])/2 for i in range(n)]
                return [(values[i], mids[i], center, mids[i-1]) for i in range(n)]
            inner = [v.lerp(center, face.frame_width) for v in values]
            return [(values[i], values[(i+1)%n], inner[(i+1)%n], inner[i])
                    for i in range(n)]
        indexes = rotate_list(self.tri_vert_idxs if sub_map_mode == 'TRI' else self.quad_vert_idxs,
                              face_rot)
        corners = np_array([[tuple(p[i]) for i in indexes]
                            for p in patches(face.vertices_co, face.center)], dtype=np_float64)
        normals = None
        if face.normal_mode:
            if (mode == 'FRAME') != self.use_shell_factor:
                normal_center = sum(face.vertices_normal, Vector()) / n
            else:
                normal_center = face.normal
            normals = np_array([[tuple(p[i]) for i in indexes]
                                for p in patches(face.vertices_normal, normal_center)], dtype=np_float64)
        weights = donor.interpolation_weights(sub_map_mode, self.get_other_axes(), w_coef)
        heights = donor.raw_verts_np[:, self.normal_axis_idx()]
        face_normal = tuple(face.normal)
        for i, patch in enumerate(corners):
            output.queue_patch(weights, patch, heights, z_coef, z_offset,
                               None if normals is None else normals[i], face_normal)
            output.set_topology_data(donor, face.index)
        return True

    def process_as_fan(self, sub_map_mode, output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot):
        if self.queue_subpatches('FAN', sub_map_mode, output, recpt_face_data, donor,
                                  z_coef, z_offset, w_coef, face_rot):
            return
        n = len(recpt_face_data.vertices_co)
        tri_faces = [(recpt_face_data.vertices_co[i],
                      recpt_face_data.vertices_co[i+1],
                      recpt_face_data.center) for i in range(n-1)]
        tri_faces.append((recpt_face_data.vertices_co[-1],
                          recpt_face_data.vertices_co[0],
                          recpt_face_data.center))

        if self.use_shell_factor:
            face_normal = sum(recpt_face_data.vertices_normal, Vector()) / n
        else:
            face_normal = recpt_face_data.normal
        tri_normals = [(recpt_face_data.vertices_normal[i],
                        recpt_face_data.vertices_normal[i+1],
                        face_normal) for i in range(n-1)]
        tri_normals.append((recpt_face_data.vertices_normal[-1],
                            recpt_face_data.vertices_normal[0],
                            face_normal))

        for tri_face, tri_normal in zip(tri_faces, tri_normals):
            sub_recpt = recpt_face_data.copy()
            sub_recpt.vertices_co = tri_face
            sub_recpt.vertices_normal = tri_normal
            sub_recpt.vertices_idxs = [0, 1, 2]
            self._process_face(sub_map_mode, output, sub_recpt, donor, z_coef, z_offset, angle, w_coef, face_rot)

    def process_as_sub_quads(self, sub_map_mode, output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot):
        if self.queue_subpatches('SUB_QUADS', sub_map_mode, output, recpt_face_data, donor,
                                  z_coef, z_offset, w_coef, face_rot):
            return
        n = len(recpt_face_data.vertices_co)
        quad_faces = [(recpt_face_data.vertices_co[i],
                      (recpt_face_data.vertices_co[(i+1)%n] + recpt_face_data.vertices_co[i])/2,
                      recpt_face_data.center,
                      (recpt_face_data.vertices_co[(i+n-1)%n] + recpt_face_data.vertices_co[i])/2)
                      for i in range(n)]

        if self.use_shell_factor:
            face_normal = sum(recpt_face_data.vertices_normal, Vector()) / n
        else:
            face_normal = recpt_face_data.normal
        quad_normals = [(recpt_face_data.vertices_normal[i],
                        (recpt_face_data.vertices_normal[i]+recpt_face_data.vertices_normal[(i+1)%n])/2,
                        face_normal,
                        (recpt_face_data.vertices_normal[i]+recpt_face_data.vertices_normal[(i+n-1)%n])/2,
                        ) for i in range(n)]

        for quad_face, quad_normal in zip(quad_faces, quad_normals):
            sub_recpt = recpt_face_data.copy()
            sub_recpt.vertices_co = quad_face
            sub_recpt.vertices_normal = quad_normal
            sub_recpt.vertices_idxs = [0, 1, 2, 3]
            self._process_face(sub_map_mode, output, sub_recpt, donor, z_coef, z_offset, angle, w_coef, face_rot)

    def process_as_frame_quads(self, sub_map_mode, output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot):
        if self.queue_subpatches('FRAME', sub_map_mode, output, recpt_face_data, donor,
                                  z_coef, z_offset, w_coef, face_rot):
            return
        sides_n = len(recpt_face_data.vertices_co)
        inner_verts = [vert.lerp(recpt_face_data.center, recpt_face_data.frame_width)
                       for vert in recpt_face_data.vertices_co]
        if self.use_shell_factor:
            inner_normals = [normal.lerp(recpt_face_data.normal, recpt_face_data.frame_width)
                             for normal in recpt_face_data.vertices_normal]
        else:
            face_normal = sum(recpt_face_data.vertices_normal, Vector()) / sides_n
            inner_normals = [normal.lerp(face_normal, recpt_face_data.frame_width)
                             for normal in recpt_face_data.vertices_normal]

        quad_faces = [(recpt_face_data.vertices_co[i],
                       recpt_face_data.vertices_co[i+1],
                       inner_verts[i+1], inner_verts[i])
                      for i in range(sides_n-1)]
        quad_faces.append((recpt_face_data.vertices_co[-1],
                           recpt_face_data.vertices_co[0],
                           inner_verts[0], inner_verts[-1]))
        quad_normals = [(recpt_face_data.vertices_normal[i],
                         recpt_face_data.vertices_normal[i+1],
                         inner_normals[i+1], inner_normals[i])
                        for i in range(sides_n-1)]
        quad_normals.append((recpt_face_data.vertices_normal[-1],
                             recpt_face_data.vertices_normal[0],
                             inner_normals[0], inner_normals[-1]))

        for quad_face, quad_normal in zip(quad_faces, quad_normals):
            sub_recpt = recpt_face_data.copy()
            sub_recpt.vertices_co = quad_face
            sub_recpt.vertices_normal = quad_normal
            sub_recpt.vertices_idxs = [0, 1, 2, 3]
            self._process_face(sub_map_mode, output, sub_recpt, donor, z_coef, z_offset, angle, w_coef, face_rot)

    def _process_face(self, map_mode, output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot):

        X, Y = self.get_other_axes()
        Z = self.normal_axis_idx()

        output_numpy = self.output_numpy


        if map_mode == 'TRI':
            # Tris processing mode.
            #
            # As interpolate_tri_3d is based on barycentric_transform,
            # here we do not have to manually map donor vertices to the
            # unit triangle.

            i0, i1, i2 = rotate_list(self.tri_vert_idxs, face_rot)
            if donor.tri_vert_1 is None:
                donor.tri_vert_1, donor.tri_vert_2, donor.tri_vert_3 = self.bounding_triangle(donor.verts_v)
            if self.z_scale == 'AUTO':
                z_coef = self.calc_z_scale([recpt_face_data.vertices_co[i0],
                                            recpt_face_data.vertices_co[i1],
                                            recpt_face_data.vertices_co[i2]],
                                           src_lens=self.donor_source_lengths(donor, 'TRI', w_coef)
                                           ) * z_coef

            if output.use_array_backend('TRI', len(donor.verts_v)):
                self.queue_numpy_patch('TRI', output, recpt_face_data, donor,
                                       w_coef, z_coef, z_offset, [i0, i1, i2])
            else:
                new_verts = self.interpolate_tris(recpt_face_data, donor,
                                                  w_coef, z_coef, z_offset,
                                                  i0, i1, i2)
                output.verts_add(np_array(new_verts) if output_numpy else new_verts)
            output.set_topology_data(donor, recpt_face_data.index)


        elif map_mode == 'QUAD':
            # Quads processing mode.
            #
            # It can process Tris, but it will look strange:
            # triangle will be processed as degenerated Quad,
            # where third and fourth vertices coincide.
            # In Tissue addon, this is the only mode possible for Quads.
            # Someone may like that behaviour, so we allow it with setting...
            #
            # This can process NGons in even worse way:
            # it will take first three vertices and the last one
            # and consider that as a Quad.

            i0, i1, i2, i3 = rotate_list(self.quad_vert_idxs, face_rot)
            if self.z_scale == 'AUTO':
                z_coef = self.calc_z_scale([recpt_face_data.vertices_co[i0],
                                            recpt_face_data.vertices_co[i1],
                                            recpt_face_data.vertices_co[i2],
                                            recpt_face_data.vertices_co[i3]],
                                           src_lens=self.donor_source_lengths(donor, 'QUAD', w_coef)
                                           ) * z_coef

            if output.use_array_backend('QUAD', len(donor.verts_v)):
                self.queue_numpy_patch('QUAD', output, recpt_face_data, donor,
                                       w_coef, z_coef, z_offset, [i0, i1, i2, i3])
            else:
                new_verts = self.interpolate_quads(recpt_face_data, donor,
                                                   w_coef, z_coef, z_offset,
                                                   X, Y, Z,
                                                   i0, i1, i2, i3)
                output.verts_add(np_array(new_verts) if output_numpy else new_verts)

            output.set_topology_data(donor, recpt_face_data.index)


        elif map_mode == 'FRAME':
            self.process_as_frame_quads('QUAD', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)
        elif map_mode == 'FRAME_TRI':
            self.process_as_frame_quads('TRI', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)
        elif map_mode == 'FAN':
            self.process_as_fan('TRI', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)
        elif map_mode == 'FAN_QUAD':
            self.process_as_fan('QUAD', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)
        elif map_mode == 'SUB_QUADS':
            self.process_as_sub_quads('QUAD', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)
        elif map_mode == 'SUB_QUADS_TRI':
            self.process_as_sub_quads('TRI', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)
        elif map_mode == 'FRAME_FAN':
            is_fan = abs(recpt_face_data.frame_width - 1.0) < 1e-6

            if is_fan:
                self.process_as_fan('TRI', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)

            else:
                self.process_as_frame_quads('QUAD', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)
        elif map_mode == 'FRAME_QUADS':
            is_sub_quads = abs(recpt_face_data.frame_width - 1.0) < 1e-6

            if is_sub_quads:
                self.process_as_sub_quads('QUAD', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)

            else:
                self.process_as_frame_quads('QUAD', output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)


    def get_map_mode(self, mask, sides_n):
        if self.mask_mode == 'TRANSFORM':
            return  self.transform_modes[mask][0]
        if not mask:
            return  self.mask_mode

        if sides_n == 3:
            return self.tris_as

        if sides_n == 4:
            return self.quads_as

        return self.ngons_as


    def _process(self, verts_recpt, faces_recpt,
                 verts_donor, edges_donor, faces_donor, face_data_donor,
                 frame_widths, z_coefs, z_offsets, z_rotations, w_coefs,
                 face_rots, mask, single_donor, donor_index,
                 normal_mode, custom_normals, face_normals_only=False):

        dense = None
        dense_vertex_normals = None
        if (self.experimental_dense_recipient and
                self.custom_normal == 'NONE' and not self.use_shell_factor and
                self.implementation != 'Mathutils'):
            dense = prepare_recipient_faces(verts_recpt, faces_recpt)
            if dense is not None and not face_normals_only:
                dense_vertex_normals = prepare_vertex_normals(len(verts_recpt), faces_recpt,
                                                              dense[0], dense[1])
                if dense_vertex_normals is None:
                    dense = None
        bm = None if dense is not None else bmesh_from_pydata(
            verts_recpt, [], faces_recpt, normal_update=True,
            markup_face_data=self.custom_normal == 'FACE')
        try:
            if bm is not None:
                bm_verts = bm.verts
                bm_verts.ensure_lookup_table()
                if self.custom_normal == 'VERTEX':
                    for vert, norm in zip(bm_verts, cycle(custom_normals)):
                        vert.normal = norm

                elif self.custom_normal == 'FACE':
                    custom_normals = cycle_for_length(custom_normals, len(faces_recpt))
                    face_layer = bm.faces.layers.int.get("initial_index")
                    for face in bm.faces:
                        face.normal = custom_normals[face[face_layer]]
                normal_cache = RecipientNormalCache(bm_verts, self.use_shell_factor)

            if single_donor:
                verts_donor = [verts_donor]
                edges_donor = [edges_donor]
                faces_donor = [faces_donor]
                face_data_donor = [face_data_donor]

            if self.matching_mode == 'LONG':
                verts_donor_m, edges_donor_m, faces_donor_m, face_data_m = make_repeaters([verts_donor, edges_donor, faces_donor, face_data_donor])
            else:
                if self.donor_matching_mode == 'REPEAT':
                    verts_donor_m, edges_donor_m, faces_donor_m, face_data_m = make_repeaters([verts_donor, edges_donor, faces_donor, face_data_donor])
                elif  self.donor_matching_mode == 'CYCLE':
                    verts_donor_m, edges_donor_m, faces_donor_m, face_data_m = make_cyclers([verts_donor, edges_donor, faces_donor, face_data_donor])
                else:
                    verts_donor_m, edges_donor_m, faces_donor_m, face_data_m = donor_by_index(verts_donor, edges_donor, faces_donor, face_data_donor, donor_index,  len(faces_recpt))

            X, Y = self.get_other_axes()
            Z = self.normal_axis_idx()

            recipient_coords = None
            indexed_source = None
            prepared_donors = OrderedDict()
            output = OutputData(self, len(faces_recpt))

            face_geometry = bm.faces if bm is not None else range(len(faces_recpt))
            # Count exact output sizes without consuming any list-match
            # iterators. Every subpatch transform emits one patch per side,
            # including both branches of the automatic frame modes.
            if (self.join and self.output_numpy and single_donor and
                    len(face_geometry) == len(faces_recpt) and len(verts_donor[0])):
                donor_count = len(verts_donor[0])
                total = 0
                mapped = False
                for face, m in zip(faces_recpt, mask):
                    mode = self.get_map_mode(m, len(face))
                    if mode == 'SKIP':
                        continue
                    if mode == 'ASIS':
                        total += len(face)
                        continue
                    if mode in ('TRI', 'QUAD'):
                        backends = (mode,)
                        count = 1
                    elif mode in ('FAN', 'FRAME_TRI', 'SUB_QUADS_TRI'):
                        backends = ('TRI',)
                        count = len(face)
                    elif mode in ('FRAME', 'SUB_QUADS', 'FAN_QUAD', 'FRAME_QUADS'):
                        backends = ('QUAD',)
                        count = len(face)
                    elif mode == 'FRAME_FAN':
                        backends = ('TRI', 'QUAD')
                        count = len(face)
                    else:
                        mapped = False
                        break
                    if not all(output.use_array_backend(kind, donor_count) for kind in backends):
                        mapped = False
                        break
                    total += count * donor_count
                    mapped = True
                if mapped and total >= DIRECT_BUFFER_MIN_VERTICES:
                    output.allocate_joined_buffer(total)
            face_data = zip(faces_recpt, face_geometry, frame_widths, verts_donor_m, edges_donor_m, faces_donor_m, face_data_m, z_coefs, z_offsets, z_rotations, w_coefs, face_rots, mask, normal_mode)
            for recpt_face_idx, (recpt_face, recpt_face_bm, frame_width, donor_verts_i, donor_edges_i, donor_faces_i, donor_face_data_i, z_coef, z_offset, angle, w_coef, face_rot, m, n_mode) in enumerate(face_data):
                sides_n = len(recpt_face)
                map_mode = self.get_map_mode(m, sides_n)

                if map_mode == 'SKIP':
                    continue
                if map_mode == 'ASIS':
                    # Leave this recipient's face as it was - as a single face.
                    verts = [verts_recpt[i] for i in recpt_face]
                    if self.output_numpy:
                        verts = np_array(verts)
                    output.add_sigle_face(verts, sides_n, recpt_face_idx)
                    continue

                if len(donor_verts_i) == 0:
                    continue
                # Keep input references alive with the cache entry: object IDs
                # cannot be recycled while the cached preparation is in use.
                refs = (donor_verts_i, donor_edges_i, donor_faces_i, donor_face_data_i)
                key = (*map(id, refs), angle)
                donor = prepared_donors.get(key)
                if donor is None:
                    donor = DonorData()
                    donor.input_refs = refs
                    self.verts_of_unit_triangle(donor)
                    donor_verts_o = [Vector(vert) for vert in donor_verts_i]
                    donor.z_size = diameter(donor_verts_o, Z)
                    donor.faces_i = donor_faces_i
                    donor.edges_i = donor_edges_i
                    donor.face_data_i = (cycle_for_length(donor_face_data_i, len(donor_faces_i))
                                         if len(donor_face_data_i) else
                                         [None] * len(donor_faces_i) if output.get_face_data else [])
                    donor.verts_v = self.rotate_z(donor_verts_o, angle)
                    np_verts = np_array(donor.verts_v, dtype=np_float64).reshape(-1, 3)
                    donor.raw_verts_np = np_verts
                    donor.quad_verts_np = np_verts

                    if self.xy_mode == 'BOUNDS' or self.z_scale == 'AUTO':
                        donor.max_x = np_max(np_verts[:, X])
                        donor.min_x = np_min(np_verts[:, X])
                        donor.max_y = np_max(np_verts[:, Y])
                        donor.min_y = np_min(np_verts[:, Y])

                    if self.xy_mode == 'BOUNDS':
                        donor.tri_vert_1 = None
                        donor.quad_verts_np = np_verts.copy()
                        donor.quad_verts_np[:, X] = self.map_bounds(donor.min_x, donor.max_x, np_verts[:, X])
                        donor.quad_verts_np[:, Y] = self.map_bounds(donor.min_y, donor.max_y, np_verts[:, Y])
                    prepared_donors[key] = donor
                    if len(prepared_donors) > 16:
                        prepared_donors.popitem(last=False)
                else:
                    prepared_donors.move_to_end(key)
                z_size = donor.z_size

                if self.z_scale == 'CONST':
                    if abs(z_size) < 1e-6:
                        z_coef = 0
                    else:
                        z_coef = z_coef / z_size


                # Defer gathering indexed corners and normals until a bounded
                # group is flushed. This avoids small arrays and face objects
                # on the common direct TRI/QUAD path.
                if (len(faces_recpt) >= INDEXED_PATCH_MIN_FACES and
                        map_mode in ('TRI', 'QUAD') and
                        output.use_array_backend(map_mode, len(donor.verts_v))):
                    if not isinstance(frame_width, (int, float)):
                        raise Exception(f"Unexpected data type for frame_width: {frame_width}")
                    if indexed_source is None:
                        if recipient_coords is None:
                            recipient_coords = np_array(verts_recpt, dtype=np_float32).astype(np_float64)
                        vertex_normals = (dense_vertex_normals if dense is not None else
                                          (normal_cache.indexed_array() if not face_normals_only else None))
                        indexed_source = (recipient_coords, vertex_normals)
                    if map_mode == 'TRI' and donor.tri_vert_1 is None:
                        donor.tri_vert_1, donor.tri_vert_2, donor.tri_vert_3 = self.bounding_triangle(donor.verts_v)
                    order = rotate_list(self.tri_vert_idxs if map_mode == 'TRI' else self.quad_vert_idxs,
                                        face_rot)
                    indices = tuple(recpt_face[i] for i in order)
                    if n_mode and dense is None:
                        normal_cache.fill_indices(indices)
                    face_normal = tuple(recpt_face_bm.normal) if dense is None else tuple(dense[1][recpt_face_idx])
                    weights = donor.interpolation_weights(map_mode, (X, Y), w_coef)
                    source_lengths = (self.donor_source_lengths(donor, map_mode, w_coef)
                                      if self.z_scale == 'AUTO' else None)
                    output.queue_patch(weights, indices, donor.raw_verts_np[:, Z], z_coef, z_offset,
                                       True if n_mode else None, face_normal, indexed_source, source_lengths)
                    output.set_topology_data(donor, recpt_face_idx)
                    continue

                recpt_face_data = RecptFaceData()
                recpt_face_data.index = recpt_face_idx
                recpt_face_data.normal_mode = n_mode
                direct = map_mode in ('TRI', 'QUAD')
                array_direct = (direct and self.z_scale != 'AUTO'
                                and output.use_array_backend(map_mode, len(donor.verts_v)))
                if dense is None:
                    recpt_face_data.normal = recpt_face_bm.normal
                    if array_direct:
                        if recipient_coords is None:
                            # Match BMesh's single-precision coordinate storage.
                            recipient_coords = np_array(verts_recpt, dtype=np_float32).astype(np_float64)
                        recpt_face_data.vertices_co = recipient_coords[list(recpt_face)]
                        if n_mode:
                            recpt_face_data.vertices_normal = normal_cache.for_face_array(recpt_face)
                    else:
                        recpt_face_data.vertices_co = [bm_verts[i].co for i in recpt_face]
                        recpt_face_data.vertices_normal = normal_cache.for_face(recpt_face)
                        if not direct:
                            recpt_face_data.center = recpt_face_bm.calc_center_median()
                else:
                    corners, normals, centers = dense
                    recpt_face_data.normal = Vector(normals[recpt_face_idx])
                    if array_direct:
                        recpt_face_data.vertices_co = corners[recpt_face_idx]
                        if n_mode:
                            recpt_face_data.vertices_normal = dense_vertex_normals[list(recpt_face)]
                    else:
                        recpt_face_data.vertices_co = [Vector(v) for v in corners[recpt_face_idx]]
                        recpt_face_data.vertices_normal = ([Vector(v) for v in dense_vertex_normals[list(recpt_face)]]
                                                            if dense_vertex_normals is not None else
                                                            [recpt_face_data.normal] * sides_n)
                        if not direct:
                            recpt_face_data.center = Vector(centers[recpt_face_idx])
                recpt_face_data.vertices_idxs = recpt_face[:]
                if not isinstance(frame_width, (int, float)):
                    raise Exception(f"Unexpected data type for frame_width: {frame_width}")
                recpt_face_data.frame_width = frame_width

                self._process_face(map_mode, output, recpt_face_data, donor, z_coef, z_offset, angle, w_coef, face_rot)

            output.flush_patches()
        finally:
            if bm is not None:
                bm.free()

        return output

    def get_data(self):
        verts_recpt = self.inputs['Vertices Recipient'].sv_get(deepcopy=False)
        faces_recpt = self.inputs['Polygons Recipient'].sv_get(default=[[]], deepcopy=False)

        verts_donor = self.inputs['Vertices Donor'].sv_get(deepcopy=False)
        edges_donor = self.inputs['Edges Donor'].sv_get(deepcopy=False, default=[[]])
        faces_donor = self.inputs['Polygons Donor'].sv_get(deepcopy=False, default=[[]])
        face_data_donor = self.inputs['FaceData Donor'].sv_get(default=[[]], deepcopy=False)

        z_coefs = self.inputs['Z_Coef'].sv_get(deepcopy=False)
        z_offsets = self.inputs['Z_Offset'].sv_get(deepcopy=False)
        z_rotations = self.inputs['Z_Rotation'].sv_get(deepcopy=False)
        w_coefs = self.inputs['W_Coef'].sv_get(deepcopy=False)

        frame_widths = self.inputs['FrameWidth'].sv_get(deepcopy=False)
        face_rots = self.inputs['PolyRotation'].sv_get(default=[[0]], deepcopy=False)
        mask = self.inputs['PolyMask'].sv_get(default=[[1]], deepcopy=False)
        if isinstance(mask[0][0], str):
            mask = [[self.transform_dict[mask[0][0]]]]

        thresholds = self.inputs['Threshold'].sv_get(deepcopy=False)
        donor_index = self.inputs['Donor Index'].sv_get(deepcopy=False)

        normal_mode = self.inputs['Normal Mode'].sv_get(deepcopy=False)
        if isinstance(normal_mode[0][0], str):
            normal_mode=[[1 if self.normal_mode == 'MAP' else 0]]
        custom_normal = self.inputs['Custom Normals'].sv_get(deepcopy=False)



        single_donor = self.matching_mode == 'LONG' or len(verts_donor) < 2
        if not single_donor:
            verts_donor = [verts_donor]
            faces_donor = [faces_donor]
            edges_donor = [edges_donor]
            face_data_donor = [face_data_donor]

        return match_long_repeat([verts_recpt, faces_recpt,
                                  verts_donor, edges_donor, faces_donor, face_data_donor,
                                  frame_widths,
                                  z_coefs, z_offsets, z_rotations,
                                  w_coefs, face_rots, mask,
                                  thresholds,
                                  donor_index,
                                  normal_mode, custom_normal]), single_donor
    def process(self):
        if not any(output.is_linked for output in self.outputs):
            return

        objects, single_donor = self.get_data()
        output = OutputData(self)

        for verts_recpt, faces_recpt, verts_donor,\
            edges_donor, faces_donor, face_data_donor,\
            frame_widths, z_coefs, z_offsets, z_rotations, w_coefs, face_rots, \
            mask, threshold, donor_index, \
            normal_mode, custom_normal in zip(*objects):
            n_faces_recpt = len(faces_recpt)

            if get_data_nesting_level(frame_widths) < 1:
                frame_widths = [frame_widths]

            face_normals_only = not any(normal_mode)
            z_coefs, z_offsets, z_rotations, frame_widths, w_coefs, face_rots, normal_mode = \
                make_repeaters([z_coefs, z_offsets, z_rotations, frame_widths, w_coefs, face_rots, normal_mode])
            mask = cycle_for_length(mask, n_faces_recpt)


            new = self._process(verts_recpt, faces_recpt,
                                verts_donor, edges_donor, faces_donor,
                                face_data_donor,
                                frame_widths,
                                z_coefs, z_offsets, z_rotations,
                                w_coefs, face_rots,
                                mask, single_donor,
                                donor_index,
                                normal_mode,
                                custom_normal, face_normals_only)
            if self.join:
                if isinstance(threshold, (list, tuple)):
                    threshold = threshold[0]
                new.join(self.remove_doubles, threshold)
            new.finalize_topology()
            output.extend(new)

        self.outputs['Vertices'].sv_set(output.verts_out)
        self.outputs['Edges'].sv_set(output.edges_out)
        self.outputs['Polygons'].sv_set(output.faces_out)
        self.outputs['FaceData'].sv_set(output.face_data_out)
        self.outputs['VertRecptIdx'].sv_set(output.vert_recpt_idx_out)
        self.outputs['EdgeRecptIdx'].sv_set(output.edge_recpt_idx_out)
        self.outputs['FaceRecptIdx'].sv_set(output.face_recpt_idx_out)

def register():
    bpy.utils.register_class(SvAdaptivePolygonsNodeMk3)

def unregister():
    bpy.utils.unregister_class(SvAdaptivePolygonsNodeMk3)
