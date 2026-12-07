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

from collections import defaultdict
from operator import index as integer_index


def separate_loose_mesh(verts_in, poly_edge_in, *, include_isolated=False):
    """Split connected components using edge/face incidence.

    Return vertices, locally reindexed topology and original topology.
    The historical helper omitted isolated points when several connected
    parts existed. Callers may opt into complete geometry. Component order
    is deterministic by lowest original vertex index. Preserve row order
    and winding. Empty topology rows are ignored.
    """
    count = len(verts_in)
    links = defaultdict(list)
    elements = []
    for element in poly_edge_in:
        if not len(element):
            continue
        indices = [integer_index(i) for i in element]
        if min(indices) < 0 or max(indices) >= count:
            raise ValueError('Topology index outside vertex range')
        root = indices[0]
        links[root]
        for index in indices[1:]:
            links[root].append(index)
            links[index].append(root)
        elements.append(element)

    remaining = set(range(count)) if include_isolated else set(links)
    if not remaining:
        return [], [], []
    components = []
    component_of = {}
    # Do not scan unused vertices when the caller ignores isolated points.
    for start in (range(count) if include_isolated else sorted(links)):
        if start not in remaining:
            continue
        remaining.remove(start)
        stack = [start]
        indices = []
        component_id = len(components)
        while stack:
            index = stack.pop()
            indices.append(index)
            component_of[index] = component_id
            for neighbor in links.get(index, ()):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        components.append(sorted(indices))

    # Keep the historical single-component fast path for existing callers.
    if len(components) == 1 and (not include_isolated or len(components[0]) == count):
        original = poly_edge_in if len(elements) == len(poly_edge_in) else elements
        return [verts_in], [original], [original]

    old_elements = [[] for _ in components]
    for element in elements:
        old_elements[component_of[element[0]]].append(element)
    vertices, topology = [], []
    for indices, old in zip(components, old_elements):
        mapping = {index: i for i, index in enumerate(indices)}
        vertices.append([verts_in[index] for index in indices])
        topology.append([[mapping[index] for index in element] for element in old])
    return vertices, topology, old_elements
