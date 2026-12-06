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


def separate_loose_mesh(verts_in, poly_edge_in, *, include_isolated=False):
    """Split connected components using edge/face incidence.

    Return vertices, locally reindexed topology and original topology.
    The historical helper omitted isolated points when several connected
    parts existed. Callers may opt into complete geometry. Both socket
    routes of Separate Loose Parts use that option. Component order is
    deterministic by lowest original vertex index.
    """
    if not len(verts_in):
        return [], [], []
    links = defaultdict(list)
    elements = []
    for element in poly_edge_in:
        if not len(element):
            continue
        root = element[0]
        if root < 0 or root >= len(verts_in):
            raise ValueError('Topology index outside vertex range')
        links[root]
        for index in element[1:]:
            if index < 0 or index >= len(verts_in):
                raise ValueError('Topology index outside vertex range')
            links[root].append(index)
            links[index].append(root)
        elements.append(element)

    remaining = set(range(len(verts_in))) if include_isolated else set(links)
    if not remaining:
        return [], [], []
    components = []
    component_of = {}
    for start in range(len(verts_in)):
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

    # Preserve the old no-reindex shortcut for historical callers.
    if len(components) == 1 and (not include_isolated or len(components[0]) == len(verts_in)):
        return [verts_in], [elements], [elements]

    old_elements = [[] for _ in components]
    for element in elements:
        old_elements[component_of[element[0]]].append(element)
    vertices, topology = [], []
    for indices, old in zip(components, old_elements):
        mapping = {index: i for i, index in enumerate(indices)}
        vertices.append([verts_in[index] for index in indices])
        topology.append([[mapping[index] for index in element] for element in old])
    return vertices, topology, old_elements
