Mesh sockets
============

A Mesh socket carries vertices, edges and faces together as one geometry
value. Each mesh keeps its own connectivity and can be part of a list or
nested group of meshes. Mesh sockets complement the traditional Vertices,
Edges and Faces sockets; they do not replace them.

Getting started
---------------

Select a participating node and open the Sverchok node settings in the
N-panel. Depending on the node, one or both options are available:

* **Geometry Input**: Components or Mesh.
* **Geometry Output**: Components, Mesh or Both.

Components is the default, so existing trees do not need to be migrated.
Selecting Mesh hides unused component sockets without disconnecting
existing links. Select Both to expose both output representations.

For example, set Plane's Geometry Output to Mesh, set Move's Geometry
Input and Output to Mesh, and set Mesh Viewer's Geometry Input to Mesh.
Connect the Mesh sockets of those three nodes.

When both input representations are linked, the selected representation
takes precedence. An existing linked representation can be used as a
fallback if the selected representation is not connected.

In socket-aware Link Search, compatible Mesh variants are available
directly when dragging a Mesh connection.

Combining representations
--------------------------

Use :doc:`../nodes/modifier_change/mesh_compose` to combine aligned
component collections from a node that does not have a Mesh output.
Use :doc:`../nodes/modifier_change/mesh_decompose` when a downstream
node needs traditional geometry sockets.

Mesh Compose requires matching object/group structures for connected
components. Omit an unconnected edge or face domain. An omitted domain
is empty: edges are not automatically inferred from faces. Indices must
refer to the vertices of the same mesh.

The output of a generator can contain points only, wire geometry, or
faces without explicit edges. Downstream algorithms still have their
usual topology requirements.

Masks, matrices, normals, face data, material indices and other
per-element data remain separate sockets in this version. Mesh sockets
do not automatically transfer attributes through topology changes;
use the existing data and provenance outputs where available.

Examples
--------

In the example menu under Introduction:

* Mesh transport - Bevel and legacy viewer: the source supplies both
  traditional and Mesh outputs to independent branches.
* Mesh transport - Compose and Decompose: a Mesh branch passes through
  a traditional component node and returns to Mesh, alongside another
  branch using the original geometry.

These examples require a Sverchok version with Mesh socket support.

Performance and compatibility
-----------------------------

Lists and NumPy arrays retain their existing formats. Both output mode
and read-only consumers can share component references without copying
geometry. Mesh transport alone is not a new geometric algorithm or a
guarantee of faster execution.

Deformation that shares topology must preserve vertex count and ordering.
Parameter matching that changes vertex count cannot reuse the original
connectivity. In such a case use traditional components, or match the
parameters to the source vertices.

Native Mesh input in Merge by Distance is supported by GRID; use
traditional components with the legacy BMesh backend. For Matrix Apply
to Mesh, requesting a Mesh output from traditional component inputs
requires compatible object/group structures.

Node groups can expose Mesh inputs and outputs. The ordinary group-node
limitations continue to apply.

For implementation details, see
:doc:`../contributing/mesh_transport_phase1`.
