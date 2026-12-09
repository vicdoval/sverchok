Mesh Compose
============

Functionality
-------------

Wrap existing vertices, edges and faces into a Mesh value without
converting lists or NumPy arrays. Components are shared by reference.
Use Mesh Decompose to retrieve the individual components.

Inputs
------

* **Vertices** - vertex objects or nested groups of vertex objects.
* **Edges** - optional edge index pairs.
* **Faces** - optional polygon index lists, including mixed polygon sizes.

Connected component trees must have matching object and group counts.
Unconnected topology inputs represent empty topology. Indices must refer
to the supplied vertices. The node does not infer edges or validate every
index.

Outputs
-------

* **Mesh** - geometry values preserving the object/group structure.

Example
-------

Connect Plane's Vertices, Edges and Polygons outputs to Mesh Compose.
Connect its Mesh output to Move with Geometry Input set to Mesh.
Set Move's Geometry Output to Mesh and connect to Mesh Viewer in Mesh mode.

See also: :doc:`mesh_decompose`.
