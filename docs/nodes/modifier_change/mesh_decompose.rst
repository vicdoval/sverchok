Mesh Decompose
==============

Experimental node: extracts components from a Mesh socket. Mesh objects remain
unchanged and the output lists can be modified independently.

Input
-----

* **Mesh**: A list of mesh values (possibly nested).

Outputs
-------

* **Vertices**: Vertex coordinates.
* **Edges**: Explicit edge indices.
* **Faces**: Polygon indices.

Object grouping is preserved. These outputs are ordinary Sverchok Python lists.
The node does not infer missing edges or change topology. See :doc:`mesh_compose`.
