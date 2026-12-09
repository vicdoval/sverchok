Mesh Decompose
==============

Functionality
-------------

Extract the original components of a Mesh value. Only connected outputs
are extracted. Lists, NumPy arrays, polygon sizes and group structure
are preserved.

Inputs
------

* **Mesh** - one or more geometry values, optionally in nested groups.

Outputs
-------

* **Vertices** - original vertex coordinates.
* **Edges** - explicit edge index pairs.
* **Faces** - original polygon index lists.

The components follow the ordinary Sverchok socket data ownership
contract: consumers must not mutate borrowed data. No geometry conversion
or edge reconstruction takes place.

Example
-------

Connect the Mesh output of Plane or Subdivide to Mesh Decompose and
connect the components to an existing node that uses traditional sockets.

See also: :doc:`mesh_compose`.
