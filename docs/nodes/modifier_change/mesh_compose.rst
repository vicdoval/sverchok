Mesh Compose
============

Experimental node: combines legacy geometry components into a single Mesh socket.
Each mesh is a value independent of Blender objects. Polygon sizes may vary.

Inputs
------

* **Vertices**: Vertex coordinates, grouped by object.
* **Edges**: Optional explicit edge indices.
* **Faces**: Optional polygon indices, with at least three indices per face.

Linked inputs must have matching object and group counts. No implicit list
matching or automatic edge generation is performed. If only faces are supplied,
the edge component is empty. Supply both inputs to preserve loose edges.

Output
------

* **Mesh**: A list of mesh values, preserving object groups.

Connect the Mesh output to any Vertices/Vector socket (SvVerticesSocket)
to extract vertex coordinates automatically, irrespective of its name.
Generic data sockets (SvStringsSocket) use recognized edge and face names.
The socket's Mesh Component setting can explicitly override automatic conversion. Use :doc:`mesh_decompose` for explicit
conversion. See the Box node for its experimental Mesh output mode.
