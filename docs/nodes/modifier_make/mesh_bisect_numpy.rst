Bisect (NumPy)
==============

**Experimental alternative to the existing Bisect (BMesh) node.** Both nodes
remain available, with separate identifiers. This node runs its geometry
algorithm in NumPy without ``bpy``, ``bmesh`` or ``mathutils``; those are used
only by the node frontend to interpret Blender's cutting matrix.

Functionality
-------------

Bisect a mesh using the plane defined by the input matrix's translation and
local Z direction. A single cut splits polygons along the plane without
triangulating convex polygons. New intersection vertices are shared between
adjacent faces. Concave polygons are triangulated locally when the plane
actually crosses them.

The default **Inner** and **Outer** settings retain both sides of the mesh.
**Inner** removes the negative side of the plane; **Outer** removes the positive
side. Both enabled produce the section edges without surface faces.

Inputs
------

The socket names, order and list matching modes match the original Bisect node,
so the same inputs can drive both nodes for performance comparisons:

* **vertices:** coordinates of the input mesh.
* **edg_pol:** mesh edges or polygon faces (not a mixture within one mesh).
* **cut_matrix:** plane matrices, with a plane normal along local Z.

Outputs
-------

* **vertices:** resulting vertices.
* **edges:** resulting edges.
* **polygons:** remaining and split polygon faces.

Parameters
----------

* **Inner / Outer:** control which half-spaces are removed.
* **Fill:** cap closed section loops when exactly one side is removed.
  Nested contours preserve holes using triangulated caps; simple isolated
  contours remain n-gons.
* **Per Object:** match meshes and matrices one-to-one; otherwise evaluate each
  input mesh against every matrix independently.
* **Clean Output:** omit empty results.

The node's N-panel contains **Simplify Output** (Flat / None / Join),
**List Match**, **Threshold** (default ``1e-5``) and independent **Output NumPy**
options for vertices and edges. The default outputs are Python lists, matching
the legacy node for benchmarking.

Limitations
-----------

* Fill supports disjoint simple closed contours, including nested loops
  (for example the annular section of a hollow tube). Containment uses
  even/odd parity. Touching, intersecting or very near-degenerate contours
  are not guaranteed to be supported. Complex nested caps can be slower
  than simple caps.
* Fill with neither side removed does not introduce overlapping caps; this
  differs from some legacy Bisect + Fill configurations.
* Very near-degenerate geometry and non-manifold input can produce different
  topology from BMesh. Face/edge ordering is not expected to match BMesh.
* This initial implementation is not yet a replacement for the existing node.
  Compare both visual output and performance before deciding on migration.

Benchmark
---------

Compare both nodes in one tree with identical inputs, **Inner**, **Outer**,
**Fill**, **Threshold**, and **Per Object** settings. Enable Sverchok's per-node
timing display, and measure after a warm-up. Alternatively run the isolated
Blender benchmark from the repository root:

.. code-block:: bash

    blender --background --factory-startup \
      --python tests/benchmark_mesh_bisect_numpy_blender.py -- \
      --cuts 12 --runs 7 --keep positive

This measures the BMesh and NumPy paths on identical subdivided cube data,
including construction/output conversion but excluding Sverchok's node-tree
scheduling. It reports medians; no performance advantage is assumed.
