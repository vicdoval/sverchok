Mesh Socket developer contract (experimental)
=============================================

Two interfaces, one geometry algorithm
-------------------------------------

Independent geometry algorithm improvements and bug fixes should be reviewed
in separate upstream master PRs first. Mesh Socket changes should reuse the
accepted implementation. See :doc:`mesh_socket_complexity_audit` for the
refactoring priorities and acceptance gates.

A hybrid node keeps its existing component sockets and defaults. It must
execute the same geometric kernel for either representation. Preserve
matching, nesting, output ordering, precision, and non-geometry parameters.
Do not construct SvMesh values on the Components-only route just to execute
a kernel. Pack a result only when its Mesh output is linked. If a node has
special grouping semantics, define them explicitly and test equivalence.

Data ownership
--------------

SvMesh owns immutable bytes and immutable shape/dtype metadata. Each public
array accessor creates a fresh read-only NumPy view; a face accessor creates
a fresh RaggedArray wrapper. Modifying the shape or dtype of a local view
does not alter another consumer. with_vertices creates independent vertex
storage and shares unchanged immutable topology. This is a cooperative
Python API contract, not a sandbox against native memory writes, ctypes,
or deliberate bypass of private fields. Never pass immutable storage to
an algorithm that writes through native pointers.

Use the adapters in utils/mesh/sv_mesh_core/adapters.py:

* PYDATA (default): independent mutable lists for existing kernels.
* NUMPY_COPY: independent writable buffers, including ragged topology.
* NUMPY_READONLY: views over immutable storage; only for audited read-only kernels.

Do not change RaggedArray globally. Do not require BMesh inside SvMesh.
Convert at the algorithm boundary for Blender-dependent code.

Testing
-------

For each new hybrid modifier, compare Components -> Components,
Components -> Mesh, Mesh -> Components, Mesh -> Mesh and both output
representations. Test branches, empty and wire geometry, nested groups,
topological indices and ordering, and unchanged inputs. Preserve the
legacy route's performance; measure before claiming a speedup.


Implicit conversions
--------------------

Mesh to SvVerticesSocket always extracts vertex coordinates by socket type,
including sockets named Origin, Direction or Normals. No normal or direction
calculation is implied. Generic SvStringsSocket conversion uses recognized
semantic names for edges and faces. Explicit Mesh Component settings take
precedence, including None to prohibit conversion. Conversion preserves
nesting and supplies independent Python lists.


Development branch defaults
---------------------------

New hybrid nodes start in Mesh mode on this branch. RNA defaults remain
Components for compatibility with previously saved .blend files. JSON
import restores Components when an older file does not specify a geometry
mode. Existing links remain visible when modes change.
