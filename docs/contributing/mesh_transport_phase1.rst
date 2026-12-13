Mesh Socket: phase 1
====================

An atomic geometry value holds references to the existing vertices, edges
and faces. There is no required dtype, packing, serialization, topology
cache or new geometric algorithm. Lists and NumPy arrays retain their
original representation. The wrapper is frozen; its components are not.
Borrowed components must be treated as read-only, just like traditional
socket data read with deepcopy=False. Mesh input sv_get() with the default
copy policy returns private copies; audited read-only nodes borrow data.
Mesh Compose and Mesh Decompose are explicit representation boundaries.
Decompose publishes borrowed components with the normal component socket
contract, not immutable arrays. Do not write to borrowed components.

In the N-panel, choose Geometry Input/Output on participating nodes.
Components remains the default for new and existing trees. Both output
representations may be connected. The selected input representation takes
precedence when both are connected, and existing linked sockets stay visible.
The pilot covers Plane, Move, Subdivide, Calculate Normals and Mesh Viewer.
It has since been extended to generators, deformers, analyzers, modifiers,
spatial generators and Objects In Lite. No Area changes. No implicit
geometry component extraction in this phase. The original kernels and
viewer settings remain unchanged.

Move shares edges and faces by reference only when vertex count and
correspondence remain unchanged. Other nodes use their existing kernels.
The first benchmark compares lists against lists and NumPy against NumPy,
with the same output settings and full viewer rebuild in each mode.
CI measures actual node processing and socket transfers, not Blender
viewport rendering or scheduler overhead. The initial pilot is covered by JSON and .blend round-trip tests, nested
matching and branching tests. Coverage of other nodes is representative,
not exhaustive. The regression suite also covers group interfaces and JSON group
round trips, real hybrid graphs, mute routing and Link Search variants.
Independent algorithm improvements go upstream separately. Matrix Apply
to Mesh includes a separately prepared topology-offset correction.

Producer and consumer contract
------------------------------

Geometry inputs are useful when the algorithm consumes existing
connectivity. Point generators and UV Connection retain their point or
row inputs and expose only a Mesh output. A producer may omit edges
when its existing result has only vertices and faces. Mesh does not
implicitly derive edges from faces. Scalar or vector attributes, masks,
matrices and provenance remain separate sockets; they are not stored
in the phase 1 wrapper.

Geometry Output Both does not create independent copies of the components.
In-place writers must request private copies, and topology-changing nodes
must return new connectivity if indices or correspondence change.
Deformers must preserve vertex count and ordering when sharing topology.
Compose and Decompose preserve the existing component nesting contract.

Validation
----------

The CI runs all mesh_transport*_tests.py tests explicitly and the normal
Sverchok suite. The separate-process benchmark records median total and
per-node times, along with process peak RSS (which includes Blender startup).
The paired benchmark additionally runs two equivalent node trees in the
same Blender process, warms up both and alternates execution order. It
records individual trial times and the median paired time ratio for each
representation and phase. Do not compare memory consumption of the two
trees in this paired benchmark; both are alive in the same process.

The benchmark validates geometry and identical viewer settings but does
not measure GPU drawing or the interactive scheduler. The chosen chain
is not sufficient to certify performance of all migrated nodes.

Borrowed data audit
-------------------

The test-only borrowing audit instruments SvMeshSocket.sv_get for
read-only input requests. Each regression test snapshots the original
component values at first borrow and verifies them after test cleanup.
It checks list and tuple shapes, array dtype, shape and values, including
shared components across several consumers. It reports observed socket
names and read counts. This detects persistent mutations in covered
paths, not temporary writes restored before the end of a test, and is
not a proof about untested kernels. No snapshots are made in production.

Release scope
-------------

Phase 1 deliberately does not require migrating every node. The
existing component interface remains supported. The dedicated Mesh Draw
visualizer is an independent development until its viewport behavior is
reviewed. Area, Bisect and Inset Faces are not migrated here, to avoid
overlapping their separate development. Optimized packed geometry,
internal attributes and topology caches are future work.
