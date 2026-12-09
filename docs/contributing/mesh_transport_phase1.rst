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
No Area changes. No implicit geometry component extraction in this phase.
The original kernels and viewer settings remain unchanged.

Move shares edges and faces by reference only when vertex count and
correspondence remain unchanged. Other nodes use their existing kernels.
The first benchmark compares lists against lists and NumPy against NumPy,
with the same output settings and full viewer rebuild in each mode.
CI measures actual node processing and socket transfers, not Blender
viewport rendering or scheduler overhead. This is a pilot; saved trees,
matching, mute, branching and broader node coverage need validation before
an upstream PR. Independent algorithm improvements go upstream separately.
