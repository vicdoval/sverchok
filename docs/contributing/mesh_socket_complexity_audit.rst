Mesh Socket complexity audit
============================

Scope and baseline
------------------

Snapshot: feat/mesh-socket at 37eff7b692b248f18a65d4ace844ddb4a633d0ff.
Compared to the fork's master (a5a37993533c635f194a28b90698b04f579ed659):
49 Python node files, 1774 added and 354 removed lines (1420 net).
These are diff line counts, not a cyclomatic complexity measurement or an
estimate of buffer-management overhead alone. The comparison includes UI,
compatibility, bug fixes, algorithm changes, and two new nodes. The manual
review focused on the shared APIs and representative high-complexity nodes.
The combined viewer and packing branches were reviewed separately, not
included in those counts.

Largest node diffs (added/removed): Matrix Apply & Join 150/20, Mesh Join
110/17, Mirror 60/23, Viewer Draw 43/25, Merge by Distance 52/10.
The substantial changes are primarily matching, dynamic socket grouping
and legacy compatibility, not buffer ownership.

Release scope: two sequential architecture PRs
-----------------------------------------------

Phase 1: a transport-only Mesh Socket
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first PR is a minimal, performance-neutral geometry transport layer.
Treat a mesh as an atomic Python object containing the existing vertices,
edges and polygons; it is not a file, a serialized Blender mesh, or a new
geometry algorithm. Retain the component representation produced by the
existing node (Python lists or NumPy arrays). Do not require conversion to
float64, ragged polygon storage, immutable byte serialization, or a dense
array merely to pass through the socket.

A coordinate-only operation may create a new mesh value with new vertices
and direct references to unchanged edges and polygons. Share the component
objects, not the entire previous mesh. No topology cache, explicit
reference counting, memory pools, BMesh reuse or viewer acceleration.
Sharing is allowed only if vertex identity/order is preserved. The wrapper
being immutable does not make its contents immutable: audit consumers for
in-place writes and preserve the existing socket copy policy, with explicit
private copies before modifying borrowed data. Do not silently expose
writable shared buffers to an unaudited consumer.

Keep the same geometric kernels, matching, nesting, indices, masks, and
existing component outputs. Define a small common read/publish interface
and avoid two independent algorithm paths. The Components-only route
must not construct mesh wrappers or perform new conversions. A mesh-only
link must not materialize unused components. Mixed-mode connections must
retain correctness and existing saved tree compatibility. Migrate a small
vertical slice first (generator, deformation, topology modifier, analyzer,
viewer) before expanding coverage.

Acceptance: benchmark the wrapper and actual linked node pipelines against
the corresponding unchanged component layout, separately for lists and
NumPy, with the same kernels, output settings and exact viewer behavior.
Include branched consumers, mixed polygon sizes, full and incremental
evaluation, and memory retention. Expect no material regression outside
normal benchmark variance; report wrapper overhead on tiny meshes rather
than claiming literally zero cost. Require parity and branch isolation
before enlarging the first PR.

Phase 2: optional representation and execution optimizations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only after Phase 1 is validated, review a separate PR (or small independent
PRs) for compact immutable NumPy storage, ragged/dense face buffers,
topology metadata and caches, optimized packing, direct-buffer analyzers,
and exact topology-aware Mesh Viewer updates. Each optimization needs its
own evidence and should not complicate the Phase 1 API.

The existing experimental byte-buffer core and benchmark branches are useful
reference implementations, not the required Phase 1 design. Preserve them
for comparison, rather than automatically merging the optimizations into
the first architecture PR.

Independent geometric algorithms and correctness fixes continue to go to
upstream master first, with their own tests/benchmarks. Neither architecture
phase should carry an unrelated kernel optimization.

Experimental ownership design (Phase 2 candidate)
-------------------------------------------------

The existing experimental implementation uses immutable bytes, fresh read-only NumPy views, and explicit copies when
a kernel writes. with_vertices allocates new vertex storage; it shares
edge/face buffers without copying them. This is not zero-copy coordinate
output. Its same-count check is necessary but not sufficient: the caller
must preserve vertex identity/order. Never reuse topology when a kernel
reorders vertices or changes their correspondence, even if counts match.

Consider an internal immutable topology value (edges, face indices,
offsets, uniform width, eventually audited topology-derived caches).
Keep the public API stable; benchmark the refactor before adding caches.
Topology identity must not retain old coordinate buffers unnecessarily.
Do not add mutable shared BMesh, reference counting, memory pools or
unsafe ownership transfer. A cached topology-derived value must itself be
immutable and independent of vertex positions.

Priority 0: a clear algorithm boundary
--------------------------------------

* An algorithm or geometry bug fix independent of the socket belongs in
  a standalone PR targeting nortikin/sverchok master, based on upstream
  master. Include tests and, for performance, a before/after benchmark.
  Integrate upstream first, then merge/rebase the Mesh Socket branch onto
  the accepted implementation. Do not fork the same kernel by socket type.
* Area vectorization is the first extraction candidate (optional NumPy
  kernel; current legacy fallback and rounding policy remain explicit).
  The isolated branch perf/area-numpy has no Mesh Socket dependencies.
* Separate Loose Parts changes connected-component ordering and inclusion
  of isolated vertices; coordinate with its independent MK2 development.
  Do not silently change old-node output or duplicate its algorithm.
* Matrix Apply & Join index-offset fixes, Mesh Join empty/NumPy checks,
  BMesh cleanup, and other geometry edge cases belong in independent
  correctness PRs where applicable.
* Buffer packing, immutable views, socket conversion, and reuse of
  unchanged topology are architecture work, not new geometry algorithms.
  If optimizing general BMesh import/export or legacy viewer updates,
  separate the shared algorithm improvement from the Mesh adapter.

Priority 1: reduce repeated node glue
-------------------------------------

SvMeshSocketMixin currently requires repeated calls to sync inputs/outputs,
init sockets, draw geometry modes, and add mute/internal links. Centralize
these policies in explicit reusable helpers. Keep concrete RNA declarations
until tests establish a Blender-safe registration mechanism; do not hide
them in a dynamic decorator or replace existing node IDs.

Introduce an unambiguous canonical V/E/F adapter contract. Today
read_geometry_components returns all three trees for Mesh but only the
declared sockets for Components (e.g. Area declares vertices/polygons).
Distinguish omitted topology from empty topology and an empty collection
from an empty mesh. Keep legacy socket names separate from component roles.
Allow selective component extraction: an analyzer should not materialize
unused edges. A kernel must declare its writable-list or read-only NumPy
requirement independently of its output format.

Avoid unconditional legacy sv_set in write_geometry_components when only
Mesh is linked, but preserve legacy output availability/caching semantics.
Do not remove cached output behavior until link changes, mute, unlinked
outputs, and re-evaluation have been tested. Do not normalize the legacy
input path through SvMesh.

Priority 2: unify execution and matching
---------------------------------------

Move, Rotate and Scale already share SvMeshDeformerMixin. It couples
input representation to constant[1] (output_numpy), requires per-node
legacy packing, and introduces a second tree traversal in deform_mesh_tree.
Define explicit input representation and output formatting policies.
Consolidate publication and matching, retaining the existing arithmetic.
Extend this pattern cautiously to Randomize and Mirror. Mirror currently
materializes coordinates twice in its native path and has local matching
and publication glue. Transform Mesh has a different topology-consuming
kernel and should not be forced into a vertex-only abstraction.

SvRecursiveNode has Mesh input/output branches and positional V/E/F names
with None placeholders. Use explicit component roles, preserve parameter
preprocessing, matching and nesting; do not assume the first output is
always the logical output when a Mesh socket is appended. Add parity
tests for nested empty groups, mixed object types, repeat/cycle/short/cross
matching, and output-only/both routes.

Matrix Apply & Join needs atomic mesh/matrix matching and supports both
topology-preserving and topology-changing results. Mesh Join needs dynamic
groups of sockets and matrix alignment. Keep their special semantics in
dedicated adapters, not in every node or in a universal over-generalized
mixin. Extract reusable behavior only after parity tests protect the
existing ordering and group IDs.

Priority 3 (Phase 2): keep viewer complexity out of nodes
-----------------------------------------------

The experimental combined viewer branch adds exact target connectivity
verification to safely reuse Blender topology after a coordinate-only
update. This is not the same as the legacy sampled heuristic. Move cache
ownership and Blender-specific update policy to a viewer utility. Cache a
topology handle, not the entire prior SvMesh (which retains vertices).
Keep one bounded entry per output object and invalidate on removal,
representation changes, edit mode, shape keys, matrix/merge changes,
file reload, undo/redo and target replacement. Test external connectivity
edits with equal counts, loose edges, multiple objects, material and
matrix changes, and geometry reset. Do not rely solely on object pointer
or topology counts.

Priority 4: measure representation overhead separately
-------------------------------------------------------

Combined CI 48114266753, 65,025 vertices, 64,516 faces, ms:
Mesh combined 1095.81 full / 100.66 update; optimized hybrid legacy
663.59 full / 116.53 update; NumPy + vectorized Area with exact rebuild
1130.83 full / 503.03 update; Mesh + vectorized Area with exact rebuild
1097.34 full / 447.16 update. Fast legacy viewer is heuristic, so its
comparison is not an equivalent correctness guarantee.
Packing CI 48114455895: 65,536 quad list faces 70.34 to 32.07 ms (2.19x);
mixed faces 68.99 to 68.89 ms (essentially unchanged).
These are same-run comparisons, not general performance guarantees.

The benchmark calls real node process methods and production socket
transfers, but excludes scheduler and UI/GPU rendering. Peak RSS includes
Blender startup. Full graph tests should compare the same upstream kernels,
report full vs incremental evaluation, and include mixed faces and branching
consumers. No acceptance criterion should require an absolute speedup on
all meshes.

Acceptance gates
----------------

* Existing saved .blend / JSON, legacy component-only trees and legacy
  algorithms retain behavior. No master changes from the architecture PR.
* Compare Components -> Components, Components -> Mesh, Mesh -> Components,
  Mesh -> Mesh and BOTH with linked/unlinked outputs and mode switching.
* Test nested groups, empty and wire geometry, topology order, auxiliary
  indices and masks, matching behavior, mute, and shared branched inputs.
* Test input immutability, read-only view metadata isolation and that
  with_vertices only shares valid unchanged topology.
* Benchmark each performance change using the same kernels and runner.
* Reduce node-local code and special branches; do not merely move
  duplication into a more complicated abstraction.
