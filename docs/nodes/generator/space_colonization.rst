Space Colonization
==================

Functionality
-------------

Generate a forest of branching edges from attraction points. Each active
attractor is assigned to its closest eligible branch vertex within the
influence radius. For each generation, the assigned unit vectors are summed,
normalized, combined with the tropism vector and normalized again. Branch
vertices advance by the branch length; reached attraction points are consumed.
A vertex stops growing when its child limit is reached, and its remaining
attractions are reassigned.

This is useful for trees, leaf veins, organic networks and branching
architectural structures. Roots in one object share that object's attractors;
separate objects grow independent forests.

The node is adapted from elfnor's Space Tree Generator (CC0 1.0):
https://github.com/elfnor/spacetree-sverchok/blob/master/snl_tree_generator.py
Unlike the original SNL, it has deterministic limits and right-handed tip
frames, including vertical segments.

Inputs
------

* **Attractors**: point cloud(s) to colonize.
* **Root Points**: starting vertices per forest. An empty root list uses the
  origin; multiple roots share one attraction cloud.
* **Max Iterations**: maximum growth generations (default 100).
* **Max Vertices**: maximum total vertices per forest, including roots
  (default 100000). Zero disables the limit.
* **Branch Length**: positive length of a new edge (default 0.05).
* **Kill Distance**: distance at or below which an attraction is consumed,
  including points already reached by roots (default 0.05).
* **Influence Radius**: distance below which a branch attracts a point
  (default 2). Zero means unlimited influence.
* **Max Children**: maximum children of each vertex (default 2).
* **Tip Radius**: radius of a vertex with no children (default 0.01).
* **Radius Exponent**: radius of each branch is Tip Radius multiplied by
  the number of descendant tips to the power 1 / Radius Exponent
  (default 2).
* **Tropism**: vector added to the normalized attraction direction (default
  zero). For example (0, 0, 0.2) biases growth upwards.

No edges are added when attraction directions cancel or the tropism cancels
the result. Growth stops automatically when all attractions have been consumed,
no eligible branch advances, or a deterministic limit is reached.
If the vertex cap is reached during a generation, the remaining available slots
are filled in parent-index order. There is no implicit time limit.

Object-level list matching supports Repeat Last, Cycle and Short. Scalar and
tropism socket values are matched per object. Empty attraction clouds preserve
their position as empty outputs.

Outputs
-------

* **Vertices**, **Edges**: open branching topology; suitable for Skin and
  other mesh generators.
* **Radii**: radius per vertex, computed from the number of downstream tips.
* **Tips Mask**: true for vertices with no children (also isolated roots).
* **Tip Matrices**: one transformation for each tip that has an incoming edge.
  X follows the final edge, Y and Z complete a right-handed frame, and the
  translation is the tip position. The matrices follow vertex order, flattened
  across objects as usual for the Matrix socket. Isolated roots have no frame.
* **Parent Index**: index of each parent; -1 identifies roots.
* **Generation**: generation of each vertex; roots have generation 0.
* **Remaining Attractors**: unconsumed input points, including points beyond
  the influence radius.
* **Stop Reason**: one string per forest: all_attractors_reached, no_growth,
  max_iterations, max_vertices, or empty_input.

Only connected outputs are materialized.

N-panel
-------

* **Implementation**:

  * **Auto** (default): SciPy spatial search if available, otherwise NumPy.
    No JIT startup cost.
  * **NumPy**: bounded-memory NumPy computations; no optional packages.
  * **SciPy**: uses KDTree searches when available, otherwise NumPy.
  * **Numba**: optional compiled serial distance and attraction-update
    kernels without SciPy; often fastest on dense attraction clouds.
  * **Numba + SciPy**: compiled kernels with optional KDTree spatial search.
    Can be advantageous for large, sparse clouds with short influence radii.

  Initial Numba use can be slower because of JIT compilation. If Numba
  cannot initialize, the node falls back to SciPy or NumPy with a warning.

* **List Match**: how to match object counts and input parameters.
* **Output NumPy**: return NumPy arrays for numerical outputs instead of
  Python lists; Matrix and Stop Reason socket conventions are unchanged.

Example
-------

Generate a random point cloud inside a sphere, translate it above the origin,
and connect it to Attractors. Connect one root at the origin and use an
Influence Radius large enough to reach the cloud. Connect Vertices, Edges and
Radii to a Skin node (or construct tubes along the edges). Tip Matrices can
place leaves or other instances at the terminal branches. Remaining Attractors
can be visualized to diagnose incomplete colonization.

Standalone kernel and testing
-----------------------------

The numerical kernel (utils/modules/space_colonization.py) imports only
Python standard library modules and NumPy, with optional SciPy and Numba.
It does not use bpy, Mathutils, BMesh, or Sverchok. The thin node adapter only
converts tip frames to native Matrix socket values when linked.

From the repository root:

.. code-block:: python

    # PYTHONPATH=utils/modules python
    from space_colonization import SpaceColonization

    tree = SpaceColonization(
        [[0, 0, 1], [1, 0, 1]],
        branch_length=0.1, kill_distance=0.05,
        backend="AUTO",
    )
    tree.iterate()
    vertices = tree.vertices()
    edges = tree.edges()
    radii = tree.radii()

.. code-block:: bash

    PYTHONPATH=utils/modules python -m unittest discover -s tests -p 'space_colonization_standalone_tests.py'
    PYTHONPATH=utils/modules python tests/benchmark_space_colonization.py
    bash ./run_tests.sh 'space_colonization_*tests.py'

Optional dependencies can be installed from Sverchok's preferences.
The standalone tests also exercise the compiled backend when Numba is installed.
