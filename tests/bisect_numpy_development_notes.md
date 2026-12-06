# Bisect NumPy development notes

## Optional Numba experiments

Numba is intentionally not required by the node. Experimental clipping,
topology, remap, face classification and cap-contour kernels were tested
with Python 3.11, NumPy 2.2.6 and Numba 0.61.2. The combined experiment
reduced median warm end-to-end time by 9.8% over NumPy, or 15% for
many separate caps. Individual clipping and topology/remap improvements
were around 2%. The first full JIT cut cost roughly one second, in addition
to import and other kernel compilation.

These experiments did not justify maintaining a second implementation.
They are retained in Git history at commit
`d6b826c52e9f6b9785eea539905451a1cfecc3e2` (including their tests and CI workflow).
The combined experiment was reported in Actions run 47696313697.
No Numba dependency or code path is active in production.

## Geometry and benchmark policy

Exact differential tests against earlier NumPy revisions protect unchanged
output ordering. BMesh comparisons use approximate vertex correspondence and
surface/volume diagnostics, not identical polygon triangulation.
Nested caps use even/odd containment and preserve boundary vertices.
For the nested-cap fixtures, BMesh's positive-side cap winding was
inconsistent with the adjacent faces. Compare consistently oriented volume
as a separate diagnostic and require NumPy winding consistency.
This was confirmed in runs 47712932851 and 47713745645.

Timings include mesh construction and default list conversion, not node-tree
scheduling. Ratios from separate runners are approximate, not evidence of
regression. Prefer paired comparisons on the same runner.
