# Pulga physics performance and validation

## Reproduce

Run the normal Sverchok tests (see `run_tests.sh`). The CI installs compatible
NumPy, SciPy and Numba versions and checks five fresh Blender processes:
neither optional dependency, SciPy only, Numba only, both, and JIT disabled.
The dependency checks exercise the linked Springs/Dynamic/Equilibrium nodes
and trajectories at 1, 10, 100 and 1000 iterations.

The historical script compares actual separate source checkouts in Blender.
Create a checkout of the baseline commit named `sverchok` in a separate
directory, then run from the candidate checkout (set BLENDER to your binary):

```bash
SCRIPT="$PWD/tests/pulga_historical_benchmark.py"
BASE=/absolute/path/to/baseline/sverchok
PULGA_CHECKOUT="$BASE" PULGA_BASELINE=1 PULGA_BENCH_OUT=/tmp/pulga-old.json \
  "$BLENDER" -b --factory-startup --python-exit-code 1 --python "$SCRIPT"
PULGA_CHECKOUT="$PWD" PULGA_BASELINE=0 PULGA_BENCH_OUT=/tmp/pulga-new.json \
  "$BLENDER" -b --factory-startup --python-exit-code 1 --python "$SCRIPT"
python "$SCRIPT" /tmp/pulga-old.json /tmp/pulga-new.json
```

Both checkouts should use the same Blender binary and dependency versions;
the script verifies module provenance. The candidate checkout directory must
also be named `sverchok`. The comparison Python needs NumPy. For comparable
cold-start measurements use separate, initially empty Numba cache directories
and the same thread settings for both processes. For warmed measurements,
the median excludes the first iteration, but may still include lazy
adjacency construction or other initialization. No timing threshold is
used as a correctness assertion.

## Recorded reference run

Baseline: `a5a37993533c635f194a28b90698b04f579ed659`.
Candidate benchmark branch: `b7682cc48b3ddc841cd0820f8d6e39a33e8184d6`.
Blender 4.5.10, NumPy 2.2.6, SciPy 1.16.3, Numba 0.61.2,
up to four Numba threads. Times below are rounded milliseconds per step.

| Fixture | Baseline | Candidate | Median speedup | Total speedup |
| --- | ---: | ---: | ---: | ---: |
| Spring net, 1024 | 0.355 | 0.057 | 6.27x | 3.61x |
| Spring net, 4096 | 1.201 | 0.260 | 4.62x | 3.49x |
| Exhaustive particles, 1024 | 36.480 | 17.548 | 2.08x | 2.02x |
| Exhaustive particles, 2048 | 150.255 | 33.875 | 4.44x | 4.31x |
| KDTree particles, 1024 | 1.647 | 1.435 | 1.15x | 1.12x |
| KDTree to Spatial Hash, 1024 | 1.634 | 0.481 | 3.40x | 2.66x |
| Lite, 1024 | 42.148 | 0.883 | 47.72x | 31.95x |
| Lite, 4096 | 617.729 | 3.706 | 166.67x | 144.21x |

All final states passed numerical comparison; six were exactly equal, the
other two differed only by float64 roundoff. Total timings include setup and
first invocation; cache warmth was not isolated in this recorded run.
These are scenario-specific core timings, not node-tree, output conversion,
viewport or Blender object generation timings.

The bounded exhaustive NumPy route reduced tracked Python/NumPy allocation
peak from about 216 MB to 9.3 MB for a 2048-particle fixture, but was slower.
The bounded JIT route was about three times faster than the preceding dense
JIT engine in that separate test. These are not process RSS measurements.

## Scope and limitations

Numba and SciPy remain optional. Automatic dispatch thresholds are heuristics,
not hardware-specific tuning. Spatial results may still be quadratic in dense
clouds, and exhaustive traversal remains quadratic in time. No fastmath or
unordered parallel accumulation is introduced. Tension Only is an opt-in
modular Springs Force law, supported by the dynamic and equilibrium solvers;
Lite retains ordinary bilateral springs.

CI evidence: [historical run](https://github.com/vicdoval/sverchok/actions/runs/49030784415),
[dependency and node audit](https://github.com/vicdoval/sverchok/actions/runs/49030724212).
The node audit uses real connected sockets and manually invokes process()
with explicit data transfer, not the full tree scheduler.
