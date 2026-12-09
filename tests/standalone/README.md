# Standalone area development

No Blender installation is needed for any Auto-mode area calculation.

```sh
python -m pip install numpy
PYTHONPATH=utils/modules python -m unittest discover -s tests/standalone
PYTHONPATH=utils/modules python tests/benchmark_area_numpy.py --max-faces 65536
python -m pip install numba
PYTHONPATH=utils/modules python -m unittest discover -s tests/standalone
PYTHONPATH=utils/modules python tests/benchmark_area_numpy.py --threads 4
```

The benchmark reports first calls separately from warm medians, input conversion
and array/list output. To measure process peak memory, run one backend at a time
with `/usr/bin/time -v` on Linux. That figure includes Python, NumPy, Numba,
reference results and benchmark data, not just kernel temporaries.

The general entry point `areas_from_polygons` supports triangle/quad lists and
arrays, mixed face sizes, and simple ngons. Planar ngons use the oriented
area vector; warped ngons use an independent ScanFill-compatible sweep.
Unsupported sweep projections fall back to dominant-axis triangulation,
which may differ from Blender. Self-intersections
and holes are outside the contract. The strict `dense_areas` entry point
continues to expose individual dense backends. Auto dispatch amortizes JIT
over 5 million faces; Numba is optional. Blender is only used in the separate
integration and legacy-comparison tests and the explicitly selected
Mathutils (Legacy) node mode. The Auto kernel never imports the legacy module.
The 160-case warped ngon reference sample is now a required parity test.

Run the additional general topology benchmark:

```sh
PYTHONPATH=utils/modules python tests/benchmark_area_general.py
```

Large mixed batches reuse one float32 vertex pool. Planar ngons are batched by arity, with bounded corner-count chunks and scalar fallback for warped or degenerate faces.

The dense automatic path starts at 8 faces for NumPy arrays, 32 for NumPy
vertices with face lists, and 64 for vertex lists when conversion is
reasonable. The scalar path caches referenced coordinates only for the
current calculation; no input is mutated or cached between evaluations.
