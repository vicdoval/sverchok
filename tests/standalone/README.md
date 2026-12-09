# Standalone area development

No Blender installation is needed for the dense triangle/quad kernels.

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

The standalone kernel supports dense triangles and quads. N-gons, irregular
topologies and the original fast mathutils list path remain in the Sverchok
adapter for backwards compatibility. Tests in `tests/area_numpy_tests.py`
are integration/legacy parity checks only. Auto dispatch avoids the Numba import until 5 million dense faces have been
processed cumulatively, then permits a cached or cold specialization. Warm
parallel execution requires at least 4096 faces and 1024 faces per configured
thread. It never changes global Numba thread settings. The adapter also
allows dense face lists with NumPy vertices from 64 faces.
