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
are integration/legacy parity checks only. The experimental Numba kernels
are not enabled automatically until benchmark evidence supports dispatch.
