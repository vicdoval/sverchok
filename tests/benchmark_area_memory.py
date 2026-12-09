# SPDX-License-Identifier: GPL-3.0-or-later
"""One backend per process; Linux peak RSS includes input/output and imports."""
import argparse
import resource
from time import perf_counter

import numpy as np
import area_kernel as ak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', choices=['numpy','numba','numba_parallel','auto'])
    parser.add_argument('--faces', type=int, default=5_000_000)
    parser.add_argument('--list-output', action='store_true')
    args = parser.parse_args()
    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    rng = np.random.default_rng(42)
    v = rng.random((500000, 3), dtype=np.float32)
    f = rng.integers(0, len(v), size=(args.faces, 4), dtype=np.intp)
    inputs_peak = rss()
    # Record cold separately, then measure warmed performance in same process.
    start = perf_counter()
    result = ak.dense_areas(v, f, args.backend, not args.list_output)
    cold = (perf_counter()-start)*1000
    cold_peak = rss()
    checksum = float(sum(result[:10]))
    del result
    start = perf_counter()
    result = ak.dense_areas(v, f, args.backend, not args.list_output)
    warm = (perf_counter()-start)*1000
    print('AREA_MEMORY', args.backend, args.faces, 'list' if args.list_output else 'array',
          'input_peak_MiB', round(inputs_peak,2), 'cold_peak_MiB', round(cold_peak,2),
          'total_peak_MiB', round(rss(),2), 'cold_ms', round(cold,3),
          'warm_ms', round(warm,3), 'checksum', checksum, flush=True)


if __name__ == '__main__':
    main()
