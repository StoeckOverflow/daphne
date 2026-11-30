#!/usr/bin/env python3
"""Read a CSV, compare with 42, and filter. Usage: numpy_no_sort.py INPUT OUTPUT."""
import json
import sys
from time import perf_counter

import numpy as np

start = perf_counter()
data = np.loadtxt(sys.argv[1], dtype=np.int64, ndmin=1)
loaded = perf_counter()

mask = data < 42
compared = perf_counter()
result = data[mask]
filtered = perf_counter()

# Serialization is outside the measured workload.
np.savetxt(sys.argv[2], result, fmt="%d")
print(json.dumps(dict(
    read_seconds=loaded-start,
    acquisition_seconds=0.0,
    order_seconds=0.0,
    predicate_seconds=compared-loaded,
    filter_seconds=filtered-compared,
    compute_seconds=filtered-start,
)))
