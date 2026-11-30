#!/usr/bin/env python3
"""Detect sorted input, sort if needed, and select values below 42 by prefix slicing. Usage: numpy_optimized.py INPUT OUTPUT."""
import json
import sys
from time import perf_counter

import numpy as np

start = perf_counter()
data = np.loadtxt(sys.argv[1], dtype=np.int64, ndmin=1)
loaded = perf_counter()
is_sorted = bool(np.all(data[:-1] <= data[1:]))
analyzed = perf_counter()
ordered = data if is_sorted else np.sort(data, kind="stable")
ordered_at = perf_counter()
boundary = np.searchsorted(ordered, 42, side="left")
compared = perf_counter()
result = ordered[:boundary]
filtered = perf_counter()

# Serialization is outside the measured workload.
np.savetxt(sys.argv[2], result, fmt="%d")
print(json.dumps(dict(
    read_seconds=loaded-start,
    acquisition_seconds=analyzed-loaded,
    order_seconds=ordered_at-analyzed,
    predicate_seconds=compared-ordered_at,
    filter_seconds=filtered-compared,
    compute_seconds=filtered-start,
)))
