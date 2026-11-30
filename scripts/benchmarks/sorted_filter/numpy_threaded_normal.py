#!/usr/bin/env python3
"""Read a sorted CSV, order, compare with 42, and filter. Usage: numpy_threaded_normal.py INPUT OUTPUT."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import json
import os
import sys
from time import perf_counter

import numpy as np

from numpy_threaded_utils import less_than

threads = int(os.environ.get("BENCHMARK_THREADS", "1"))
if threads < 1:
    raise ValueError("BENCHMARK_THREADS must be positive")

start = perf_counter()
data = np.loadtxt(sys.argv[1], dtype=np.int64, ndmin=1)
loaded = perf_counter()

data.sort(kind="stable")
ordered_at = perf_counter()
workers = min(threads, data.size) if threads > 1 and data.size > 1 else 0
with ThreadPoolExecutor(max_workers=workers) if workers else nullcontext() as pool:
    mask = less_than(data, 42, pool, threads)
compared = perf_counter()
result = data[mask]
filtered = perf_counter()

# Serialization is outside the measured workload.
np.savetxt(sys.argv[2], result, fmt="%d")
print(json.dumps(dict(
    read_seconds=loaded-start,
    acquisition_seconds=0.0,
    order_seconds=ordered_at-loaded,
    predicate_seconds=compared-ordered_at,
    filter_seconds=filtered-compared,
    compute_seconds=filtered-start,
    configured_workers=workers,
)))
