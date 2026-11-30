#!/usr/bin/env python3
"""Detect sorted input, sort if needed, and select values below 42 by prefix slicing. Usage: numpy_threaded_optimized.py INPUT OUTPUT."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import json
import os
import sys
from time import perf_counter

import numpy as np

from numpy_threaded_utils import is_sorted

threads = int(os.environ.get("BENCHMARK_THREADS", "1"))
if threads < 1:
    raise ValueError("BENCHMARK_THREADS must be positive")

start = perf_counter()
data = np.loadtxt(sys.argv[1], dtype=np.int64, ndmin=1)
loaded = perf_counter()
workers = min(threads, data.size) if threads > 1 and data.size > 1 else 0
with ThreadPoolExecutor(max_workers=workers) if workers else nullcontext() as pool:
    sorted_input = is_sorted(data, pool, threads)
analyzed = perf_counter()
ordered = data if sorted_input else np.sort(data, kind="stable")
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
    configured_workers=workers,
)))
