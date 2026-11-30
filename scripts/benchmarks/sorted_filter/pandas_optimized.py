#!/usr/bin/env python3
"""Detect sorted input, sort if needed, and select values below 42 by prefix slicing. Usage: pandas_optimized.py INPUT OUTPUT."""
import json
import sys
from time import perf_counter

import pandas as pd

start = perf_counter()
data = pd.read_csv(sys.argv[1], header=None, names=["x"], dtype="int64", engine="c")["x"]
loaded = perf_counter()
is_sorted = data.is_monotonic_increasing
analyzed = perf_counter()
ordered = data if is_sorted else data.sort_values(kind="stable")
ordered_at = perf_counter()
boundary = ordered.searchsorted(42, side="left")
compared = perf_counter()
result = ordered.iloc[:boundary]
filtered = perf_counter()

# Serialization is outside the measured workload.
result.to_csv(sys.argv[2], index=False, header=False)
print(json.dumps(dict(
    read_seconds=loaded-start,
    acquisition_seconds=analyzed-loaded,
    order_seconds=ordered_at-analyzed,
    predicate_seconds=compared-ordered_at,
    filter_seconds=filtered-compared,
    compute_seconds=filtered-start,
)))
