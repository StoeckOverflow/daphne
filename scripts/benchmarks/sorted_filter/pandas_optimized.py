#!/usr/bin/env python3
"""Read a sorted CSV, order, compare with 42, and filter. Usage: pandas_optimized.py INPUT OUTPUT."""
import json
import sys
from time import perf_counter

import numpy as np
import pandas as pd

start = perf_counter()
data = pd.read_csv(sys.argv[1], header=None, names=["x"], dtype="int64")
loaded = perf_counter()
ascending = data["x"].is_monotonic_increasing
analyzed = perf_counter()
ordered = data.copy() if ascending else data.sort_values("x", kind="stable")
ordered_at = perf_counter()
boundary = ordered["x"].searchsorted(42, side="left")
mask = np.zeros(len(ordered), dtype=bool)
mask[:boundary] = True
compared = perf_counter()
result = ordered.loc[mask, "x"].to_numpy()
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
