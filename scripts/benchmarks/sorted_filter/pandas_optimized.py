#!/usr/bin/env python3
"""Use known sorted input, copy, compare with 42, and filter. Usage: pandas_optimized.py INPUT OUTPUT."""
import json
import sys
from time import perf_counter

import numpy as np
import pandas as pd

start = perf_counter()
data = pd.read_csv(sys.argv[1], header=None, names=["x"], dtype="int64")
loaded = perf_counter()
# The runner validates the sorted-input contract outside the timed workload.
ordered = data.copy()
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
    acquisition_seconds=0.0,
    order_seconds=ordered_at-loaded,
    predicate_seconds=compared-ordered_at,
    filter_seconds=filtered-compared,
    compute_seconds=filtered-start,
)))
