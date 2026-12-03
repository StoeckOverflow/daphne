#!/usr/bin/env python3
"""Sort input and select values below 42 by prefix slicing. Usage: pandas_optimized.py INPUT OUTPUT."""
import json
import sys
from time import perf_counter

import pandas as pd

start = perf_counter()
# An independent Series wrapper permits in-place sorting without copying the values.
data = pd.read_csv(sys.argv[1], header=None, names=["x"], dtype="int64", engine="c")["x"].copy(deep=False)
loaded = perf_counter()
data = data.sort_values()
ordered_at = perf_counter()
boundary = data.searchsorted(42, side="left")
compared = perf_counter()
result = data.iloc[:boundary]
filtered = perf_counter()

# Serialization is outside the measured workload.
result.to_csv(sys.argv[2], index=False, header=False)
print(json.dumps(dict(
    read_seconds=loaded-start,
    acquisition_seconds=0.0,
    order_seconds=ordered_at-loaded,
    predicate_seconds=compared-ordered_at,
    filter_seconds=filtered-compared,
    compute_seconds=filtered-start,
)))
