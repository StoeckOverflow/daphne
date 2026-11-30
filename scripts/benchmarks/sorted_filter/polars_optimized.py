#!/usr/bin/env python3
"""Native Polars sorted-filter workload. Usage: SCRIPT INPUT OUTPUT."""
import json
import sys
from time import perf_counter

import polars as pl

start = perf_counter()
data = pl.read_csv(sys.argv[1], has_header=False, schema={"x": pl.Int64}).get_column("x")
loaded = perf_counter()

is_sorted = data.is_sorted()
analyzed = perf_counter()
data = data if is_sorted else data.sort()
ordered_at = perf_counter()
boundary = data.search_sorted(42, side="left")
compared = perf_counter()
result = data.slice(0, boundary)
filtered = perf_counter()

# Serialization is outside the measured workload.
result.to_frame().write_csv(sys.argv[2], include_header=False)
print(json.dumps(dict(
    read_seconds=loaded-start,
    acquisition_seconds=analyzed-loaded,
    order_seconds=ordered_at-analyzed,
    predicate_seconds=compared-ordered_at,
    filter_seconds=filtered-compared,
    compute_seconds=filtered-start,
    effective_threads=pl.thread_pool_size(),
    package_version=pl.__version__,
)))
