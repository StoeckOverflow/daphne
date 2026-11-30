#!/usr/bin/env python3
"""Native DuckDB sorted-filter workload. Usage: SCRIPT INPUT OUTPUT [--explain]."""
import json
import os
import sys
from time import perf_counter

import duckdb

con = duckdb.connect(config={"threads": int(os.environ.get("BENCHMARK_THREADS", "1")),
                             "preserve_insertion_order": True})
start = perf_counter()
con.execute("CREATE TEMP TABLE data AS SELECT x FROM read_csv(?, header=false, columns={'x': 'BIGINT'}, auto_detect=false)",
            [sys.argv[1]])
loaded = perf_counter()

con.execute("CREATE TEMP TABLE ordered AS SELECT x FROM data ORDER BY x")
ordered_at = perf_counter()
source = "ordered"
con.execute(f"CREATE TEMP TABLE result AS SELECT x FROM {source} WHERE x < 42")
filtered = perf_counter()

# Export an already materialized result outside the measured workload.
con.table("result").write_csv(sys.argv[2], header=False)
if "--explain" in sys.argv[3:]:
    for query in ["SELECT x FROM data ORDER BY x", f"SELECT x FROM {source} WHERE x < 42"]:
        print(query, con.execute("EXPLAIN " + query).fetchall(), file=sys.stderr)
print(json.dumps(dict(
    read_seconds=loaded-start,
    acquisition_seconds=0.0,
    order_seconds=ordered_at-loaded,
    predicate_seconds=None,
    filter_seconds=None,
    predicate_filter_seconds=filtered-ordered_at,
    compute_seconds=filtered-start,
    effective_threads=con.execute("SELECT current_setting('threads')").fetchone()[0],
    package_version=duckdb.__version__,
)))
