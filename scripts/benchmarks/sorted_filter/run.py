#!/usr/bin/env python3
"""Compare normal and adaptive sorted-filter workloads with one or multiple CPUs."""
import argparse
from decimal import Decimal
import json
from importlib.metadata import version
import platform
import os
from pathlib import Path
import random
import re
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODES = ["numpy_normal", "numpy_optimized", "pandas_normal", "pandas_optimized",
         "daphne_normal", "daphne_adaptive",
         "numpy_no_sort", "pandas_no_sort", "daphne_no_sort",
         "polars_no_sort", "polars_normal", "polars_optimized",
         "duckdb_no_sort", "duckdb_normal"]
STAGES = {"read_seconds": "read", "acquisition_seconds": "analyzeData",
          "transfer_seconds": "transferProperties", "order_seconds": "order", "predicate_seconds": "ewLt", "filter_seconds": "filterRow"}


def daphne_times(text, adaptive, vectorized=False, no_sort=False):
    """Read the existing --timing JSON and --statistics table."""
    timing = json.loads(re.search(r'\{"startup_seconds".*?\}', text).group())
    timing["statistics_resolution_seconds"] = 0.0
    for field, operation in STAGES.items():
        if no_sort and field == "order_seconds":
            timing[field] = 0.0
            continue
        if vectorized and field == "predicate_seconds":
            continue
        matches = re.findall(r"_" + operation + r"__\S+\s+([0-9.eE+-]+)\s+\d+\s+", text)
        if not matches:
            if field == "acquisition_seconds" or (field == "transfer_seconds" and not adaptive):
                timing[field] = 0.0
                continue
            raise RuntimeError(f"Missing {operation} in kernel statistics. Inspect the saved log.")
        timing[field] = sum(map(float, matches))
        timing["statistics_resolution_seconds"] = max(
            timing["statistics_resolution_seconds"],
            *(10.0 ** Decimal(value).as_tuple().exponent for value in matches))
    if vectorized:
        # Only the predicate is vectorized in this workload. Worker timers overlap.
        pipelines = re.findall(r'"daphne.vectorizedPipeline".*?\}\)', text, re.S)
        if len(pipelines) != 1:
            raise RuntimeError("Expected one vectorized predicate pipeline. Inspect the kernel IR.")
        calls = re.findall(r'callee = "([^"]+)"', pipelines[0])
        if not any(call.startswith("_ewLt__") for call in calls) or any(
                not call.startswith(("_ewLt__", "_incRef__", "_decRef__")) for call in calls):
            raise RuntimeError("Vectorized pipeline changed. Revisit the timing boundaries.")
        matches = re.findall(r"_vect\d+\s+([0-9.eE+-]+)\s+\d+\s+", text)
        if len(matches) != 1:
            raise RuntimeError("Expected one elapsed vectorized-pipeline timer")
        timing["predicate_seconds"] = float(matches[0])
        timing["statistics_resolution_seconds"] = max(
            timing["statistics_resolution_seconds"], 10.0 ** Decimal(matches[0]).as_tuple().exponent)
    timing["compute_seconds"] = sum(timing[field] for field in STAGES)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark-results/sorted-filter/st-mt")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=5, help="Unmeasured rounds before recording results")
    parser.add_argument("--threads", type=int, default=4, help="CPUs/workers allowed in MT mode")
    parser.add_argument("--check-only", action="store_true", help="one correctness run per script, no timing CSV")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.warmups < 0:
        parser.error("--warmups must be nonnegative")
    cpus = sorted(os.sched_getaffinity(0))
    if not 2 <= args.threads <= len(cpus):
        parser.error(f"--threads must be between 2 and {len(cpus)} available CPUs")
    input_path = args.input.resolve()
    values = np.loadtxt(input_path, dtype=np.int64, ndmin=1)
    if values.ndim != 1:
        parser.error("input must contain exactly one column")
    if args.check_only and len(values) > 1024:
        parser.error("--check-only is for tiny fixtures of at most 1024 rows")
    expected = np.sort(values[values < 42], kind="stable")
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    versions = {name: version(name) for name in ["numpy", "pandas", "polars", "duckdb"]}
    (output_dir / "environment.json").write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(), versions=versions,
        input=str(input_path), num_rows=len(values), threads=args.threads,
        adaptive_strategy="sort_then_search", input_sorted=bool(np.all(values[:-1] <= values[1:])),
        cpus=cpus[:args.threads], repeats=args.repeats, warmups=args.warmups), indent=2) + "\n")
    rows = []
    rng = random.Random(42)
    configurations = [(thread_mode, mode) for thread_mode in ["ST", "MT"] for mode in MODES]
    repeats = [0] if args.check_only else range(-args.warmups, args.repeats)
    for repeat in repeats:
        if not args.check_only:
            rng.shuffle(configurations)
        for thread_mode, mode in configurations:
            threads = 1 if thread_mode == "ST" else args.threads
            selected_cpus = cpus[:threads]
            is_daphne = mode.startswith("daphne")
            no_sort = mode.endswith("no_sort")
            # DAPHNE parallelism comes from --vec, without nested BLAS/OpenMP pools.
            library_threads = "1" if is_daphne else str(threads)
            env = dict(os.environ, OMP_NUM_THREADS=library_threads,
                       OPENBLAS_NUM_THREADS=library_threads, MKL_NUM_THREADS=library_threads,
                       NUMEXPR_NUM_THREADS=library_threads, NUMEXPR_MAX_THREADS=library_threads,
                       DAPHNE_ADAPTIVE="0", POLARS_MAX_THREADS=str(threads), BENCHMARK_THREADS=str(threads))
            output = output_dir / f"{thread_mode}-{mode}.csv"
            script = HERE / (mode + (".sh" if is_daphne else ".py"))
            command = ["taskset", "-c", ",".join(map(str, selected_cpus)),
                       "bash" if is_daphne else sys.executable, str(script), str(input_path), str(output)]
            if is_daphne:
                command.extend(["--explain=kernels", "--statistics-limit=0"])
                if thread_mode == "MT":
                    command.extend(["--vec", f"--num-threads={threads}"])
            if mode.startswith("duckdb") and args.check_only:
                command.append("--explain")
            process = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=120)
            log = process.stdout + "\n" + process.stderr
            (output_dir / f"{thread_mode}-{mode}-{repeat}.log").write_text(log)
            metadata = dict(system=mode.split("_")[0],
                            approach="no_sort" if no_sort else "normal" if mode.endswith("normal") else "fast",
                            mode=mode, thread_configuration=thread_mode, threads=threads,
                            cpus=",".join(map(str, selected_cpus)))
            if process.returncode:
                raise RuntimeError(f"{thread_mode} {mode} failed:\n{log}")
            actual = np.loadtxt(output, dtype=np.int64, ndmin=1) if output.stat().st_size else np.array([], dtype=np.int64)
            np.testing.assert_array_equal(actual, values[values < 42] if no_sort else expected, err_msg=f"{thread_mode} {mode}")
            if is_daphne:
                acquisitions = log.count('callee = "_analyzeData__')
                assert acquisitions == 0, mode
                assert ('callee = "_transferProperties__' in log) == (mode == "daphne_adaptive"), mode
                assert ('callee = "_order__' in log) == (not no_sort), mode
                if args.check_only:
                    assert 'callee = "_filterRow__' in log, mode
                    assert ('"daphne.vectorizedPipeline"' in log) == (thread_mode == "MT"), mode
                else:
                    timing = daphne_times(log, mode == "daphne_adaptive", thread_mode == "MT", no_sort)
            else:
                timing = json.loads(process.stdout)
                if mode.startswith(("polars", "duckdb")):
                    assert timing["effective_threads"] == threads, mode
            if args.check_only:
                print(f"{thread_mode} {mode}: output and execution checks passed")
            elif repeat >= 0:
                timing["processing_seconds"] = sum(timing.get(field) or 0.0 for field in [*STAGES, "predicate_filter_seconds"] if field != "read_seconds")
                rows.append(dict(**metadata, status="ok", repeat=repeat, **timing))
        if not args.check_only:
            if repeat < 0:
                print(f"Warm-up round {repeat + args.warmups + 1}/{args.warmups} completed", flush=True)
            else:
                pd.DataFrame(rows).to_csv(output_dir / "timings.csv", index=False)
                print(f"Measured round {repeat + 1}/{args.repeats} completed", flush=True)
    if not args.check_only:
        for thread_mode in ["ST", "MT"]:
            rows.append(dict(system="duckdb", approach="fast", mode="duckdb_adaptive",
                             thread_configuration=thread_mode, threads=1 if thread_mode == "ST" else args.threads,
                             status="unsupported", reason="No explicit sortedness-adaptive SQL implementation"))
        pd.DataFrame(rows).to_csv(output_dir / "timings.csv", index=False)
        print(f"Saved measurements to {output_dir / 'timings.csv'}")


if __name__ == "__main__":
    main()
