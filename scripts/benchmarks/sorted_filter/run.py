#!/usr/bin/env python3
"""Run six sorted-filter scripts, or check correctness without collecting a benchmark."""
import argparse
from decimal import Decimal
import json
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
         "daphne_normal", "daphne_adaptive"]
STAGES = {"read_seconds": "read", "acquisition_seconds": "analyzeData",
          "order_seconds": "order", "predicate_seconds": "ewLt", "filter_seconds": "filterRow"}


def daphne_times(text, adaptive):
    """Read the existing --timing JSON and --statistics table."""
    timing = json.loads(re.search(r'\{"startup_seconds".*?\}', text).group())
    timing["statistics_resolution_seconds"] = 0.0
    for field, operation in STAGES.items():
        if adaptive and operation in ("order", "ewLt"):
            operation += "WithColSortedness"
        matches = re.findall(r"_" + operation + r"__\S+\s+([0-9.eE+-]+)\s+\d+\s+", text)
        if not matches:
            if field == "acquisition_seconds" and not adaptive:
                timing[field] = 0.0
                continue
            raise RuntimeError(f"Missing {operation} in kernel statistics. Inspect the saved log.")
        timing[field] = sum(map(float, matches))
        timing["statistics_resolution_seconds"] = max(
            timing["statistics_resolution_seconds"],
            *(10.0 ** Decimal(value).as_tuple().exponent for value in matches))
    timing["compute_seconds"] = sum(timing[field] for field in STAGES)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark-results/sorted-filter")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--check-only", action="store_true", help="one correctness run per script, no timing CSV")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    input_path = args.input.resolve()
    values = np.loadtxt(input_path, dtype=np.int64, ndmin=1)
    if values.ndim != 1:
        parser.error("input must contain exactly one column")
    if not np.all(values[:-1] <= values[1:]):
        parser.error("input must already be sorted ascending")
    if args.check_only and len(values) > 1024:
        parser.error("--check-only is for tiny fixtures of at most 1024 rows")
    expected = values[values < 42]
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", DAPHNE_ADAPTIVE="0")
    rows = []
    rng = random.Random(42)
    repeats = [0] if args.check_only else range(-1, args.repeats)
    for repeat in repeats:
        modes = MODES.copy()
        if not args.check_only:
            rng.shuffle(modes)
        for mode in modes:
            output = output_dir / f"{mode}.csv"
            is_daphne = mode.startswith("daphne")
            script = HERE / (mode + (".sh" if is_daphne else ".py"))
            command = ["bash" if is_daphne else sys.executable, str(script), str(input_path), str(output)]
            if is_daphne and args.check_only:
                command.append("--explain=kernels")
            process = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=120)
            log = process.stdout + "\n" + process.stderr
            (output_dir / f"{mode}-{repeat}.log").write_text(log)
            if process.returncode:
                raise RuntimeError(f"{mode} failed:\n{log}")
            actual = np.loadtxt(output, dtype=np.int64, ndmin=1)
            np.testing.assert_array_equal(actual, expected, err_msg=mode)
            if is_daphne:
                timing = daphne_times(log, mode == "daphne_adaptive")
                if args.check_only:
                    selected = "_orderWithColSortedness__" in log and "_ewLtWithColSortedness__" in log
                    assert selected == (mode == "daphne_adaptive"), mode
                    assert ("_analyzeData__" in log) == (mode == "daphne_adaptive"), mode
            else:
                timing = json.loads(process.stdout)
            if args.check_only:
                print(f"{mode}: output and execution path passed")
            elif repeat >= 0:
                rows.append(dict(mode=mode, repeat=repeat, **timing))
    if rows:
        pd.DataFrame(rows).to_csv(output_dir / "timings.csv", index=False)
        print(f"Saved {len(rows)} measurements to {output_dir / 'timings.csv'}")
        if any(row.get("statistics_resolution_seconds", 0) >= 0.01 for row in rows):
            print("DAPHNE kernel times are rounded to 10 ms. Zero does not mean no work. "
                  "Stage sums and stacked bars cannot resolve short operations. "
                  "The separate --timing execution_seconds includes writing and runtime overhead.")


if __name__ == "__main__":
    main()
