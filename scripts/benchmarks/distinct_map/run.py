#!/usr/bin/env python3
"""Run and validate distinct-map variants in shuffled fresh processes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
from time import perf_counter

import numpy as np

from numpy_normal import evaluate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODES = ["daphne_normal", "daphne_forced", "daphne_exact", "daphne_approx", "numpy_normal", "numpy_memoized"]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--functions", nargs="+", choices=["low", "medium", "high"], default=["low", "medium", "high"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--threshold", type=float, default=0.1, help="maximum distinct fraction for memoization")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--extension", type=Path, default=ROOT / "benchmark-results/distinct-map/extension/kernels.json")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.warmups < 0 or args.repeats < 1 or args.timeout < 1:
        parser.error("invalid threshold or repetition settings")
    input_path = args.input.resolve() / "input.csv"
    values = np.loadtxt(input_path, delimiter=",", ndmin=1)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or (values < 0).any():
        parser.error("require a nonempty finite nonnegative column")
    num_distinct = len(np.unique(values))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cpus = sorted(os.sched_getaffinity(0))
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", DAPHNE_MAP_THRESHOLD=str(args.threshold))
    metadata = dict(rows=values.size, numDistinct=num_distinct, distinct_ratio=num_distinct / values.size,
                    threshold=args.threshold, warmups=args.warmups, repeats=args.repeats,
                    functions=args.functions, modes=args.modes, cpu=cpus[0], platform=platform.platform(),
                    python=sys.version, numpy=np.__version__, input_sha256=checksum(input_path),
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    if any(mode.startswith("daphne") for mode in args.modes):
        entries = json.loads(args.extension.read_text())
        metadata["extension_sha256"] = checksum(Path(entries[0]["libPath"]))
        metadata["daphne_sha256"] = checksum(ROOT / "bin/daphne")
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "source.diff").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT))
    (output / "scripts").mkdir()
    for path in HERE.iterdir():
        if path.is_file():
            (output / "scripts" / path.name).write_bytes(path.read_bytes())
    rows = []
    rng = random.Random(42)
    for function in args.functions:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            expected = evaluate(values, function)
        if not np.isfinite(expected).all():
            raise ValueError("nonfinite reference output")
        for repeat in range(-args.warmups, args.repeats):
            modes = args.modes.copy()
            rng.shuffle(modes)
            for mode in modes:
                name = f"{function}-{mode}-{repeat}"
                result = output / f"{name}.csv"
                adaptive = mode in ["daphne_exact", "daphne_approx"]
                mode_env = dict(env, DAPHNE_MAP_MODE="adaptive" if adaptive else
                                "forced" if mode == "daphne_forced" else "normal")
                if mode.startswith("daphne"):
                    command = [str(ROOT / "bin/daphne"), "--timing", "--explain=kernels", "--kernel-ext",
                               str(args.extension.resolve()) + ":1"]
                    if adaptive:
                        command += ["--adaptiveAnalyze", "--acquisition-mode=" + mode.removeprefix("daphne_")]
                    command += [str(HERE / f"{function}.daphne"), f'input="{input_path}"', f'output="{result}"']
                else:
                    command = [sys.executable, str(HERE / f"{mode}.py"), str(input_path), str(result), "--function", function]
                command = ["taskset", "-c", str(cpus[0]), "/usr/bin/time", "-f", "%M", "-o", str(output / f"{name}.rss"), *command]
                (output / f"{name}.command.json").write_text(json.dumps(dict(command=command, env={key: mode_env[key] for key in ["DAPHNE_MAP_MODE", "DAPHNE_MAP_THRESHOLD", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]}), indent=2))
                start = perf_counter()
                process = subprocess.run(command, cwd=ROOT, env=mode_env, capture_output=True, text=True, timeout=args.timeout)
                wall = perf_counter() - start
                log = process.stdout + "\n" + process.stderr
                (output / f"{name}.log").write_text(log)
                if process.returncode:
                    raise RuntimeError(f"{name} failed, see its saved log")
                actual = np.loadtxt(result, delimiter=",", ndmin=1)
                if not np.isfinite(actual).all():
                    raise AssertionError(f"{name}: nonfinite output")
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6, err_msg=name)
                if mode.startswith("daphne"):
                    matches = re.findall(r"\[MAP\] (\{[^\n]+\})", log)
                    if len(matches) != 1:
                        raise AssertionError("Map did not reach the benchmark extension exactly once")
                    timing = json.loads(matches[0])
                    phases = re.findall(r'\{"startup_seconds"[^\n]*?\}', log)
                    if len(phases) != 1:
                        raise AssertionError("Missing compiler/runtime timing")
                    timing.update(json.loads(phases[0]))
                    for field, marker in [("read_seconds", "READ"), ("processing_seconds", "PROCESSING")]:
                        matches = re.findall(r"\[" + marker + r"\] ([0-9.eE+-]+)", log)
                        if len(matches) != 1:
                            raise AssertionError(f"Missing {marker} timer")
                        timing[field] = float(matches[0])
                    acquisitions = re.findall(r"\[ACQUISITION\] ([0-9.eE+-]+)", log)
                    if len(acquisitions) != int(adaptive):
                        raise AssertionError("Unexpected acquisition count")
                    timing["acquisition_seconds"] = sum(map(float, acquisitions))
                    if adaptive and timing["observed_distinct"] < 0:
                        raise AssertionError("Acquisition did not provide a usable observation")
                    if mode == "daphne_exact" and timing["observed_distinct"] != num_distinct:
                        raise AssertionError("Incorrect exact distinct count")
                    memoized = mode == "daphne_forced" or (adaptive and timing["observed_distinct"] <= values.size * args.threshold)
                    assert timing["path"] == ("memoized" if memoized else "normal")
                    assert timing["udf_calls"] == (num_distinct if memoized else values.size)
                else:
                    timing = json.loads(process.stdout)
                    timing.update(acquisition_seconds=0, path="unique" if mode == "numpy_memoized" else "vectorized")
                if any(not np.isfinite(v) or v < 0 for k, v in timing.items() if k.endswith("_seconds")):
                    raise AssertionError("Invalid timing")
                if repeat >= 0:
                    rows.append(dict(function=function, mode=mode, repeat=repeat, rows=values.size, numDistinct=num_distinct,
                                     status="ok", process_wall_seconds=wall,
                                     peak_rss_kib=int((output / f"{name}.rss").read_text()), **timing))
                    with (output / "timings.csv").open("w") as stream:
                        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
                        writer.writeheader()
                        writer.writerows(rows)
                print(f"{name}: validated ({timing['path']}, {timing['processing_seconds']:.6g}s)", flush=True)


if __name__ == "__main__":
    main()
