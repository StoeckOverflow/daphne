#!/usr/bin/env python3
"""Compare thesis-style dense K-means variants and existing sparse baselines."""
import argparse
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODES = ["daphne_normal", "daphne_analysis", "numpy_normal", "scipy_sparse", "tensorflow_normal", "scipy_dense", "daphne_blas", "daphne_static", "daphne_adaptive", "daphne_force_zero"]


def reference(X, C, iterations):
    C = C.copy()
    for _ in range(iterations):
        distances = -2.0 * (X @ C.T) + np.sum(C * C, axis=1)
        if not np.isfinite(distances).all():
            raise ValueError("reference distances violate the finite-intermediate benchmark contract")
        weights = (distances == distances.min(axis=1, keepdims=True)).astype(float)
        weights /= weights.sum(axis=1, keepdims=True)
        counts = weights.sum(axis=0)
        nonempty = counts > 0
        sums = (X.T @ weights).T
        if not np.isfinite(sums).all():
            raise ValueError("reference centroid sums violate the finite-intermediate benchmark contract")
        C[nonempty] = sums[nonempty] / counts[nonempty, None]
        if not np.isfinite(C).all():
            raise ValueError("reference centroids violate the finite-intermediate benchmark contract")
    return C


def objective(X, C):
    # Bound validation memory independently of the size of the dataset.
    total = 0.0
    for start in range(0, X.shape[0], 4096):
        block = X[start:start + 4096]
        norms = np.asarray(block.multiply(block).sum(axis=1)) if hasattr(block, "multiply") else np.sum(block * block, axis=1)[:, None]
        distances = norms - 2 * block @ C.T + np.sum(C * C, axis=1)
        total += np.maximum(distances.min(axis=1), 0).sum()
    return float(total)


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def daphne_times(log, analysis):
    def marker(name):
        matches = re.findall(r"\[KMEANS_" + name + r"\]\s+([0-9.eE+-]+)", log)
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {name} timer")
        return float(matches[0])

    timing = json.loads(re.search(r'\{"startup_seconds".*?\}', log).group())
    kernels = re.findall(r"((?:_(?:matMul|analyzeData|transferProperties)__\S+|kmeansMatMul))\s+([0-9.eE+-]+)\s+(\d+)\s+", log)
    matmul = [row for row in kernels if row[0].startswith("_matMul__") or row[0] == "kmeansMatMul"]
    acquisitions = [row for row in kernels if row[0].startswith("_analyzeData__")]
    if not matmul or (analysis and not acquisitions):
        raise RuntimeError("Required MatMul/acquisition statistics missing. Inspect the saved log.")
    timing.update(read_seconds=marker("READ"), processing_seconds=marker("PROCESSING"),
                  conversion_seconds=0.0, iteration_seconds=marker("PROCESSING"),
                  matmul_seconds=sum(float(row[1]) for row in matmul),
                  acquisition_seconds=sum(float(row[1]) for row in acquisitions),
                  acquisition_calls=sum(int(row[2]) for row in acquisitions),
                  matmul_calls=sum(int(row[2]) for row in matmul),
                  selected_kernels=" | ".join(sorted({row[0] for row in matmul})))
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="directory containing input.csv or input.mtx and centroids.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--suite", choices=["sparse", "thesis"], default="sparse")
    parser.add_argument("--extension", type=Path, default=ROOT / "benchmark-results/kmeans/extension/kernels.json")
    parser.add_argument("--max-dense-gib", type=float, default=1.0, help="reject dense input allocation above this limit")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if min(args.iterations, args.repeats, args.timeout) < 1 or args.warmups < 0 or not 1 <= args.threads <= len(cpus):
        parser.error("invalid iteration, repetition, timeout, warmup or thread count")
    input_path = args.input.resolve() / "input.csv"
    sparse_input = (args.input.resolve() / "input.mtx").exists()
    if sparse_input:
        input_path = args.input.resolve() / "input.mtx"
        from scipy.io import mmread
    if args.modes is None and args.suite == "thesis":
        args.modes = ["daphne_blas", "daphne_static", "daphne_adaptive", "tensorflow_normal"]
    if args.modes is None:
        args.modes = ["daphne_normal", "daphne_analysis", "scipy_sparse"] if sparse_input else [
            "daphne_normal", "daphne_analysis", "numpy_normal", "scipy_sparse"]
    centroid_path = args.input.resolve() / "centroids.csv"
    X = mmread(input_path).tocsr() if sparse_input else np.loadtxt(input_path, delimiter=",", ndmin=2)
    C = np.loadtxt(centroid_path, delimiter=",", ndmin=2)
    if min(X.shape) < 1 or not C.size or X.shape[1] != C.shape[1] or not np.isfinite(X.data if sparse_input else X).all() or not np.isfinite(C).all():
        parser.error("inputs must have matching feature counts and finite values")
    thesis_modes = {"daphne_blas", "daphne_static", "daphne_adaptive", "daphne_force_zero"}
    dense_modes = thesis_modes | {"numpy_normal", "scipy_dense", "tensorflow_normal"}
    if dense_modes.intersection(args.modes) and (not np.isfinite(args.max_dense_gib) or args.max_dense_gib <= 0 or X.shape[0] * X.shape[1] * 8 > args.max_dense_gib * 1024**3):
        parser.error("dense input exceeds --max-dense-gib, use a smaller subset or only CSR modes")
    if thesis_modes.intersection(args.modes) and not args.extension.is_file():
        parser.error("build the benchmark extension first with build_extension.py")
    expected = reference(X, C, args.iterations)
    if not np.isfinite(expected).all():
        parser.error("reference produced nonfinite values, reduce the input magnitude")
    expected_objective = objective(X, expected)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("output must be an empty directory")
    packages = ["numpy"]
    if "scipy_sparse" in args.modes or "scipy_dense" in args.modes or sparse_input:
        packages.append("scipy")
    if "tensorflow_normal" in args.modes:
        try:
            version("tensorflow")
            packages.append("tensorflow")
        except PackageNotFoundError:
            packages.append("tensorflow-cpu")
    metadata = dict(python=sys.version, platform=platform.platform(),
                    versions={name: version(name) for name in packages},
                    input_sha256=checksum(input_path), centroids_sha256=checksum(centroid_path),
                    rows=X.shape[0], features=X.shape[1], centroids=len(C),
                    input_format="MatrixMarket" if sparse_input else "CSV",
                    density=(X.nnz if sparse_input else np.count_nonzero(X)) / (X.shape[0] * X.shape[1]), iterations=args.iterations,
                    threads=args.threads, cpus=cpus[:args.threads],
                    repeats=args.repeats, warmups=args.warmups, modes=args.modes,
                    daphne_analysis="acquisition-only diagnostic",
                    thesis_modes="dense BLAS / static sparsity / runtime-acquired sparsity",
                    extension=str(args.extension.resolve()))
    metadata["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (output / "source.diff").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT))
    # Include new, untracked benchmark scripts in the provenance snapshot.
    snapshot = output / "scripts"
    snapshot.mkdir()
    for path in HERE.iterdir():
        if path.is_file():
            (snapshot / path.name).write_bytes(path.read_bytes())
    if thesis_modes.intersection(args.modes):
        metadata["extension_catalog_sha256"] = checksum(args.extension)
        library = Path(json.loads(args.extension.read_text())[0]["libPath"])
        metadata["extension_library_sha256"] = checksum(library)
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "unavailable.json").write_text(json.dumps({
        "daphne_vectorized_analysis": "Planner admits only the sorted-filter vectorized workload"
    }, indent=2) + "\n")
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads),
               MKL_NUM_THREADS=str(args.threads), BENCHMARK_THREADS=str(args.threads),
               CUDA_VISIBLE_DEVICES="", DAPHNE_ADAPTIVE="0")
    rng = random.Random(42)
    rows = []
    for repeat in range(-args.warmups, args.repeats):
        modes = list(args.modes)
        rng.shuffle(modes)
        for mode in modes:
            name = f"{mode}-{repeat}"
            result = output / f"{name}.csv"
            if mode.startswith("daphne"):
                command = [str(ROOT / "bin/daphne"), "--timing", "--statistics", "--statistics-limit=0", "--explain=kernels"]
                if sparse_input and mode not in thesis_modes:
                    command.append("--select-matrix-repr")
                if mode in thesis_modes:
                    command += ["--kernel-ext", str(args.extension.resolve()) + ":1"]
                if mode == "daphne_static":
                    command.append("--transfer-data-properties")
                if mode in ["daphne_analysis", "daphne_adaptive"]:
                    command += ["--adaptiveAnalyze", "--acquisition-mode=exact"]
                command += [str(HERE / "workload.daphne"), f'input="{input_path}"',
                            f'centroids="{centroid_path}"', f'output="{result}"', f"iterations={args.iterations}"]
            else:
                command = [sys.executable, str(HERE / f"{mode}.py"), str(input_path), str(centroid_path),
                           str(result), "--iterations", str(args.iterations), "--max-dense-gib", str(args.max_dense_gib)]
            (output / f"{name}.command.json").write_text(json.dumps(command) + "\n")
            command = ["taskset", "-c", ",".join(map(str, cpus[:args.threads])),
                       "/usr/bin/time", "-f", "%M", "-o", str(output / f"{name}.rss"), *command]
            mode_env = dict(env, DAPHNE_KMEANS_MATMUL=("blas" if mode == "daphne_blas" else
                            "force" if mode == "daphne_force_zero" else "properties"))
            start = perf_counter()
            process = subprocess.run(command, cwd=ROOT, env=mode_env, text=True, capture_output=True, timeout=args.timeout)
            wall_seconds = perf_counter() - start
            log = process.stdout + "\n" + process.stderr
            (output / f"{name}.log").write_text(log)
            if process.returncode:
                raise RuntimeError(f"{name} failed. See {output / (name + '.log')}")
            actual = np.loadtxt(result, delimiter=",", ndmin=2)
            if not np.isfinite(actual).all():
                raise AssertionError(f"{name}: nonfinite centroids")
            # DAPHNE CSV output uses limited decimal precision.
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6, err_msg=name)
            actual_objective = objective(X, actual)
            np.testing.assert_allclose(actual_objective, expected_objective, rtol=2e-5, atol=2e-6)
            timing = daphne_times(log, mode in ["daphne_analysis", "daphne_adaptive"]) if mode.startswith("daphne") else json.loads(process.stdout)
            if mode in thesis_modes:
                dispatch = re.findall(r"\[KMEANS_DISPATCH\] blas=(\d+) zero_skip=(\d+)", log)
                if len(dispatch) != 1:
                    raise RuntimeError("Missing benchmark kernel dispatch counts")
                blas_calls, zero_calls = map(int, dispatch[0])
                expected_calls = 2 * args.iterations if min(X.shape[0], X.shape[1], len(C)) > 1 else timing["matmul_calls"]
                if blas_calls + zero_calls != expected_calls or blas_calls + zero_calls != timing["matmul_calls"]:
                    raise RuntimeError("Not every K-means MatMul reached the benchmark kernel")
                if mode == "daphne_blas" and zero_calls:
                    raise RuntimeError("BLAS-only baseline used zero skipping")
                if mode in ["daphne_blas", "daphne_static"] and timing["acquisition_calls"]:
                    raise RuntimeError("Baseline unexpectedly performed runtime acquisition")
                timing.update(blas_calls=blas_calls, zero_skip_calls=zero_calls)
            if sparse_input and mode.startswith("daphne") and mode not in thesis_modes:
                required = ["_matMul__DenseMatrix_double__CSRMatrix_double__DenseMatrix_double",
                            "_matMul__DenseMatrix_double__DenseMatrix_double__CSRMatrix_double"]
                if not all(kernel in timing["selected_kernels"] for kernel in required):
                    raise RuntimeError("Expected CSR-dense and dense-CSR MatMul kernels, inspect the saved IR")
            if any(not np.isfinite(value) or value < 0 for key, value in timing.items() if key.endswith("_seconds")):
                raise AssertionError(f"{name}: invalid timing")
            if repeat >= 0:
                rows.append(dict(mode=mode, repeat=repeat, status="ok", **timing,
                                 process_wall_seconds=wall_seconds,
                                 peak_rss_kib=int((output / f"{name}.rss").read_text()),
                                 objective=actual_objective))
                fields = sorted(set().union(*(row.keys() for row in rows)))
                with (output / "timings.csv").open("w") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
            print(f"{name}: correctness passed", flush=True)


if __name__ == "__main__":
    main()
