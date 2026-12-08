"""Shared argument parsing, input loading and result reporting for Python baselines."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def load_inputs(*, sparse=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("centroids", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-dense-gib", type=float, default=1.0)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    sparse_input = args.input.suffix == ".mtx"
    if sparse_input:
        from scipy.io import mmread, mminfo
        rows, cols, *_ = mminfo(args.input)
        if not sparse and (not np.isfinite(args.max_dense_gib) or args.max_dense_gib <= 0 or
                           rows * cols * 8 > args.max_dense_gib * 1024**3):
            parser.error("dense baseline exceeds --max-dense-gib, use a smaller subset")
    start = perf_counter()
    X = mmread(args.input) if sparse_input else np.loadtxt(args.input, delimiter=",", ndmin=2)
    C = np.loadtxt(args.centroids, delimiter=",", ndmin=2)
    read_seconds = perf_counter() - start
    return args, X, C, read_seconds


def write_result(args, C, read_seconds, conversion_seconds, iteration_seconds):
    np.savetxt(args.output, C, delimiter=",", fmt="%.17g")
    print(json.dumps(dict(read_seconds=read_seconds, conversion_seconds=conversion_seconds,
                         iteration_seconds=iteration_seconds,
                         processing_seconds=conversion_seconds + iteration_seconds)))
