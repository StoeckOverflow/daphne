"""Shared Python benchmark I/O, outside the computation timer."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def load_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--function", choices=["low", "medium", "high"], required=True)
    args = parser.parse_args()
    start = perf_counter()
    values = np.loadtxt(args.input, ndmin=1)
    read_seconds = perf_counter() - start
    return args, values, read_seconds


def write_result(path, values, read_seconds, processing_seconds):
    np.savetxt(path, values, fmt="%.17g")
    print(json.dumps(dict(read_seconds=read_seconds, processing_seconds=processing_seconds)))
