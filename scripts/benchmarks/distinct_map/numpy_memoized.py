#!/usr/bin/env python3
from time import perf_counter

import numpy as np

from common import load_input, write_result


def evaluate(values, function):
    if function == "low":
        return np.sqrt(values)
    if function == "medium":
        x = values / 100.0
        result = np.ones_like(values)
        term = np.ones_like(values)
        for i in range(1, 16):
            term = term * x / i
            result = result + term
        return result
    x1 = np.zeros_like(values)
    x2 = np.zeros_like(values)
    b1 = np.sin(values)
    b2 = np.cos(values)
    for _ in range(32):
        x1 = (b1 - x2) / 4.0
        x2 = (b2 - x1) / 3.0
    return x1 + x2


def main():
    args, values, read_seconds = load_input()
    start = perf_counter()
    unique, inverse = np.unique(values, return_inverse=True)
    result = evaluate(unique, args.function)[inverse]
    processing_seconds = perf_counter() - start
    write_result(args.output, result, read_seconds, processing_seconds)


if __name__ == "__main__":
    main()
