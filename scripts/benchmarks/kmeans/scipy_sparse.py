#!/usr/bin/env python3
"""K-means using scipy sparse operations."""
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from workload import load_inputs, write_result


def main():
    args, X, C, read_seconds = load_inputs(sparse=True)
    start = perf_counter()
    X = csr_matrix(X)
    XT = X.T.tocsr()
    conversion_seconds = perf_counter() - start
    start = perf_counter()
    for _ in range(args.iterations):
        D = -2.0 * (X @ C.T)
        D += np.sum(C * C, axis=1)
        P = (D <= D.min(axis=1, keepdims=True)).astype(np.float64)
        P /= P.sum(axis=1, keepdims=True)
        counts = P.sum(axis=0)[:, None]
        empty = counts == 0.0
        sums = (XT @ P).T
        C = sums / (counts + empty) + C * empty
    iteration_seconds = perf_counter() - start
    write_result(args, C, read_seconds, conversion_seconds, iteration_seconds)


if __name__ == "__main__":
    main()
