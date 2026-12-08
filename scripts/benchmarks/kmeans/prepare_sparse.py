#!/usr/bin/env python3
"""Prepare canonical Matrix Market input without densifying the dataset."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread, mmwrite

from generate_data import save_matrix
from run import checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, help="optional leading square submatrix for smoke tests")
    parser.add_argument("--centroids", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.centroids < 1 or (args.limit is not None and args.limit < 1):
        parser.error("centroids and limit must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("use an empty output directory")
    X = mmread(args.source).tocsr().astype(np.float64)
    if args.limit:
        X = X[:args.limit, :args.limit].copy()
    X.sum_duplicates()
    X.eliminate_zeros()
    X.sort_indices()
    if not np.isfinite(X.data).all() or args.centroids > X.shape[0]:
        parser.error("require finite data and centroids <= rows")
    args.output.mkdir(parents=True, exist_ok=True)
    # Expand symmetric input once so both readers see identical explicit entries.
    mmwrite(args.output / "input.mtx", X, symmetry="general", precision=17)
    (args.output / "input.mtx.meta").write_text(json.dumps(dict(
        numRows=X.shape[0], numCols=X.shape[1], valueType="f64", numNonZeros=X.nnz)) + "\n")
    selected = np.random.default_rng(args.seed).choice(X.shape[0], args.centroids, replace=False)
    save_matrix(args.output / "centroids.csv", X[selected].toarray())
    (args.output / "data.json").write_text(json.dumps(dict(
        source=str(args.source.resolve()), source_sha256=checksum(args.source),
        rows=X.shape[0], features=X.shape[1], nnz=X.nnz, limit=args.limit,
        seed=args.seed, centroid_rows=selected.tolist()), indent=2) + "\n")
    print(f"Prepared {X.shape[0]} x {X.shape[1]} CSR input with {X.nnz} nonzeros")


if __name__ == "__main__":
    main()
