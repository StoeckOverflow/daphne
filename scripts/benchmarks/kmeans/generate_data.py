#!/usr/bin/env python3
"""Generate shared finite f64 inputs and initial centroids for K-means."""
import argparse
import json
from pathlib import Path

import numpy as np


def save_matrix(path, values):
    np.savetxt(path, values, delimiter=",", fmt="%.17g")
    Path(str(path) + ".meta").write_text(json.dumps({
        "numRows": values.shape[0], "numCols": values.shape[1], "valueType": "f64"
    }) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--centroids", type=int, default=8)
    parser.add_argument("--density", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thesis-dense", action="store_true",
                        help="generate 100,000 x 1,000 uniform [0, 1) values and independent random centroids")
    args = parser.parse_args()
    if args.thesis_dense:
        args.rows, args.features, args.density = 100000, 1000, 1.0
    if min(args.rows, args.features, args.centroids) < 1 or args.centroids > args.rows:
        parser.error("require positive dimensions and centroids <= rows")
    if not 0 <= args.density <= 1:
        parser.error("density must be in [0, 1]")
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ["input.csv", "centroids.csv"]):
        parser.error("use a new directory to preserve existing inputs")
    rng = np.random.default_rng(args.seed)
    if args.thesis_dense:
        values = rng.uniform(0, 1, (args.rows, args.features))
        centroids = rng.uniform(0, 1, (args.centroids, args.features))
    else:
        values = rng.uniform(-1, 1, (args.rows, args.features))
        values[rng.random(values.shape) >= args.density] = 0
        centroids = values[rng.choice(args.rows, args.centroids, replace=False)].copy()
    save_matrix(args.output / "input.csv", values)
    save_matrix(args.output / "centroids.csv", centroids)
    (args.output / "data.json").write_text(json.dumps({
        "rows": args.rows, "features": args.features, "centroids": args.centroids,
        "density_requested": args.density,
        "distribution": "uniform [0, 1)" if args.thesis_dense else "masked uniform [-1, 1)",
        "initialization": "independent uniform [0, 1)" if args.thesis_dense else "sampled input rows",
        "density_actual": np.count_nonzero(values) / values.size, "seed": args.seed
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
