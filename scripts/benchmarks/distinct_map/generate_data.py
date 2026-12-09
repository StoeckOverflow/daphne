#!/usr/bin/env python3
"""Generate shared inputs with an exact number of distinct nonnegative f64 values."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--distinct", type=int, default=1000)
    parser.add_argument("--distribution", choices=["uniform", "skewed"], default="uniform")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.distinct <= args.rows or args.distinct > 2**53:
        parser.error("require 1 <= distinct <= rows and exactly representable f64 integer keys")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    if args.distribution == "uniform":
        repeated = rng.integers(args.distinct, size=args.rows - args.distinct)
    else:
        repeated = np.minimum(rng.zipf(2, args.rows - args.distinct) - 1, args.distinct - 1)
    values = np.concatenate((np.arange(args.distinct), repeated)).astype(np.float64)
    rng.shuffle(values)
    np.savetxt(args.output / "input.csv", values, fmt="%.17g")
    # Deliberately omit numDistinct so acquisition cannot obtain the answer from metadata.
    (args.output / "input.csv.meta").write_text(json.dumps({
        "numRows": args.rows, "numCols": 1, "valueType": "f64"}) + "\n")
    (args.output / "data.json").write_text(json.dumps({
        "rows": args.rows, "numDistinct": args.distinct, "distribution": args.distribution,
        "seed": args.seed, "shuffled": True}, indent=2) + "\n")


if __name__ == "__main__":
    main()
