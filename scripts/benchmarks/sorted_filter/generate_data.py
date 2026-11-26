#!/usr/bin/env python3
"""Generate one reproducible sorted si64 CSV and DAPHNE metadata."""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--rows", type=int, default=1_000_000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

if args.rows < 4:
    parser.error("--rows must be at least 4")

rng = np.random.default_rng(args.seed)
values = rng.integers(-100, 200, args.rows, dtype=np.int64)
# Include values below, equal to, and above the filter threshold.
values[:4] = [41, 42, 42, 43]
values.sort()

args.output.parent.mkdir(parents=True, exist_ok=True)
np.savetxt(args.output, values, fmt="%d")

metadata = {
    "numRows": args.rows,
    "numCols": 1,
    "valueType": "si64",
    "numNonZeros": int(np.count_nonzero(values)),
}
metadata_path = Path(f"{args.output}.meta")
metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
print(f"Wrote {args.rows} sorted values to {args.output}")
