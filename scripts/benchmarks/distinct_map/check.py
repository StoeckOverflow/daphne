#!/usr/bin/env python3
"""Check every mode against scalar formulas on all-equal, unique and repeated inputs."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from run import HERE, MODES, ROOT


def scalar(value, function):
    if function == "low":
        return math.sqrt(value)
    if function == "medium":
        term = result = 1.0
        for i in range(1, 16):
            term = term * (value / 100.0) / i
            result += term
        return result
    x1 = x2 = 0.0
    b1, b2 = math.sin(value), math.cos(value)
    for _ in range(32):
        x1 = (b1 - x2) / 4.0
        x2 = (b2 - x1) / 3.0
    return x1 + x2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    # Verify that catalog selection preserves the existing default Map implementation.
    for i in [1, 2, 3]:
        path = ROOT / f"test/api/cli/secondorder/map_{i}.daphne"
        process = subprocess.run([str(ROOT / "bin/daphne"), str(path)], cwd=ROOT,
                                 capture_output=True, text=True, check=True)
        assert process.stdout == path.with_suffix(".txt").read_text()
    fixtures = {"all_equal": np.zeros(32), "all_unique": np.arange(256, dtype=float),
                "repeated": np.array([0., 1., 4., 9.] * 64), "singleton": np.array([4.])}
    for name, values in fixtures.items():
        directory = args.output.resolve() / name
        directory.mkdir()
        np.savetxt(directory / "input.csv", values, fmt="%.17g")
        (directory / "input.csv.meta").write_text(json.dumps({"numRows": len(values), "numCols": 1, "valueType": "f64"}))
        result = directory / "run"
        subprocess.run([sys.executable, str(HERE / "run.py"), str(directory), "--output", str(result),
                        "--warmups", "0", "--repeats", "1"], check=True)
        for function in ["low", "medium", "high"]:
            expected = np.array([scalar(float(v), function) for v in values])
            for mode in MODES:
                actual = np.loadtxt(result / f"{function}-{mode}-0.csv", delimiter=",", ndmin=1)
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    print("All 72 executions passed scalar-reference and dispatch validation.")


if __name__ == "__main__":
    main()
