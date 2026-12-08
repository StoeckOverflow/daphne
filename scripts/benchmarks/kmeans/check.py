#!/usr/bin/env python3
"""Check ties, empty clusters, duplicate points and zero data against scalar Lloyd steps."""
import argparse
import json
import re
from pathlib import Path
import subprocess
import sys

import numpy as np

from generate_data import save_matrix
from run import HERE, MODES


def scalar_reference(X, C, iterations):
    C = C.copy()
    for _ in range(iterations):
        sums = np.zeros_like(C)
        counts = np.zeros(len(C))
        for point in X:
            distances = [sum((float(x) - float(c)) ** 2 for x, c in zip(point, centroid)) for centroid in C]
            winners = [i for i, distance in enumerate(distances) if distance == min(distances)]
            for i in winners:
                sums[i] += point / len(winners)
                counts[i] += 1 / len(winners)
        for i in range(len(C)):
            if counts[i]:
                C[i] = sums[i] / counts[i]
    return C


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES,
                        default=["daphne_normal", "daphne_analysis", "numpy_normal", "scipy_sparse"])
    args = parser.parse_args()
    fixtures = {
        "ties_empty": (np.array([[-2., 0.], [0., 0.], [2., 0.], [2., 0.]]),
                       np.array([[-2., 0.], [2., 0.], [100., 100.]])),
        "zero_duplicate": (np.zeros((4, 2)), np.array([[0., 0.], [0., 0.], [8., 8.]])),
        "one_column": (np.array([[-3.], [1.], [2.]]), np.array([[0.]])),
    }
    thesis_modes = {"daphne_blas", "daphne_static", "daphne_adaptive", "daphne_force_zero"}
    if thesis_modes.intersection(args.modes):
        rng = np.random.default_rng(42)
        values = rng.uniform(-1, 1, (256, 8))
        fixtures["acquired_assignment"] = (values, values[:128].copy())
        fixtures["static_sparse"] = (np.eye(200), np.eye(200)[:4].copy())
    for name, (X, C) in fixtures.items():
        directory = args.output.resolve() / name
        directory.mkdir(parents=True, exist_ok=False)
        save_matrix(directory / "input.csv", X)
        save_matrix(directory / "centroids.csv", C)
        if name == "static_sparse":
            path = directory / "input.csv.meta"
            metadata = json.loads(path.read_text())
            metadata["numNonZeros"] = int(np.count_nonzero(X))
            path.write_text(json.dumps(metadata) + "\n")
        for iterations in [1, 3]:
            result = directory / f"iterations-{iterations}"
            subprocess.run([sys.executable, str(HERE / "run.py"), str(directory), "--output", str(result),
                            "--iterations", str(iterations), "--warmups", "0", "--repeats", "1",
                            "--modes", *args.modes], check=True)
            expected = scalar_reference(X, C, iterations)
            for mode in args.modes:
                actual = np.loadtxt(result / f"{mode}-0.csv", delimiter=",", ndmin=2)
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6,
                                           err_msg=f"{name} / {mode} / {iterations}")
                if mode in thesis_modes:
                    log = (result / f"{mode}-0.log").read_text()
                    blas, skipped = map(int, re.search(r"\[KMEANS_DISPATCH\] blas=(\d+) zero_skip=(\d+)", log).groups())
                    if mode == "daphne_blas":
                        assert skipped == 0
                        if name != "one_column":
                            assert blas == 2 * iterations
                    if name == "acquired_assignment" and mode == "daphne_static":
                        assert skipped == 0
                    if name == "acquired_assignment" and mode == "daphne_adaptive":
                        assert skipped == iterations
                    if name == "static_sparse" and mode == "daphne_static":
                        assert skipped >= iterations
    print("All finite-input fixtures agree with the independent scalar implementation and dispatch checks passed.")


if __name__ == "__main__":
    main()
