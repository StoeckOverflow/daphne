#!/usr/bin/env python3
"""Plot measured processing time, including conversion and acquisition."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+", help="timings.csv files for different centroid counts")
    parser.add_argument("--output", type=Path, help="output image path")
    parser.add_argument("--log-scale", action=argparse.BooleanOptionalAction, default=True,
                        help="use a logarithmic runtime axis (default)")
    parser.add_argument("--title", default="K-means evaluation results", help="dataset and storage description")
    args = parser.parse_args()
    rows = []
    reference = None
    for path in args.input:
        metadata = json.loads(path.with_name("environment.json").read_text())
        configuration = {key: metadata[key] for key in
                         ("input_sha256", "rows", "features", "iterations", "threads", "cpus")}
        if reference is not None and configuration != reference:
            raise ValueError("Compare the same input, iteration count and CPU configuration")
        reference = configuration
        with path.open() as stream:
            rows.extend(dict(row, centroids=metadata["centroids"]) for row in csv.DictReader(stream))
    labels = {"tensorflow_normal": "TensorFlow CPU",
              "daphne_blas": "DAPHNE – BLAS only",
              "daphne_static": "DAPHNE – Compile-time inference only",
              "daphne_adaptive": "DAPHNE – Adaptive analysis",
              "daphne_normal": "DAPHNE – CSR selection",
              "daphne_analysis": "DAPHNE – CSR + analysis only",
              "daphne_force_zero": "DAPHNE – Forced zero-skip",
              "numpy_normal": "NumPy", "scipy_sparse": "SciPy CSR", "scipy_dense": "SciPy dense"}
    colors = {"tensorflow_normal": "#77aa44", "daphne_blas": "#3377aa",
              "daphne_static": "#ffbb00", "daphne_adaptive": "#bb5500",
              "daphne_normal": "#3377aa", "daphne_analysis": "#bb5500",
              "scipy_sparse": "#77aa44"}
    modes = [mode for mode in labels if any(row["mode"] == mode for row in rows)]
    if not modes or any(row["status"] != "ok" for row in rows):
        raise ValueError("Expected validated measurements")
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    counts = sorted({row["centroids"] for row in rows})
    width = 0.8 / len(modes)
    for i, mode in enumerate(modes):
        if {row["centroids"] for row in rows if row["mode"] == mode} != set(counts):
            raise ValueError(f"Missing centroid configurations for {mode}")
        groups = [np.array([float(row["processing_seconds"]) for row in rows
                            if row["mode"] == mode and row["centroids"] == count]) for count in counts]
        if any(not np.isfinite(group).all() or (group <= 0).any() for group in groups):
            raise ValueError("Expected finite positive processing times")
        means = np.array([group.mean() for group in groups])
        errors = [means - [group.min() for group in groups],
                  [group.max() for group in groups] - means]
        positions = np.arange(len(counts)) + (i - (len(modes) - 1) / 2) * width
        ax.bar(positions, means, width=width * 0.95, yerr=errors, capsize=2,
               color=colors.get(mode), edgecolor="black", linewidth=0.6, label=labels[mode])
        for position, group in zip(positions, groups):
            ax.annotate(f"{group.mean():.4g}", (position, group.max()), xytext=(0, 5),
                        textcoords="offset points", ha="center", va="bottom", rotation=90, fontsize=8)
    ax.set_xticks(np.arange(len(counts)), [f"K={count}" for count in counts])
    ax.set_xlabel("Number of centroids (K)", fontweight="bold")
    ax.set_ylabel("Runtime (seconds" + (", log scale)" if args.log_scale else ")"), fontweight="bold")
    fig.suptitle(f"{args.title} ({metadata['rows']:,} × {metadata['features']:,})", fontweight="bold")
    ax.set_title("K-means processing runtime (without data loading)", fontsize=11, fontweight="bold")
    if args.log_scale:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.margins(y=0.3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    fig.text(0.5, -0.035, "Mean with min/max whiskers. Includes conversion and acquisition. Excludes loading and compilation.",
             ha="center", fontsize=9)
    path = args.output or args.input[0].with_name("kmeans_log.png" if args.log_scale else "kmeans.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
