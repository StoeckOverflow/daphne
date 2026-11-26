#!/usr/bin/env python3
"""Plot acquisition and execution time for the six sorted-filter methods."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {
    "numpy_normal": "NumPy\nnormal", "numpy_optimized": "NumPy\nknown sorted",
    "pandas_normal": "Pandas\nnormal", "pandas_optimized": "Pandas\nknown sorted",
    "daphne_normal": "DAPHNE\nnormal", "daphne_adaptive": "DAPHNE\nadaptive",
}
EXECUTION = ["read_seconds", "order_seconds", "predicate_seconds", "filter_seconds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="timings.csv from run.py")
    parser.add_argument("--output", type=Path, help="PNG, PDF or SVG")
    parser.add_argument("--title", default="Sorted input: acquisition and execution time")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    rounded = ("statistics_resolution_seconds" in data and
               data["statistics_resolution_seconds"].max() >= 0.01)
    times = data[["acquisition_seconds"] + EXECUTION]
    if set(data["mode"]) != set(LABELS):
        parser.error("CSV must contain exactly the six benchmark modes")
    if not np.isfinite(times.to_numpy()).all() or (times < 0).any().any():
        parser.error("Timings must be finite, nonnegative seconds")
    data["acquisition"] = data["acquisition_seconds"] * 1000
    data["execution"] = data[EXECUTION].sum(axis=1) * 1000
    data["total"] = data["acquisition"] + data["execution"]
    grouped = data.groupby("mode")
    averages = grouped[["acquisition", "execution"]].mean().reindex(LABELS)
    totals = grouped["total"].agg(["min", "max", "count"]).reindex(LABELS)

    # Component means add up to the mean total. Whiskers show the observed range.
    fig, ax = plt.subplots(figsize=(10, 6))
    averages.plot.bar(stacked=True, ax=ax, color=["#E69F00", "#0072B2"], rot=0, zorder=3)
    heights = averages.sum(axis=1)
    errors = np.maximum(0, [heights - totals["min"], totals["max"] - heights])
    ax.errorbar(range(6), heights, yerr=errors, fmt="none", ecolor="#333333", capsize=4)
    ax.set_xticklabels([f"{label}\n(n={totals.loc[mode, 'count']})" for mode, label in LABELS.items()])
    ax.set(xlabel="", ylabel="Time (ms)", title=args.title, ylim=(0, None))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(["Property acquisition", "Execution (read + order + predicate + filter)"],
              loc="upper left", bbox_to_anchor=(0, -0.19), frameon=False)
    fig.text(0.08, 0.025,
             "Means with min–max whiskers, not confidence intervals. Includes reading, excludes compilation and writing.\n" +
             ("DAPHNE kernel times are rounded to 10 ms, including zeros. Small differences are unresolved."
              if rounded else "DAPHNE uses kernel timers. Python uses stage timers."), fontsize=9)
    fig.subplots_adjust(bottom=0.32, left=0.08, right=0.98, top=0.90)
    output = args.output or args.input.with_name("sorted_filter.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved plot to {output}")


if __name__ == "__main__":
    main()
