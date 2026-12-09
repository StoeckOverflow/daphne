#!/usr/bin/env python3
"""Plot complete processing time and included property-acquisition time."""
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
    parser.add_argument("input", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    reference = None
    for path in args.input:
        metadata = json.loads(path.with_name("environment.json").read_text())
        config = {k: metadata[k] for k in ["rows", "threshold", "cpu", "modes"]}
        if reference is not None and config != reference:
            raise ValueError("Compare matching row counts, thresholds, modes and CPU settings")
        reference = config
        with path.open() as stream:
            rows.extend(csv.DictReader(stream))
    if not rows or any(row["status"] != "ok" for row in rows):
        raise ValueError("Expected validated measurements")
    modes = reference["modes"]
    functions = list(dict.fromkeys(row["function"] for row in rows))
    counts = sorted({int(row["numDistinct"]) for row in rows})
    fig, axes = plt.subplots(len(functions), 1, squeeze=False, figsize=(12, 4 * len(functions)), layout="constrained")
    width = 0.85 / len(modes)
    for ax, function in zip(axes[:, 0], functions):
        for i, mode in enumerate(modes):
            for j, count in enumerate(counts):
                group = [r for r in rows if r["function"] == function and r["mode"] == mode and int(r["numDistinct"]) == count]
                if not group:
                    raise ValueError(f"Missing {function}/{mode}/{count}")
                times = np.array([float(r["processing_seconds"]) for r in group])
                acquisition = np.mean([float(r["acquisition_seconds"]) for r in group])
                if acquisition > times.mean() + 1e-6:
                    raise ValueError("Acquisition exceeds processing timer scope")
                x = j + (i - (len(modes) - 1) / 2) * width
                execution = max(0, times.mean() - acquisition)
                color = f"C{i}"
                ax.bar(x, execution, width, color=color, label=mode.replace("_", " ") if j == 0 else None)
                ax.bar(x, acquisition, width, bottom=execution, color=color, hatch="///", edgecolor="black", linewidth=0.4)
                ax.errorbar(x, times.mean(), yerr=[[times.mean()-times.min()], [times.max()-times.mean()]], color="black", capsize=2)
                ax.annotate(f"{times.mean():.4g} s", (x, times.max()), xytext=(0, 5),
                            textcoords="offset points", ha="center", va="bottom", rotation=90, fontsize=8)
        ax.set_xticks(range(len(counts)), [f"{100*c/reference['rows']:.3g}%" for c in counts])
        ax.set_xlabel("Distinct values / input elements")
        ax.set_ylabel("Runtime (seconds)")
        ax.set_title(f"{function.capitalize()}-cost function, {reference['rows']:,} elements")
        maximum = max(float(r["processing_seconds"]) for r in rows if r["function"] == function)
        ax.set_ylim(0, maximum * 1.35)
        ax.legend(loc="upper left", fontsize=8, ncol=3)
    fig.suptitle("Distinct-map processing (mean, min/max) — hatching: property acquisition")
    fig.savefig(args.output, dpi=160)
    print(args.output)


if __name__ == "__main__":
    main()
