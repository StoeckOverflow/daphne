#!/usr/bin/env python3
"""Compare normal and adaptive workloads in single- and multi-thread configurations."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SYSTEMS = {"numpy": ("NumPy", "#56B4E9"), "pandas": ("pandas", "#009E73"),
           "daphne": ("DAPHNE", "#E69F00"), "polars": ("Polars", "#CC79A7"),
           "duckdb": ("DuckDB", "#D55E00")}
EXECUTION = ["read_seconds", "order_seconds", "predicate_seconds", "filter_seconds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="ST/MT timings.csv from run.py")
    parser.add_argument("--output", type=Path, help="PNG, PDF or SVG")
    views = parser.add_mutually_exclusive_group()
    views.add_argument("--exclude-read", action="store_true", help="Plot processing time without CSV reading / loading")
    views.add_argument("--unmarked-read", action="store_true", help="Include CSV reading / loading in the execution segment")
    parser.add_argument("--operations", action="store_true", help="Stack acquisition, sorting, predicate, and filtering separately")
    args = parser.parse_args()
    execution_fields = [field for field in EXECUTION if field != "read_seconds"]
    data = pd.read_csv(args.input)
    required = {"system", "approach", "thread_configuration", "threads", "status",
                "acquisition_seconds", *EXECUTION}
    if not required.issubset(data.columns):
        parser.error("Run the ST/MT benchmark first. Old known-sorted results are not compatible.")
    data = data[data.system != "numpy_threaded"].copy()
    systems = {name: style for name, style in SYSTEMS.items() if name in data.system.values}
    valid = data[data.status == "ok"].copy()
    combined = valid.system == "duckdb"
    if combined.any():
        if "predicate_filter_seconds" not in valid or valid.loc[combined, "predicate_filter_seconds"].isna().any():
            parser.error("DuckDB needs combined predicate/filter timings")
        if valid.loc[combined, ["predicate_seconds", "filter_seconds"]].notna().any().any():
            parser.error("DuckDB predicate/filter timings must not be counted twice")
        valid.loc[combined, ["predicate_seconds", "filter_seconds"]] = 0.0
    if "predicate_filter_seconds" not in valid:
        valid["predicate_filter_seconds"] = 0.0
    valid.loc[~combined, "predicate_filter_seconds"] = 0.0
    if "transfer_seconds" not in valid:
        valid["transfer_seconds"] = 0.0
    valid["transfer_seconds"] = valid.transfer_seconds.fillna(0.0)
    execution_fields.extend(["predicate_filter_seconds", "transfer_seconds"])
    times = valid[["acquisition_seconds", "predicate_filter_seconds", "transfer_seconds"] + EXECUTION]
    if not np.isfinite(times.to_numpy()).all() or (times < 0).any().any():
        parser.error("Timings must be finite, nonnegative seconds")
    valid["acquisition"] = valid.acquisition_seconds * 1000
    valid["execution"] = valid[execution_fields].sum(axis=1) * 1000
    valid["processing"] = valid.acquisition + valid.execution
    valid["reading"] = 0.0 if args.exclude_read else valid.read_seconds * 1000
    valid["total"] = valid.reading + valid.acquisition + valid.execution
    if args.operations:
        segments = [("reading", "CSV reading / loading", "..."),
                    ("acquisition", "Property acquisition", "///"),
                    ("order_seconds", "Sorting", "xxx"),
                    ("predicate_seconds", "Predicate", "---"),
                    ("filter_seconds", "Filtering", "")]
        if valid.transfer_seconds.any():
            segments.append(("transfer_seconds", "Property transfer", "++"))
        if combined.any():
            segments.append(("predicate_filter_seconds", "Predicate + filtering", "+++"))
        for field in execution_fields:
            valid[field] *= 1000
    else:
        segments = [("acquisition", "Property acquisition", "///"),
                    ("execution", "Execution", "")]
        if args.unmarked_read:
            valid["execution"] += valid.reading
            segments[1] = ("execution", "Execution incl. loading", "")
        elif not args.exclude_read:
            segments.insert(0, ("reading", "CSV reading / loading", "..."))
    if not valid.acquisition.any():
        segments = [segment for segment in segments if segment[0] != "acquisition"]
    if args.exclude_read:
        segments = [segment for segment in segments if segment[0] != "reading"]
    groups = [("normal", "With sort"), ("fast", "Adaptive")]
    if "no_sort" in data.approach.values:
        groups.insert(0, ("no_sort", "No sort"))
    fig, axes = plt.subplots(2, 1, figsize=(max(10, len(systems) * len(groups) * 1.8), 9), sharey=True)
    for ax, thread_mode in zip(axes, ["ST", "MT"]):
        configuration = data[data.thread_configuration == thread_mode]
        counts = configuration.threads.unique()
        if len(counts) != 1:
            parser.error(f"Expected one thread count for {thread_mode}")
        for group, (approach, _) in enumerate(groups):
            for index, (system, (label, color)) in enumerate(systems.items()):
                x = group * (len(systems) + 1) + index
                rows = valid[(valid.thread_configuration == thread_mode) &
                             (valid.approach == approach) & (valid.system == system)]
                if rows.empty:
                    unsupported = configuration[(configuration.system == system) &
                                                (configuration.approach == approach) &
                                                (configuration.status == "unsupported")]
                    if unsupported.empty:
                        parser.error(f"Missing configuration: {thread_mode} {approach} {system}")
                    ax.text(x, 0.02, "Unavailable", ha="center", fontsize=9,
                            transform=ax.get_xaxis_transform())
                    continue
                height = 0.0
                for field, _, hatch in segments:
                    duration = rows[field].mean()
                    if duration > 0:
                        ax.bar(x, duration, bottom=height, color=color, edgecolor="black",
                               linewidth=0.4, hatch=hatch, alpha=0.45 if field == "reading" else 1,
                               width=0.65, zorder=3)
                    height += duration
                ax.errorbar(x, height, yerr=[[max(0, height - rows.total.min())],
                                           [max(0, rows.total.max() - height)]],
                            fmt="none", ecolor="#333333", capsize=4, zorder=4)
                labels = []
                if not args.exclude_read:
                    labels.append((f"Total {height:.1f} ms", "black"))
                labels.append((f"Processing {rows.processing.mean():.1f} ms", "#0072B2"))
                if rows.acquisition.mean() > 0:
                    labels.append((f"Acquisition {rows.acquisition.mean():.2f} ms", "#7B3294"))
                for index, (text, color) in enumerate(reversed(labels)):
                    ax.annotate(text, xy=(x, rows.total.max()),
                                xytext=(0, 5 + 14 * index), textcoords="offset points",
                                ha="center", va="bottom", fontsize=9, color=color)
        ax.set_xticks([group * (len(systems) + 1) + index for group in range(len(groups)) for index in range(len(systems))],
                      [label for label, _ in systems.values()] * len(groups))
        for group, (_, label) in enumerate(groups):
            ax.text(group * (len(systems) + 1) + (len(systems) - 1) / 2, -0.16, label, ha="center", transform=ax.get_xaxis_transform(), fontweight="bold")
        ax.set(title=f"{thread_mode} — {int(counts[0])} logical CPU(s) allowed",
               ylabel="Time (ms)", xlim=(-0.7, (len(systems) + 1) * len(groups) - 1.3))
        ax.set_ylim(0, max(valid.total.max() * 1.35, 1.0))
        ax.grid(axis="y", alpha=0.25)
    label_legend = [Line2D([], [], color="#0072B2", label="Processing label: execution + property overhead, excludes CSV loading")]
    if valid.acquisition.any():
        label_legend.append(Line2D([], [], color="#7B3294", label="Acquisition label: property analysis (included in processing)"))
    if not args.exclude_read:
        label_legend.insert(0, Line2D([], [], color="black", label="Total label: CSV loading + processing"))
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in systems.values()] +
               [Patch(facecolor="white", edgecolor="black", hatch=hatch, label=label)
                for _, label, hatch in segments] + label_legend, loc="upper center", ncol=4)
    adaptation = ("Adaptive: sortedness acquisition and sorted search." if valid.acquisition.any() else
                  "Adaptive: sort first, then sorted search. DAPHNE transfers compiler-inferred sortedness.")
    fig.text(0.09, 0.02,
             "Means with min–max whiskers. " +
             ("Excludes CSV loading and writing; DAPHNE compilation excluded.\n" if args.exclude_read
              else "Includes CSV loading; excludes writing and DAPHNE compilation. Blue labels exclude loading and include property transfer.\n") +
             adaptation + "\n" +
             "MT DAPHNE uses --vec. Thread limits do not parallelize every operation.\n" +
             ("DuckDB includes query planning and materialization; Adaptive is unavailable." if "duckdb" in systems
              else "DAPHNE adaptation is restricted to this single-column integer workload."), fontsize=9)
    fig.subplots_adjust(top=0.81, bottom=0.20, hspace=0.48, left=0.09, right=0.98)
    filename = ("sorted_filter_processing_operations.png" if args.operations and args.exclude_read else
                "sorted_filter_operations.png" if args.operations else
                "sorted_filter_unmarked_read.png" if args.unmarked_read else
                "sorted_filter_processing.png" if args.exclude_read else "sorted_filter.png")
    output = args.output or args.input.with_name(filename)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved plot to {output}")


if __name__ == "__main__":
    main()
