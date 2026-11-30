```sh
# Generate sorted data
python3 scripts/benchmarks/sorted_filter/generate_data.py \
    benchmark-results/sorted-filter/st-mt/input.csv --rows 1000000

# Run ST and MT (DAPHNE MT uses --vec --num-threads=4)
python3 scripts/benchmarks/sorted_filter/run.py \
    benchmark-results/sorted-filter/st-mt/input.csv --threads 4 --repeats 3

# Plot with CSV reading marked separately
python3 scripts/benchmarks/sorted_filter/plot.py \
    benchmark-results/sorted-filter/st-mt/timings.csv

# Plot all operations separately without CSV reading (linear scale)
python3 scripts/benchmarks/sorted_filter/plot.py \
    benchmark-results/sorted-filter/st-mt/timings.csv --operations --exclude-read

# Plot without CSV reading (acquisition remains included)
python3 scripts/benchmarks/sorted_filter/plot.py \
    benchmark-results/sorted-filter/st-mt/timings.csv --exclude-read

# Optional: correctness check, including unsorted input
python3 scripts/benchmarks/sorted_filter/run.py PATH_TO_SMALL_CSV \
    --output benchmark-results/sorted-filter/st-mt/check --threads 4 --check-only
```

Adaptive includes sortedness detection. Python fast paths reuse sorted input and select a prefix without a full mask or explicit copy. MT permits multiple CPUs but does not parallelize every operation.
DAPHNE supports `--vec --adaptiveAnalyze` only for this straight-line dense single-column int64 workload.
DAPHNE's CSV reader does not support empty input. Existing known-sorted timing CSVs cannot be reused.

Plots group the workloads as No sort, With sort, and Adaptive. No sort evaluates the full predicate and filters without sorting or acquiring sortedness. On unsorted correctness fixtures it preserves input order.
