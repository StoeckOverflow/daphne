```sh
# Build DAPHNE from the repository root
./build.sh

# Install benchmark systems and plotting dependencies
python3 -m venv benchmark-results/sorted-filter/.venv
source benchmark-results/sorted-filter/.venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.1.4 numexpr==2.9.0 polars==2.2.0 duckdb==2.0.1 matplotlib

# Generate unsorted data
python3 scripts/benchmarks/sorted_filter/generate_data.py \
    benchmark-results/sorted-filter/st-mt/input.csv --rows 1000000

# Run ST and MT (DAPHNE MT uses --vec --num-threads=4)
python3 scripts/benchmarks/sorted_filter/run.py \
    benchmark-results/sorted-filter/st-mt/input.csv --threads 4 --warmups 5 --repeats 15

# Plot with CSV reading marked separately
python3 scripts/benchmarks/sorted_filter/plot.py \
    benchmark-results/sorted-filter/st-mt/timings.csv

# Plot all operations separately without CSV reading (linear scale)
python3 scripts/benchmarks/sorted_filter/plot.py \
    benchmark-results/sorted-filter/st-mt/timings.csv --operations --exclude-read

# Plot without CSV reading (property transfer remains included)
python3 scripts/benchmarks/sorted_filter/plot.py \
    benchmark-results/sorted-filter/st-mt/timings.csv --exclude-read

# Optional: correctness check, including unsorted input
python3 scripts/benchmarks/sorted_filter/run.py PATH_TO_SMALL_CSV \
    --output benchmark-results/sorted-filter/st-mt/check --threads 4 --check-only
```

With sort and Adaptive both sort unsorted input. Adaptive uses sorted search afterwards. DAPHNE infers ascending sortedness from order and transfers it to the runtime predicate without an acquisition scan. Property-transfer time is included in processing. Python fast paths select a prefix without a full mask or explicit copy. MT permits multiple CPUs but does not parallelize every operation.
DAPHNE supports `--vec --adaptiveAnalyze` only for this straight-line dense single-column int64 workload.
DAPHNE's CSV reader does not support empty input. Regenerate input for this unsorted experiment and keep its results separate from the previous sorted-input experiment.

CSV-inclusive plots label total time in black and processing time in blue. Processing excludes CSV loading and includes property transfer. No acquisition scan runs in this experiment. Historical acquisition timings remain visible in purple when plotting older results. CSV-excluded plots omit the total-time label.

Plots group the workloads as No sort, With sort, and Adaptive. No sort filters without explicit sorting or sortedness acquisition. Native engine optimizations remain enabled. On unsorted correctness fixtures it preserves input order.

Polars uses eager native operations, including `sort`, `search_sorted` and prefix slicing for Adaptive. `POLARS_MAX_THREADS` is set before each process starts. DuckDB sets `threads` and preserves insertion order. The runner checks both effective thread settings and records versions in `environment.json`.

DuckDB has no explicit Adaptive variant. Its native SQL baselines retain automatic zonemaps. CSV reading/loading includes building the input table and its statistics. With sort materializes an ordered table before filtering. Processing includes query planning and result-table materialization, while CSV export is excluded. Predicate and filtering are measured together (`predicate_filter_seconds`), with the separate fields left empty. Diagnostic `--check-only` runs save SQL plans in the logs. These are workload comparisons, not identical physical implementations.

Old timing CSVs remain plottable. Retired NumPy threaded results are excluded from plots. The runner requests all DAPHNE statistics entries with `--statistics-limit=0`, including small property-transfer calls. New runs require all five libraries and produce 28 supported ST/MT configurations plus two unavailable DuckDB Adaptive entries. Keep results in a new `--output` directory for each experiment.

The runner defaults to five warm-up rounds and 15 measured repetitions, shuffling configuration order in each round. Each workload runs in a fresh process, so these warm-ups exercise filesystem caches and the machine, not a persistent process or thread pool. Warm-up outputs are checked but excluded from the timing CSV. Completed measured rounds are saved incrementally.
