```sh
# Build DAPHNE from the repository root
./build.sh

# Install benchmark systems and plotting dependencies
python3 -m venv benchmark-results/sorted-filter/.venv
source benchmark-results/sorted-filter/.venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.1.4 numexpr==2.9.0 polars==2.2.0 duckdb==2.0.1 matplotlib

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

Plots group the workloads as No sort, With sort, and Adaptive. No sort filters without explicit sorting or sortedness acquisition. Native engine optimizations remain enabled. On unsorted correctness fixtures it preserves input order.

Polars uses eager native operations, including `is_sorted`, `search_sorted` and prefix slicing for Adaptive. `POLARS_MAX_THREADS` is set before each process starts. DuckDB sets `threads` and preserves insertion order. The runner checks both effective thread settings and records versions in `environment.json`.

DuckDB has no explicit Adaptive variant. Its native SQL baselines retain automatic zonemaps. CSV reading/loading includes building the input table and its statistics. With sort materializes an ordered table before filtering. Processing includes query planning and result-table materialization, while CSV export is excluded. Predicate and filtering are measured together (`predicate_filter_seconds`), with the separate fields left empty. Diagnostic `--check-only` runs save SQL plans in the logs. These are workload comparisons, not identical physical implementations.

Old timing CSVs remain plottable. New runs require all five libraries (including a separate NumPy threaded implementation) and produce 34 supported ST/MT configurations plus two unavailable DuckDB Adaptive entries. Keep results in a new `--output` directory for each experiment.

NumPy threaded explicitly splits work into contiguous views using `ThreadPoolExecutor`. No sort and With sort fill disjoint slices of one boolean mask in parallel, then use ordinary boolean filtering. Sorting remains single-threaded. Adaptive checks each chunk and every chunk boundary, then uses ordinary sort fallback, binary search and prefix slicing. Timings include allocation, pool startup/shutdown, scheduling and synchronization. Scripts own the pool and pass it to the helpers. Its lifecycle remains included in the predicate or acquisition interval. ST calls NumPy directly without a pool. MT uses at most the configured number of workers, capped by input length. Empty/singleton inputs do not start a pool. Each current workload has only one threaded stage, so pool reuse primarily supports future workloads with multiple threaded operations.
