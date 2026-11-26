```sh
# Generate sorted data
python3 scripts/benchmarks/sorted_filter/generate_data.py \
    benchmark-results/sorted-filter/input.csv --rows 1000000

# Run all six modes
python3 scripts/benchmarks/sorted_filter/run.py \
    benchmark-results/sorted-filter/input.csv --repeats 3

# Plot results
python3 scripts/benchmarks/sorted_filter/plot.py \
    benchmark-results/sorted-filter/timings.csv

# Optional: correctness check on a tiny fixture
python3 scripts/benchmarks/sorted_filter/generate_data.py \
    benchmark-results/sorted-filter/check/input.csv --rows 32
python3 scripts/benchmarks/sorted_filter/run.py \
    benchmark-results/sorted-filter/check/input.csv \
    --output benchmark-results/sorted-filter/check --check-only
```
