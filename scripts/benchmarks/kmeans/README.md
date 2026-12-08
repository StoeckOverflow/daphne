# K-means: thesis reproduction and sparse baselines

Run from the repository root with a built `bin/daphne`. All measurements and
extension build products remain local under `benchmark-results/`.

```sh
# In your benchmark virtual environment
python -m pip install numpy scipy matplotlib
# Required only for the TensorFlow mode
python -m pip install tensorflow-cpu==2.16.2
python scripts/benchmarks/kmeans/build_extension.py

# Small correctness and dispatch tests
OPENBLAS_NUM_THREADS=1 python scripts/benchmarks/kmeans/check.py \
    benchmark-results/kmeans/check-thesis \
    --modes daphne_blas daphne_static daphne_adaptive daphne_force_zero scipy_dense

# Same x104 subset and initial centroids for all systems
python scripts/benchmarks/kmeans/prepare_sparse.py \
    ~/dev/Experiment_493161__2026-02-20/experiment/end-to-end-matmul/x104.mtx \
    benchmark-results/kmeans/x104-5000 --limit 5000 --centroids 128

# The four thesis-style variants
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmarks/kmeans/run.py \
    benchmark-results/kmeans/x104-5000 --suite thesis \
    --output benchmark-results/kmeans/thesis-run --iterations 10 \
    --threads 1 --warmups 5 --repeats 20
python scripts/benchmarks/kmeans/plot.py benchmark-results/kmeans/thesis-run/timings.csv
```

Use a new output directory for each run. To include additional baselines, select
`--modes daphne_blas daphne_static daphne_adaptive tensorflow_normal daphne_normal scipy_sparse scipy_dense`.
TensorFlow must be installed when selected. Missing dependencies are errors, not
silently skipped variants. Small generated inputs are also available through
`generate_data.py OUTPUT --rows 1000 --features 32 --centroids 8 --density 0.1`.

## Dense thesis dataset

Use the thesis dimensions (100,000 rows, 1,000 features), uniform values in
[0, 1), and independent uniform initial centroids. Unlike the original unseeded
runs, seed 42 makes the shared input reproducible. The f64 matrix occupies
800 MB before intermediate allocations. CSV storage is larger.

```sh
python scripts/benchmarks/kmeans/generate_data.py \
    benchmark-results/kmeans/dense-100000x1000/input-k128 --thesis-dense --centroids 128
python scripts/benchmarks/kmeans/run.py \
    benchmark-results/kmeans/dense-100000x1000/input-k128 --suite thesis \
    --output benchmark-results/kmeans/dense-100000x1000/run-k128 \
    --iterations 10 --threads 1 --warmups 3 --repeats 10 --timeout 3600
```

The original thesis used K = 2, 5, 10, 25, 50, 100, 500, 1000. Change
`--centroids` and both directory names for each configuration. With the same
seed, the input matrix stays identical. Keep the current empty-cluster handling
and shared-input validation. Do not label dense-storage x104 results as this
dense dataset.

## Variants

| Mode | Implementation |
| --- | --- |
| `daphne_blas` | Dense storage, extension always delegates to ordinary MatMul/BLAS. Property information cannot enable zero skipping. |
| `daphne_static` | Dense storage, `--transfer-data-properties`, zero skipping selected using sparsity propagated at compile time. No runtime acquisition. |
| `daphne_adaptive` | Same extension plus `--adaptiveAnalyze`. Acquired sparsity can enable additional zero-skipping calls. |
| `tensorflow_normal` | Eager CPU TensorFlow with dense f64 tensors. |
| `daphne_normal` | Ordinary DAPHNE, CSR selected from nnz metadata for Matrix Market inputs. |
| `scipy_sparse` | CSR input and sparse-dense products. |
| `scipy_dense` | Dense arrays and SciPy BLAS `dgemm`. |
| `numpy_normal` | Dense arrays and NumPy matrix multiplication. |
| `daphne_analysis` | Diagnostic: ordinary kernels plus analysis, without the extension. |
| `daphne_force_zero` | Diagnostic: force the extension's zero-skipping path where legal. |

`MatMul.cpp` ports the original dense-storage loop from gghsu's
`adaptive-analysis-property` implementation using DAPHNE's existing kernel
extension API. The only compiler addition is an independent
`--transfer-data-properties` switch for the existing transfer pass. Production
MatMul is unchanged. The selector uses
known `lhs->sparsity <= 0.01` and non-transposed inputs, as in thesis section 6.3.
All thesis DAPHNE variants use the same extension wrapper. The BLAS-only variant
ignores properties rather than disabling unrelated compiler optimizations.

The benchmark extension requires finite operands and intermediates. It does not
scan the RHS before zero skipping, matching the thesis's multiplication path.
NaN/Inf and overflow behavior are outside this benchmark contract. The runner
checks input values, reference intermediates and final outputs outside the timed
region. These checks do not prove that every implementation's intermediates are
finite. This is not a general-purpose production kernel.
The extension still falls back for transposed operands and empty reduction axes.
The comparison allows floating-point rounding and signed-zero changes, not
bitwise equivalence with BLAS. Earlier measurements with the RHS scan must not
be mixed with measurements from this version.
The extension records actual BLAS
and zero-skipping call counts at process exit. The runner requires exactly two
multiplications per iteration to reach the extension for nondegenerate shapes.
Single-column correctness fixtures may have a multiplication canonicalized away.

The current planner may acquire comparison bounds as well as sparsity and may
repeat acquisitions inside the loop. Those costs remain measured. This uses the
current acquisition infrastructure, not an exact reproduction of the legacy
planner. The 5,000-square x104 subset has about 1.42% nonzeros, above the 1%
threshold. Its input multiplication therefore stays on BLAS. With more than 100
centroids, the changing assignment matrix can fall below the threshold and
provide the runtime opportunity. Always inspect the recorded dispatch counts.

The numerical loops live directly in `numpy_normal.py`, `scipy_dense.py`,
`scipy_sparse.py`, and `tensorflow_normal.py`. `workload.py` only shares argument
parsing, input loading, and result reporting. Each script explicitly times its
representation conversion and iteration loop.

## Inputs and correctness

All variants read the same data and initial centroids, execute the same number
of iterations, share exact ties equally, and retain old centroids for empty
clusters. The workload follows the thesis, with the empty-cluster correction
from `thesis-experiment-reproduction` (`4c0b8669`). This is not a comparison with
scikit-learn's different initialization, convergence or tie policies.

Every execution, including warmups, checks final centroids and objective.
`check.py` also compares one and three iterations with an independent scalar
reference and checks static versus acquired dispatch. DAPHNE CSV output requires
2e-5 relative / 2e-6 absolute tolerance. Near-tie rounding may change assignments
on arbitrary data. Investigate validation failures rather than relaxing checks.

Sparse preparation expands symmetric Matrix Market input, combines duplicates,
removes stored zeros, and writes exact nnz metadata. Only initial centroid rows
are densified during preparation. Source hashes and centroid row indices are
recorded. Reference validation keeps Matrix Market input sparse.

For full sparse x104, omit `--limit` and use `--suite sparse` (the default).
That suite selects `daphne_normal`, `daphne_analysis`, and `scipy_sparse` for
Matrix Market input. Dense variants reject inputs exceeding 1 GiB by default,
so the full 94 GB dense x104 allocation is not attempted. Dense centroids and
assignment matrices still consume memory proportional to the centroid count.

## Timing

Processing includes iterations, allocations, runtime acquisition, dispatch and
Python representation conversion. Loading is separate. DAPHNE constructs its
chosen representation while reading, whereas Python Matrix Market baselines
parse first and convert afterwards. Compare loading plus processing as well as
individual stages. Output serialization and validation are outside processing.
Process wall time includes imports/compilation and output serialization, but
not the parent runner's validation. Process peak RSS includes loading and output.
DAPHNE compilation and kernel times are also recorded. Kernel timers are subsets
of processing, not additional costs to add to it.

The runner shuffles fresh processes, limits CPU affinity and library threads,
and disables TensorFlow GPU use. Warmups exercise the machine and filesystem,
not persistent runtimes. `--threads` controls library threading, not DAPHNE's
vectorized engine. The adaptive vectorized planner does not support K-means.
Ordinary CSR-dense MatMul uses rowwise execution with `DAPHNE_ADAPTIVE=0`.

Raw timings, logs, IR, kernel names, dispatch counts, memory, source snapshots
and plots are saved with each run. Plots show centroid count on the x-axis and
grouped bars of mean processing time in seconds with min/max whiskers on a logarithmic y-axis. Pass multiple
`timings.csv` files to compare centroid counts on the same input and CPU setup:

```sh
python scripts/benchmarks/kmeans/plot.py \
    benchmark-results/kmeans/thesis-x104-5000-10reps-v2/run-k*/timings.csv \
    --output benchmark-results/kmeans/thesis-x104-5000-10reps-v2/kmeans.png
```

Use `--title` to identify the dataset and storage. Use `--no-log-scale` for a linear runtime axis.
Conversion and acquisition remain included in processing time.
