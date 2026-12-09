// Benchmark-only memoization for pure, deterministic f64 UDFs on finite nonnegative inputs.
#include <runtime/local/kernels/AnalyzeDataDispatch.h>
#include <runtime/local/kernels/Map.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>

using Clock = std::chrono::steady_clock;

extern "C" void distinctMap(DenseMatrix<double> **res, const DenseMatrix<double> *arg, void *func, DaphneContext *ctx) {
    const auto start = Clock::now();
    const char *setting = std::getenv("DAPHNE_MAP_MODE");
    const std::string mode = setting ? setting : "normal";
    if (mode != "normal" && mode != "forced" && mode != "adaptive")
        throw std::invalid_argument("invalid DAPHNE_MAP_MODE");
    const char *fraction = std::getenv("DAPHNE_MAP_THRESHOLD");
    const double threshold = fraction ? std::stod(fraction) : 0.1;
    if (!std::isfinite(threshold) || threshold < 0 || threshold > 1)
        throw std::invalid_argument("DAPHNE_MAP_THRESHOLD must be in [0, 1]");
    const size_t numRows = arg->getNumRows();
    const size_t numCols = arg->getNumCols();
    const size_t numElements = numRows * numCols;
    const double numDistinct = arg->numDistinct >= 0 ? double(arg->numDistinct) : arg->numDistinctEstimate.value_or(-1);
    const bool useCache =
        mode == "forced" || (mode == "adaptive" && numDistinct >= 0 && numDistinct <= numElements * threshold);
    size_t calls = 0;
    if (useCache) {
        if (!*res)
            *res = DataObjectFactory::create<DenseMatrix<double>>(numRows, numCols, false);
        auto udf = reinterpret_cast<double (*)(double)>(func);
        std::unordered_map<double, double> cache;
        // Only exact counts determine preallocation. Estimates affect selection, never correctness.
        if (arg->numDistinct >= 0)
            cache.reserve(static_cast<size_t>(arg->numDistinct));
        const double *valuesArg = arg->getValues();
        double *valuesRes = (*res)->getValues();
        for (size_t r = 0; r < numRows; ++r) {
            for (size_t c = 0; c < numCols; ++c) {
                const double val = valuesArg[c];
                auto it = cache.find(val);
                if (it == cache.end()) {
                    it = cache.emplace(val, udf(val)).first;
                    ++calls;
                }
                valuesRes[c] = it->second;
            }
            valuesArg += arg->getRowSkip();
            valuesRes += (*res)->getRowSkip();
        }
    } else {
        map(*res, arg, func, ctx);
        calls = numElements;
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    std::fprintf(stderr,
                 "[MAP] {\"map_seconds\":%.17g,\"path\":\"%s\",\"udf_calls\":%zu,\"observed_distinct\":%.17g}\n",
                 seconds, useCache ? "memoized" : "normal", calls, numDistinct);
}

// Time the existing acquisition implementation without changing its requests or algorithm.
extern "C" void distinctMapAnalyze(const DenseMatrix<double> *arg, bool sparsity, bool symmetric, bool bounds,
                                   bool numDistinct, int kernelId, DaphneContext *ctx) {
    const auto start = Clock::now();
    analyzeData(arg, sparsity, symmetric, bounds, numDistinct, ctx);
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    std::fprintf(stderr, "[ACQUISITION] %.17g\n", seconds);
}
