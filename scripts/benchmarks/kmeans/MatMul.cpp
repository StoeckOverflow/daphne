// Benchmark-only port of the thesis's dense-storage zero-skipping MatMul.
#include <runtime/local/instrumentation/KernelInstrumentation.h>
#include <runtime/local/kernels/MatMul.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
struct DispatchCounts {
    std::atomic<size_t> blas{0}, zeroSkip{0};
    ~DispatchCounts() {
        std::fprintf(stderr, "[KMEANS_DISPATCH] blas=%zu zero_skip=%zu\n", blas.load(), zeroSkip.load());
    }
} counts;

} // namespace

extern "C" void kmeansMatMul(DenseMatrix<double> **res_, const DenseMatrix<double> *lhs, const DenseMatrix<double> *rhs,
                             bool transa, bool transb, int kernelId, DaphneContext *ctx) {
    preKernelInstrumentation(kernelId, ctx);
    auto &res = *res_;
    const char *setting = std::getenv("DAPHNE_KMEANS_MATMUL");
    const std::string mode = setting ? setting : "blas";
    if (mode != "blas" && mode != "properties" && mode != "force")
        throw std::runtime_error("DAPHNE_KMEANS_MATMUL must be blas, properties or force");
    const bool candidate = mode == "force" || (mode == "properties" && lhs->sparsity >= 0.0 && lhs->sparsity <= 0.01);
    // Benchmark contract: operands and intermediates must remain finite.
    // Rounding and signed-zero differences from BLAS remain part of the benchmark contract.
    if (!candidate || transa || transb || lhs->getNumCols() == 0) {
        ++counts.blas;
        matMul(res, lhs, rhs, transa, transb, ctx);
    } else {
        if (lhs->getNumCols() != rhs->getNumRows())
            throw std::runtime_error("K-means MatMul shape mismatch");
        ++counts.zeroSkip;
        const size_t numRowsLhs = lhs->getNumRows();
        const size_t numColsLhs = lhs->getNumCols();
        const size_t numColsRhs = rhs->getNumCols();
        if (!res)
            res = DataObjectFactory::create<DenseMatrix<double>>(numRowsLhs, numColsRhs, false);
        const double *valuesLhs = lhs->getValues();
        const double *valuesRhsBeg = rhs->getValues();
        double *valuesRes = res->getValues();
        for (size_t r = 0; r < numRowsLhs; ++r) {
            const double valLhs = valuesLhs[0];
            if (valLhs == 0)
                std::fill_n(valuesRes, numColsRhs, 0.0);
            else
                for (size_t c = 0; c < numColsRhs; ++c)
                    valuesRes[c] = valLhs * valuesRhsBeg[c];
            for (size_t i = 1; i < numColsLhs; ++i) {
                const double valLhs = valuesLhs[i];
                if (valLhs != 0) {
                    const double *valuesRhs = valuesRhsBeg + i * rhs->getRowSkip();
                    for (size_t c = 0; c < numColsRhs; ++c)
                        valuesRes[c] += valLhs * valuesRhs[c];
                }
            }
            valuesRes += res->getRowSkip();
            valuesLhs += lhs->getRowSkip();
        }
    }
    postKernelInstrumentation(kernelId, ctx);
}
