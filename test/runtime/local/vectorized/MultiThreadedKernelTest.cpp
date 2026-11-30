/*
 * Copyright 2021 The DAPHNE Consortium
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <run_tests.h>

#include <runtime/local/datagen/GenGivenVals.h>
#include <runtime/local/datastructures/DenseMatrix.h>
#include <runtime/local/kernels/CheckEqApprox.h>
#include <runtime/local/kernels/EwBinaryMat.h>
#include <runtime/local/kernels/EwBinaryObjSca.h>
#include <runtime/local/kernels/RandMatrix.h>
#include <runtime/local/vectorized/MTWrapper.h>

#include <catch.hpp>
#include <tags.h>

#define DATA_TYPES DenseMatrix
#define VALUE_TYPES double, float // TODO uint32_t

template <class DT> void funAdd(DT ***outputs, Structure **inputs, DCTX(ctx)) {
    ewBinaryMat(BinaryOpCode::ADD, *outputs[0], reinterpret_cast<DT *>(inputs[0]), reinterpret_cast<DT *>(inputs[1]),
                ctx);
}

template <class DT> void funMul(DT ***outputs, Structure **inputs, DCTX(ctx)) {
    ewBinaryMat(BinaryOpCode::MUL, *outputs[0], reinterpret_cast<DT *>(inputs[0]), reinterpret_cast<DT *>(inputs[1]),
                ctx);
}

TEMPLATE_PRODUCT_TEST_CASE("Multi-threaded-scheduling", TAG_VECTORIZED, (DATA_TYPES), (VALUE_TYPES)) {
    using DT = TestType;
    using VT = typename DT::VT;
    auto dctx = setupContextAndLogger();
    dctx->config.taskPartitioningScheme = SelfSchedulingScheme::GSS;
    dctx->config.minimumTaskSize = 50;

    DT *m1 = nullptr, *m2 = nullptr;
    randMatrix<DT, VT>(m1, 1234, 10, 0.0, 1.0, 1.0, 7, dctx.get());
    randMatrix<DT, VT>(m2, 1234, 10, 0.0, 1.0, 1.0, 3, dctx.get());

    DT *r1 = nullptr, *r2 = nullptr;
    ewBinaryMat<DT, DT, DT>(BinaryOpCode::ADD, r1, m1, m2,
                            dctx.get()); // single-threaded

    static PipelineHWlocInfo topology{dctx->config.queueSetupScheme};
    auto wrapper = std::make_unique<MTWrapper<DT>>(1, topology, dctx.get());
    DT **outputs[] = {&r2};
    bool isScalar[] = {false, false};
    Structure *inputs[] = {m1, m2};
    int64_t outRows[] = {1234};
    int64_t outCols[] = {10};
    VectorSplit splits[] = {VectorSplit::ROWS, VectorSplit::ROWS};
    VectorCombine combines[] = {VectorCombine::ROWS};

    std::vector<std::function<void(DT ***, Structure **, DCTX(ctx))>> funcs;
    funcs.push_back(std::function<void(DT ***, Structure **, DCTX(ctx))>(
        reinterpret_cast<void (*)(DT ***, Structure **, DCTX(ctx))>(reinterpret_cast<void *>(&funAdd<DT>))));
    wrapper->executeCpuQueues(funcs, outputs, isScalar, inputs, 2, 1, outRows, outCols, splits, combines, dctx.get(),
                              false);

    CHECK(checkEqApprox(r1, r2, 1e-6, dctx.get()));

    DataObjectFactory::destroy(m1);
    DataObjectFactory::destroy(m2);
    DataObjectFactory::destroy(r1);
    DataObjectFactory::destroy(r2);
}

TEMPLATE_PRODUCT_TEST_CASE("Multi-threaded X+Y", TAG_VECTORIZED, (DATA_TYPES),
                           (VALUE_TYPES)) { // NOLINT(cert-err58-cpp)
    using DT = TestType;
    using VT = typename DT::VT;
    auto dctx = setupContextAndLogger();

    DT *m1 = nullptr, *m2 = nullptr;
    randMatrix<DT, VT>(m1, 1234, 10, 0.0, 1.0, 1.0, 7, dctx.get());
    randMatrix<DT, VT>(m2, 1234, 10, 0.0, 1.0, 1.0, 3, dctx.get());

    DT *r1 = nullptr, *r2 = nullptr;
    ewBinaryMat<DT, DT, DT>(BinaryOpCode::ADD, r1, m1, m2,
                            dctx.get()); // single-threaded

    static PipelineHWlocInfo topology{dctx->config.queueSetupScheme};
    auto wrapper = std::make_unique<MTWrapper<DT>>(1, topology, dctx.get());
    DT **outputs[] = {&r2};
    bool isScalar[] = {false, false};
    Structure *inputs[] = {m1, m2};
    int64_t outRows[] = {1234};
    int64_t outCols[] = {10};
    VectorSplit splits[] = {VectorSplit::ROWS, VectorSplit::ROWS};
    VectorCombine combines[] = {VectorCombine::ROWS};

    std::vector<std::function<void(DT ***, Structure **, DCTX(ctx))>> funcs;
    funcs.push_back(std::function<void(DT ***, Structure **, DCTX(ctx))>(
        reinterpret_cast<void (*)(DT ***, Structure **, DCTX(ctx))>(reinterpret_cast<void *>(&funAdd<DT>))));
    wrapper->executeCpuQueues(funcs, outputs, isScalar, inputs, 2, 1, outRows, outCols, splits, combines, dctx.get(),
                              false);

    CHECK(checkEqApprox(r1, r2, 1e-6, dctx.get()));

    DataObjectFactory::destroy(m1);
    DataObjectFactory::destroy(m2);
    DataObjectFactory::destroy(r1);
    DataObjectFactory::destroy(r2);
}

TEMPLATE_PRODUCT_TEST_CASE("Multi-threaded X*Y", TAG_VECTORIZED, (DATA_TYPES),
                           (VALUE_TYPES)) { // NOLINT(cert-err58-cpp)
    using DT = TestType;
    using VT = typename DT::VT;
    auto dctx = setupContextAndLogger();

    DT *m1 = nullptr, *m2 = nullptr;
    randMatrix<DT, VT>(m1, 1234, 10, 0.0, 1.0, 1.0, 7, dctx.get());
    randMatrix<DT, VT>(m2, 1234, 10, 0.0, 1.0, 1.0, 3, dctx.get());

    DT *r1 = nullptr, *r2 = nullptr;
    ewBinaryMat<DT, DT, DT>(BinaryOpCode::MUL, r1, m1, m2,
                            dctx.get()); // single-threaded

    static PipelineHWlocInfo topology{dctx->config.queueSetupScheme};
    auto wrapper = std::make_unique<MTWrapper<DT>>(1, topology, dctx.get());
    DT **outputs[] = {&r2};
    bool isScalar[] = {false, false};
    Structure *inputs[] = {m1, m2};
    int64_t outRows[] = {1234};
    int64_t outCols[] = {10};
    VectorSplit splits[] = {VectorSplit::ROWS, VectorSplit::ROWS};
    VectorCombine combines[] = {VectorCombine::ROWS};

    std::vector<std::function<void(DT ***, Structure **, DCTX(ctx))>> funcs;
    funcs.push_back(std::function<void(DT ***, Structure **, DCTX(ctx))>(
        reinterpret_cast<void (*)(DT ***, Structure **, DCTX(ctx))>(reinterpret_cast<void *>(&funMul<DT>))));
    wrapper->executeCpuQueues(funcs, outputs, isScalar, inputs, 2, 1, outRows, outCols, splits, combines, dctx.get(),
                              false);

    CHECK(checkEqApprox(r1, r2, 1e-6, dctx.get()));

    DataObjectFactory::destroy(m1);
    DataObjectFactory::destroy(m2);
    DataObjectFactory::destroy(r1);
    DataObjectFactory::destroy(r2);
}

TEST_CASE("Vectorized column sortedness slices", TAG_VECTORIZED) {
    using DT = DenseMatrix<int64_t>;
    const auto sortedness = GENERATE(ColSortedness::Ascending, ColSortedness::Descending, ColSortedness::Unknown);
    const int64_t rhs = GENERATE(-4, 42, 44);
    DaphneUserConfig config;
    config.adaptiveAnalyze = true;
    config.use_vectorized_exec = true;
    DaphneContext context(config, KernelDispatchMapping::instance(), Statistics::instance(), PropertyLogger::instance(),
                          StringRefCounter::instance());
    auto lhs = sortedness == ColSortedness::Descending ? genGivenVals<DT>(7, {43, 42, 42, 42, 0, -1, -3})
                                                       : genGivenVals<DT>(7, {-3, -1, 0, 42, 42, 42, 43});
    lhs->colSortedness = {sortedness};
    auto res = DataObjectFactory::create<DT>(7, 1, false);
    DT **outputs[] = {&res};
    Structure *inputs[] = {lhs};
    const bool isScalar[] = {false};
    const int64_t rows[] = {7}, cols[] = {1};
    const VectorSplit splits[] = {VectorSplit::ROWS};
    const VectorCombine combines[] = {VectorCombine::ROWS};
    size_t calls = 0;
    auto function = [&](DT ***results, Structure **args, DaphneContext *ctx) {
        auto input = static_cast<DT *>(args[0]);
        REQUIRE(input->colSortedness.size() == 1);
        CHECK(input->colSortedness[0] == sortedness);
        ewBinaryObjSca<DT, DT, int64_t>(BinaryOpCode::LT, *results[0], input, rhs, ctx);
        DataObjectFactory::destroy(input);
        ++calls;
    };
    CompiledPipelineTaskData<DT> data{{function}, isScalar, inputs, 1,    1,    rows, cols,    splits,
                                      combines,   0,        7,      rows, cols, 0,    &context};
    std::mutex mutex;
    CompiledPipelineTask<DT> task(data, mutex, outputs);
    task.execute(0, 2);
    CHECK(calls == 4);
    for (size_t r = 0; r < 7; ++r)
        CHECK(res->get(r, 0) == (lhs->get(r, 0) < rhs));
    CHECK(lhs->colSortedness[0] == sortedness);
    DataObjectFactory::destroy(lhs, res);
}
