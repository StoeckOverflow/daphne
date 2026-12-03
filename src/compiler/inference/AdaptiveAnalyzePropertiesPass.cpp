/*
 * Copyright 2025 The DAPHNE Consortium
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

#include <compiler/utils/CompilerUtils.h>
#include <ir/daphneir/Daphne.h>
#include <ir/daphneir/Passes.h>

#include <ir/daphneir/DaphnePropertyUsageOpInterface.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/SCF/IR/SCF.h>

#include <array>

namespace mlir {
#define GEN_PASS_DECL_ADAPTIVEANALYZEPROPERTIES
#define GEN_PASS_DEF_ADAPTIVEANALYZEPROPERTIES
#include "ir/daphneir/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {
enum RequestIndex { Sparsity, Symmetric, Bounds, NumDistinct, ColSortedness, NumRequests };
using Requests = std::array<bool, NumRequests>;
struct AdaptiveAnalyzePropertiesPass : impl::AdaptiveAnalyzePropertiesBase<AdaptiveAnalyzePropertiesPass> {
    AdaptiveAnalyzePropertiesPass() = default;
    const KernelCatalog *catalog = nullptr;
    AdaptiveAnalyzePropertiesPass(const KernelCatalog *catalog, bool vectorized) : catalog(catalog) {
        this->vectorized = vectorized;
    }

    // Remove unsupported requests and return whether any supported request remains.
    static bool filterSupportedRequests(Value input, Requests &requests) {
        Type type = input.getType();
        if (!isa<daphne::MatrixType, daphne::ColumnType>(type))
            return false;
        Type element = CompilerUtils::getValueType(type);
        if (!(element.isF32() || element.isF64() || element.isSignedInteger(8) || element.isUnsignedInteger(8) ||
              element.isSignedInteger(32) || element.isUnsignedInteger(32) || element.isSignedInteger(64) ||
              element.isUnsignedInteger(64)))
            return false;
        if (isa<daphne::ColumnType>(type))
            requests[Sparsity] = requests[Symmetric] = requests[NumDistinct] = false;
        auto matrix = dyn_cast<daphne::MatrixType>(type);
        if (!matrix || matrix.getRepresentation() != daphne::MatrixRepresentation::Dense ||
            !element.isSignedInteger(64) || matrix.getNumCols() != 1)
            requests[ColSortedness] = false;
        return llvm::is_contained(requests, true);
    }

    // Check whether this acquisition requests all needed properties of the same input.
    static bool coversRequests(daphne::AnalyzeDataOp analysis, Value input, const Requests &requests) {
        if (analysis.getArg() != input)
            return false;
        for (unsigned i = 0; i < requests.size(); ++i) {
            if (!requests[i])
                continue;
            auto [known, enabled] = CompilerUtils::isConstant<bool>(analysis.getOperands().drop_front()[i]);
            if (!known || !enabled)
                return false;
        }
        return true;
    }

    // Check the supplied compile-time catalog for a matching runtime acquisition kernel.
    bool hasAcquisitionKernel(Value input) const {
        // Standalone daphne-opt runs validate insertion without checking kernel availability.
        if (!catalog)
            return true;
        auto *context = input.getContext();
        std::vector<Type> args{KernelCatalog::normalizeTypeForKernelLookup(input.getType(), false)};
        args.insert(args.end(), NumRequests, IntegerType::get(context, 1));
        return catalog->findKernel("analyzeData", args, {}).has_value();
    }

    // Find a covering preceding acquisition, stopping at anything other than constants or acquisitions.
    bool hasLocalAcquisition(Operation &consumer, Value input, const Requests &requests) {
        for (Operation *prev = consumer.getPrevNode(); prev; prev = prev->getPrevNode()) {
            if (isa<daphne::ConstantOp, arith::ConstantOp>(prev))
                continue;
            auto analysis = dyn_cast<daphne::AnalyzeDataOp>(prev);
            if (!analysis)
                break;
            if (coversRequests(analysis, input, requests))
                return true;
        }
        return false;
    }

    // Ascending order establishes sortedness on its fresh result at compile time.
    // Only use this producer fact before any intervening operation can expose or mutate it.
    static bool usesSortedOrderResult(Operation &consumer, Value input) {
        auto comparison = dyn_cast<daphne::EwLtOp>(&consumer);
        auto order = input.getDefiningOp<daphne::OrderOp>();
        if (!comparison || !order || comparison.getLhs() != input || !comparison.getRhs().getType().isSignedInteger(64))
            return false;
        for (Value value : {order.getArg(), input, comparison.getRes()}) {
            auto matrix = dyn_cast<daphne::MatrixType>(value.getType());
            if (!matrix || matrix.getRepresentation() != daphne::MatrixRepresentation::Dense ||
                !matrix.getElementType().isSignedInteger(64) || matrix.getNumCols() != 1)
                return false;
        }
        if (order.getColIdxs().size() != 1 || order.getAscs().size() != 1)
            return false;
        auto [knownKey, key] = CompilerUtils::isConstant<size_t>(order.getColIdxs()[0]);
        auto [knownAscending, ascending] = CompilerUtils::isConstant<bool>(order.getAscs()[0]);
        auto [knownIndices, indices] = CompilerUtils::isConstant<bool>(order.getReturnIdxs());
        if (!knownKey || key != 0 || !knownAscending || !ascending || !knownIndices || indices)
            return false;
        Operation *previous = consumer.getPrevNode();
        while (previous && isa<daphne::ConstantOp, arith::ConstantOp>(previous))
            previous = previous->getPrevNode();
        return previous == order.getOperation();
    }

    void processBlock(Block &block) {
        OpBuilder builder(block.getParentOp()->getContext());
        for (Operation &op : llvm::make_early_inc_range(block)) {
            if (isa<daphne::AnalyzeDataOp>(op))
                continue;
            auto interface = dyn_cast<daphne::PropertyUsage>(&op);
            if (interface) {
                llvm::SmallVector<std::pair<Value, Requests>> inputs;
                for (unsigned operandIndex = 0; operandIndex < op.getNumOperands(); ++operandIndex) {
                    llvm::SmallVector<daphne::DataPropertyKind> properties;
                    interface.getUsedProperties(operandIndex, properties);
                    if (properties.empty())
                        continue;
                    Value input = op.getOperand(operandIndex);
                    auto it = llvm::find_if(inputs, [&](const auto &entry) { return entry.first == input; });
                    if (it == inputs.end()) {
                        inputs.emplace_back(input, Requests{});
                        it = std::prev(inputs.end());
                    }
                    for (auto property : properties) {
                        switch (property) {
                        case daphne::DataPropertyKind::ColSortedness:
                            it->second[ColSortedness] = true;
                            break;
                        case daphne::DataPropertyKind::NonzeroCount:
                            it->second[Sparsity] = true;
                            break;
                        case daphne::DataPropertyKind::NumericalSymmetry:
                            it->second[Symmetric] = true;
                            break;
                        case daphne::DataPropertyKind::ValueBounds:
                            it->second[Bounds] = true;
                            break;
                        case daphne::DataPropertyKind::DistinctCount:
                            it->second[NumDistinct] = true;
                            break;
                        }
                    }
                }
                for (auto &[input, requests] : inputs) {
                    if (auto order = dyn_cast<daphne::OrderOp>(op)) {
                        // Sorting establishes the predicate's property without scanning the unsorted input.
                        for (Operation *user : order.getRes().getUsers())
                            if (usesSortedOrderResult(*user, order.getRes()))
                                requests[ColSortedness] = false;
                    }
                    if (usesSortedOrderResult(op, input)) {
                        // This binary-search implementation needs sortedness, not value bounds.
                        requests[ColSortedness] = requests[Bounds] = false;
                    }
                    if (!filterSupportedRequests(input, requests) || !hasAcquisitionKernel(input) ||
                        hasLocalAcquisition(op, input, requests))
                        continue;
                    builder.setInsertionPoint(&op);
                    llvm::SmallVector<Value> flags;
                    for (bool request : requests)
                        flags.push_back(builder.create<daphne::ConstantOp>(op.getLoc(), request));
                    builder.create<daphne::AnalyzeDataOp>(op.getLoc(), input, flags[Sparsity], flags[Symmetric],
                                                          flags[Bounds], flags[NumDistinct], flags[ColSortedness]);
                }
            }

            if (isa<scf::IfOp, scf::ForOp, scf::WhileOp>(op))
                for (Region &region : op.getRegions())
                    for (Block &nested : region)
                        processBlock(nested);
        }
    }

    // Initially admit only a read-only predicate pipeline between order and filtering.
    bool supportsVectorizedAcquisition() {
        auto function = getOperation();
        if (function.getNumArguments() || !function.getBody().hasOneBlock())
            return false;
        llvm::SmallVector<Operation *> operations;
        for (Operation &op : function.getBody().front())
            if (!isa<daphne::ConstantOp, arith::ConstantOp>(op))
                operations.push_back(&op);
        if (operations.size() != 6)
            return false;
        auto read = dyn_cast<daphne::ReadOp>(operations[0]);
        auto order = dyn_cast<daphne::OrderOp>(operations[1]);
        auto comparison = dyn_cast<daphne::EwLtOp>(operations[2]);
        auto filter = dyn_cast<daphne::FilterRowOp>(operations[3]);
        auto write = dyn_cast<daphne::WriteOp>(operations[4]);
        auto ret = dyn_cast<daphne::ReturnOp>(operations[5]);
        if (!read || !order || !comparison || !filter || !write || !ret || ret->getNumOperands())
            return false;
        return order.getArg() == read.getRes() && usesSortedOrderResult(*comparison, order.getRes()) &&
               filter.getSource() == order.getRes() && filter.getSelectedRows() == comparison.getRes() &&
               write.getArg() == filter.getRes();
    }

    void runOnOperation() override {
        if (vectorized && !supportsVectorizedAcquisition()) {
            getOperation().emitError(
                "adaptive vectorized execution currently requires a straight-line "
                "read -> ascending single-column si64 order -> scalar less-than -> filterRow -> write workload");
            signalPassFailure();
            return;
        }
        for (Block &block : getOperation().getBody())
            processBlock(block);
    }
};
} // namespace

std::unique_ptr<Pass> daphne::createAdaptiveAnalyzePropertiesPass(const KernelCatalog *catalog, bool vectorized) {
    return std::make_unique<AdaptiveAnalyzePropertiesPass>(catalog, vectorized);
}
