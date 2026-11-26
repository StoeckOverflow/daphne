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

#pragma once

#include <runtime/local/context/DaphneContext.h>
#include <runtime/local/datastructures/CSRMatrix.h>
#include <runtime/local/datastructures/Column.h>
#include <runtime/local/datastructures/DenseMatrix.h>

#include <util/KMVSketch.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace property_acquisition {

template <class Derived, typename VT> class AccumulatorBase {
  public:
    // multiplicity represents repeated occurrences, including implicit CSR zeros.
    void update(VT value, size_t multiplicity = 1) {
        if (multiplicity)
            static_cast<Derived *>(this)->updateValue(value, multiplicity);
    }

    template <class DT> void storeResult(DT *arg, size_t numElements) const {
        static_cast<const Derived *>(this)->writeResult(arg, numElements);
    }
};

template <typename VT> struct SparsityAccumulator : AccumulatorBase<SparsityAccumulator<VT>, VT> {
    size_t numNonZeros = 0;

    void updateValue(VT value, size_t multiplicity) {
        if (value != VT(0))
            numNonZeros += multiplicity;
    }
    double finalize(size_t numElements) const { return numElements ? double(numNonZeros) / double(numElements) : 0.0; }
    template <class DT> void writeResult(DT *arg, size_t numElements) const { arg->sparsity = finalize(numElements); }
};

template <typename VT> struct BoundsAccumulator : AccumulatorBase<BoundsAccumulator<VT>, VT> {
    bool hasNaN = false;
    std::optional<VT> lowerBound, upperBound;

    void updateValue(VT value, size_t) {
        if constexpr (std::is_floating_point_v<VT>) {
            if (std::isnan(value)) {
                hasNaN = true;
                return;
            }
        }
        lowerBound = lowerBound ? std::min(*lowerBound, value) : value;
        upperBound = upperBound ? std::max(*upperBound, value) : value;
    }

    std::pair<std::optional<double>, std::optional<double>> finalize() const {
        if (hasNaN)
            return {};
        // TODO: Typed endpoints are needed to preserve full-range integer bounds.
        return {lowerBound ? std::optional<double>(static_cast<double>(*lowerBound)) : std::nullopt,
                upperBound ? std::optional<double>(static_cast<double>(*upperBound)) : std::nullopt};
    }
    template <class DT> void writeResult(DT *arg, size_t) const {
        auto [lowerBoundResult, upperBoundResult] = finalize();
        arg->lowerBound = lowerBoundResult;
        arg->upperBound = upperBoundResult;
    }
};

// Consumes a single dense column in row order.
template <typename VT> struct ColSortednessAccumulator : AccumulatorBase<ColSortednessAccumulator<VT>, VT> {
    static_assert(std::is_same_v<VT, int64_t>);
    std::optional<VT> previous;
    bool ascending = true;
    bool descending = true;

    void updateValue(VT value, size_t) {
        if (!ascending && !descending)
            return;
        if (previous) {
            ascending &= *previous <= value;
            descending &= *previous >= value;
        }
        previous = value;
    }
    ColSortedness finalize() const {
        return ascending ? ColSortedness::Ascending : descending ? ColSortedness::Descending : ColSortedness::Unknown;
    }
    void writeResult(DenseMatrix<VT> *arg, size_t) const { arg->colSortedness = {finalize()}; }
};

template <typename VT> struct NumDistinctAccumulator : AccumulatorBase<NumDistinctAccumulator<VT>, VT> {
    bool hasNaN = false;
    std::unordered_set<VT> values;

    void updateValue(VT value, size_t) {
        if constexpr (std::is_floating_point_v<VT>) {
            if (std::isnan(value)) {
                hasNaN = true;
                return;
            }
        }
        values.insert(value);
        if (values.size() > static_cast<size_t>(std::numeric_limits<ssize_t>::max()))
            throw std::overflow_error("analyzeData: distinct count overflows ssize_t");
    }
    ssize_t finalize() const { return hasNaN ? -1 : static_cast<ssize_t>(values.size()); }
    template <class DT> void writeResult(DT *arg, size_t) const {
        arg->numDistinct = finalize();
        arg->numDistinctEstimate.reset();
    }
};

// Select one distinct-count accumulator per acquisition.
// Approximation affects distinct count only. Other accumulators retain their contracts.
template <typename VT> struct ApproxNumDistinctAccumulator : AccumulatorBase<ApproxNumDistinctAccumulator<VT>, VT> {
    static constexpr size_t sketchSize = 64;
    static constexpr int64_t hashSeed = 1234567890;
    KMVSketch<VT> sketch{sketchSize, hashSeed};
    bool hasNaN = false;

    void updateValue(VT value, size_t) {
        if constexpr (std::is_floating_point_v<VT>) {
            if (std::isnan(value)) {
                hasNaN = true;
                return;
            }
        }
        sketch.insert(value);
    }
    template <class DT> void writeResult(DT *arg, size_t numElements) const {
        arg->numDistinct = numElements == 0 ? 0 : -1;
        arg->numDistinctEstimate = hasNaN ? std::nullopt : std::optional<double>(sketch.estimate());
    }
};

template <class... Accumulators> class AccumulatorSet {
    std::tuple<Accumulators...> accumulators;

  public:
    explicit AccumulatorSet(Accumulators... values) : accumulators(std::move(values)...) {}
    template <typename VT> void update(VT value, size_t multiplicity = 1) {
        std::apply([&](auto &...a) { (a.update(value, multiplicity), ...); }, accumulators);
    }
    template <class DT> void storeResults(DT *arg, size_t numElements) const {
        std::apply([&](const auto &...a) { (a.storeResult(arg, numElements), ...); }, accumulators);
    }
};

template <class... Accumulators> AccumulatorSet(Accumulators...) -> AccumulatorSet<Accumulators...>;

} // namespace property_acquisition

// ****************************************************************************
// Struct for partial template specialization
// ****************************************************************************

template <class DT> struct AnalyzeData {
    template <class Accumulators> static void apply(const DT *, Accumulators &, size_t, DCTX(ctx)) = delete;
};

// ----------------------------------------------------------------------------
// Convenience function
// ----------------------------------------------------------------------------

template <class DT, class... Accumulators>
void analyzeData(const DT *arg, property_acquisition::AccumulatorSet<Accumulators...> &state, DCTX(ctx)) {
    using VT = typename DT::VT;
    static_assert(std::is_same_v<VT, float> || std::is_same_v<VT, double> ||
                  (std::is_integral_v<VT> && !std::is_same_v<VT, bool> &&
                   (sizeof(VT) == 1 || sizeof(VT) == 4 || sizeof(VT) == 8)));
    if constexpr (sizeof...(Accumulators) > 0) {
        const size_t numRows = arg->getNumRows(), numCols = arg->getNumCols();
        if (numCols && numRows > std::numeric_limits<size_t>::max() / numCols)
            throw std::overflow_error("analyzeData: element count overflows size_t");
        const size_t numElements = numRows * numCols;
        AnalyzeData<DT>::apply(arg, state, numElements, ctx);
        state.storeResults(const_cast<DT *>(arg), numElements);
    }
}

// ****************************************************************************
// (Partial) template specializations for different data/value types
// ****************************************************************************

// ----------------------------------------------------------------------------
// DenseMatrix
// ----------------------------------------------------------------------------

template <typename VT> struct AnalyzeData<DenseMatrix<VT>> {
    template <class Accumulators>
    static void apply(const DenseMatrix<VT> *arg, Accumulators &state, size_t, DCTX(ctx)) {
        const size_t numRows = arg->getNumRows(), numCols = arg->getNumCols();
        if (numRows == 0 || numCols == 0)
            return;
        const VT *values = arg->getValues();
        const size_t rowSkip = arg->getRowSkip();
        for (size_t rowIdx = 0; rowIdx < numRows; ++rowIdx)
            for (size_t colIdx = 0; colIdx < numCols; ++colIdx)
                state.update(values[rowIdx * rowSkip + colIdx]);
    }
};

// ----------------------------------------------------------------------------
// CSRMatrix
// ----------------------------------------------------------------------------

template <typename VT> struct AnalyzeData<CSRMatrix<VT>> {
    template <class Accumulators>
    static void apply(const CSRMatrix<VT> *arg, Accumulators &state, size_t numElements, DCTX(ctx)) {
        size_t numNonZeros = 0;
        for (size_t rowIdx = 0; rowIdx < arg->getNumRows(); ++rowIdx) {
            const size_t numNonZerosInRow = arg->getNumNonZeros(rowIdx);
            const VT *values = arg->getValues(rowIdx);
            for (size_t colIdx = 0; colIdx < numNonZerosInRow; ++colIdx)
                state.update(values[colIdx]);
            numNonZeros += numNonZerosInRow;
        }
        if (numNonZeros < numElements)
            state.update(VT(0), numElements - numNonZeros);
    }
};

// ----------------------------------------------------------------------------
// Column
// ----------------------------------------------------------------------------

template <typename VT> struct AnalyzeData<Column<VT>> {
    template <class Accumulators> static void apply(const Column<VT> *arg, Accumulators &state, size_t, DCTX(ctx)) {
        const VT *values = arg->getValues();
        for (size_t rowIdx = 0; rowIdx < arg->getNumRows(); ++rowIdx)
            state.update(values[rowIdx]);
    }
};
