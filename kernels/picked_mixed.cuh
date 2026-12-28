// The products of the matrices picked from a table of the types that Strata's files mix, all in one launch.

#pragma once

#include "matrix.cuh"

// Each place's matrix, its address with its type's place in the crate's `MIXED` in the low two bits, 0 for other types;
// and the tokens' int8 rows, rotated and plain.
struct MixedPicks {
    const uint64_t* table;
    const uint8_t* rotated;
    const uint8_t* plain;
};

// As the packed picked kernels, with the decoder of the type of the block's matrix; `ONE` for a single token.
template <bool ONE>
__device__ __forceinline__ void mixed_products(const MixedPicks& from, const unsigned* picks, float* out, int rows,
                                               int cols, int x_stride, int per_row, int count, int span, int lanes) {
    const int m = blockIdx.y, pick = m % count;
    const uint64_t matrix = from.table[m / count * span + picks[pick]];
    int same[FEW_TOKENS];
    const int naming = ONE ? 1 : same_picks(picks, count, pick, same);
    if (matrix == 0 || naming == 0) {
        return;
    }
    float* to = out + static_cast<size_t>(m - pick) * rows;
    const auto multiply = [&]<typename Levels>(const uint8_t* x) {
        const auto* w = reinterpret_cast<const typename Levels::Block*>(matrix & ~uint64_t{3});
        __builtin_assume(__isGlobal(w));
        if constexpr (ONE) {
            const int one[PACKED_TOKENS] = {pick, pick, pick, pick};
            packed_products<Levels, 1>(w, one, 1, x, to, rows, cols, x_stride, per_row, lanes);
        } else {
            shared_products<Levels>(w, same, naming, x, to, rows, cols, x_stride, per_row, lanes);
        }
    };
    const int type = matrix & 3;
    if (type == 0) {
        multiply.template operator()<S2E8PLevels>(from.rotated);
    } else if (type == 1) {
        multiply.template operator()<S3KLevels>(from.rotated);
    } else {
        multiply.template operator()<Mxfp4Levels>(from.plain);
    }
}

#define PICKED_MIXED(tokens, ONE)                                                                                 \
    extern "C" __global__ void __launch_bounds__(PACKED_THREADS, ONE ? 1 : 0)                                     \
        int8_picked_mixed_##tokens(const __grid_constant__ MixedPicks from, const unsigned* picks, float* out,    \
                                   int rows, int cols, int x_stride, int per_row, int count, int span,            \
                                   int lanes) {                                                                   \
        mixed_products<ONE>(from, picks, out, rows, cols, x_stride, per_row, count, span, lanes);                 \
    }

PICKED_MIXED(1, true)
PICKED_MIXED(8, false)
