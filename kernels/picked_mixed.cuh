// The products of the matrices picked from a table of the types that Strata's files mix, all in one launch.

#pragma once

#include "matrix.cuh"

// Where a table holds its matrices of each type by place, null at a place of another type, and null for a type it has
// none of; then the tokens' int8 rows, rotated and plain, null where no type of the table reads them.
struct MixedPicks {
    const BlockS2_E8P* const* s2_e8p;
    const BlockS3_K* const* s3_k;
    const BlockMXFP4* const* mxfp4;
    const uint8_t* rotated;
    const uint8_t* plain;
};

// As the packed picked kernels, each block with the decoder of the type of its pick's matrix; `ONE` for a single token,
// whose picks each name a matrix of their own.
template <bool ONE>
__device__ __forceinline__ void mixed_products(const MixedPicks& from, const unsigned* picks, float* out, int rows,
                                               int cols, int x_stride, int per_row, int count, int span, int lanes) {
    const int m = blockIdx.y, pick = m % count, place = m / count * span + picks[pick];
    int same[FEW_TOKENS];
    const int naming = ONE ? 1 : same_picks(picks, count, pick, same);
    if (naming == 0) {
        return;
    }
    float* to = out + static_cast<size_t>(m - pick) * rows;
    const auto multiplied = [&]<typename Levels>(const typename Levels::Block* const* table, const uint8_t* x) {
        const typename Levels::Block* w = table == nullptr ? nullptr : table[place];
        if (w == nullptr) {
            return false;
        }
        __builtin_assume(__isGlobal(w));
        if constexpr (ONE) {
            const int one[PACKED_TOKENS] = {pick, pick, pick, pick};
            packed_products<Levels, 1>(w, one, 1, x, to, rows, cols, x_stride, per_row, lanes);
        } else {
            shared_products<Levels>(w, same, naming, x, to, rows, cols, x_stride, per_row, lanes);
        }
        return true;
    };
    multiplied.template operator()<S2E8PLevels>(from.s2_e8p, from.rotated) ||
        multiplied.template operator()<S3KLevels>(from.s3_k, from.rotated) ||
        multiplied.template operator()<Mxfp4Levels>(from.mxfp4, from.plain);
}

// Threads of a block of the mixed kernels.
constexpr int MIXED_THREADS = 128;

#define PICKED_MIXED(tokens, ONE)                                                                                 \
    extern "C" __global__ void __launch_bounds__(MIXED_THREADS)                                                   \
        int8_picked_mixed_##tokens(const __grid_constant__ MixedPicks from, const unsigned* picks, float* out,    \
                                   int rows, int cols, int x_stride, int per_row, int count, int span,            \
                                   int lanes) {                                                                   \
        mixed_products<ONE>(from, picks, out, rows, cols, x_stride, per_row, count, span, lanes);                 \
    }

PICKED_MIXED(1, true)
PICKED_MIXED(8, false)
