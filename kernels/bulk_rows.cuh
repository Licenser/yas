// The products of int8 matrices with a few tokens, their rows copied into shared memory a tile at a time, each by one
// bulk copy, while the block multiplies a tile that came before.
//
// The walk over the tiles derives from Aether's `dec_moe_share.cuh` and `dense_tc_ring.cuh`, which are Basalt's files,
// under the MIT licences in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#pragma once

#include "matrix.cuh"
#include "sizes.cuh"
#include "spread.cuh"

// Threads of a block, and the tiles whose bytes it holds or waits for at once: the crate's `BulkBlock`.
constexpr int BULK_THREADS = SIZED<256, 256, 128>;
constexpr int BULK_STAGES = SIZED<3, 2>;

// Where each tile starts in shared memory is a multiple of this, the crate's `ALIGN`.
constexpr uint32_t BULK_ALIGN = 128;

// The bytes of a tile and where they lie, a multiple of 16 both.
struct BulkTile {
    const uint8_t* from;
    uint32_t bytes;
};

// Takes every `gridDim.x`th of `tiles` tiles of at most `tile_bytes` bytes, from tile `blockIdx.x` on: `tile_at(i)`
// tells where tile `i` lies, and `take(i, staged)` multiplies it from its copy at `staged`.
template <typename Arch, typename TileAt, typename Take>
__device__ __forceinline__ void take_in_bulk(int tiles, uint32_t tile_bytes, const TileAt& tile_at, const Take& take) {
    const uint32_t stage_bytes = (tile_bytes + BULK_ALIGN - 1) & ~(BULK_ALIGN - 1);
    uint64_t* arrived = &shared_at<uint64_t>(BULK_STAGES * stage_bytes);
    const int first = blockIdx.x, step = gridDim.x, mine = first < tiles ? (tiles - 1 - first) / step + 1 : 0;
    const auto staged = [&](int n) { return &shared_at<uint8_t>(n % BULK_STAGES * stage_bytes); };
    const auto copy = [&](int n) {
        const BulkTile tile = tile_at(first + n * step);
        Arch::copy_in_bulk(staged(n), tile.from, tile.bytes, arrived + n % BULK_STAGES);
    };
    Arch::ready_copies(arrived, BULK_STAGES);
#pragma unroll 1
    for (int n = 0; n < min(mine, BULK_STAGES); ++n) {
        copy(n);
    }
#pragma unroll 1
    for (int n = 0; n < mine; ++n) {
        Arch::await_copy(arrived + n % BULK_STAGES, n / BULK_STAGES);
        take(first + n * step, staged(n));
        if (n + BULK_STAGES < mine) {
            __syncthreads();
            copy(n + BULK_STAGES);
        }
    }
}

// The products of the `rows` rows staged at `w` with the first `count` of `tokens`, each into its floats at `to`.
template <typename Levels, int TOKENS>
__device__ __forceinline__ void tile_tokens(const typename Levels::Block* w,
                                            const uint8_t* const (&tokens)[PACKED_TOKENS],
                                            float* const (&to)[PACKED_TOKENS], int rows, int cols, int count,
                                            int lanes) {
    const uint8_t* x[TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        x[t] = tokens[t];
    }
    int row;
    float sums[TOKENS];
    packed_product<Levels>(w, x, rows, cols, 0, count, lanes, row, sums);
    if (threadIdx.x % lanes == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (t < count) {
                to[t][row] = sums[t];
            }
        }
    }
}

// `tile_tokens` for up to FEW_TOKENS tokens, the rows decoded once for each four.
template <typename Levels>
__device__ __forceinline__ void staged_tile(const uint8_t* staged, const uint8_t* const (&tokens)[FEW_TOKENS],
                                            float* const (&to)[FEW_TOKENS], int rows, int cols, int count, int lanes) {
    static_assert(FEW_TOKENS == 2 * PACKED_TOKENS);
    const auto* w = reinterpret_cast<const typename Levels::Block*>(staged);
    __builtin_assume(__isShared(w));
#pragma unroll 1
    for (int first = 0; first < count; first += PACKED_TOKENS) {
        const uint8_t* four[PACKED_TOKENS];
        float* into[PACKED_TOKENS];
#pragma unroll
        for (int t = 0; t < PACKED_TOKENS; ++t) {
            four[t] = first == 0 ? tokens[t] : tokens[PACKED_TOKENS + t];
            into[t] = first == 0 ? to[t] : to[PACKED_TOKENS + t];
        }
        const int left = count - first;
        if (left == 1) {
            tile_tokens<Levels, 1>(w, four, into, rows, cols, 1, lanes);
        } else if (left == 2) {
            tile_tokens<Levels, 2>(w, four, into, rows, cols, 2, lanes);
        } else {
            tile_tokens<Levels, PACKED_TOKENS>(w, four, into, rows, cols, min(left, PACKED_TOKENS), lanes);
        }
    }
}

// The levels that staged rows of `Levels` decode by, which load from shared memory as from global.
template <typename Levels>
struct StagedLevels {
    using Type = typename PackedLevels<Levels, false>::Type;
};
template <>
struct StagedLevels<Q5KLevels> {
    using Type = Q5KPlainLevels;
};

// Bytes of a row of `cols` columns.
template <typename Levels>
__device__ __forceinline__ uint32_t weight_row_bytes(int cols) {
    return cols / Levels::VALUES * static_cast<uint32_t>(sizeof(typename Levels::Block));
}

// Each matrix of `matrices`, whose `first` name each one's first of all `tiles` tiles, with the `tokens` int8 rows from
// `x` on, a matrix's outputs a token after another's; `lanes` threads to a row.
template <typename Arch, typename Levels>
__device__ __forceinline__ void bulk_one_row(const OneRow& matrices, const uint8_t* x, int cols, int tokens, int tiles,
                                             int lanes) {
    const uint32_t tile_rows = blockDim.x / lanes, row_bytes = weight_row_bytes<Levels>(cols);
    const uint32_t tile_bytes = tile_rows * row_bytes;
    const auto rows_of = [&](const OneRowOf& tile) { return min(tile_rows, tile.rows - tile.row * tile_rows); };
    const auto tile_at = [&](int i) {
        const OneRowOf tile = one_row_at(matrices, i, 0);
        return BulkTile{tile.w + static_cast<size_t>(tile.row) * tile_bytes, rows_of(tile) * row_bytes};
    };
    take_in_bulk<Arch>(tiles, tile_bytes, tile_at, [&](int i, const uint8_t* staged) {
        const OneRowOf tile = one_row_at(matrices, i, 0);
        const uint8_t* x_rows[FEW_TOKENS];
        float* to[FEW_TOKENS];
#pragma unroll
        for (int t = 0; t < FEW_TOKENS; ++t) {
            x_rows[t] = x + static_cast<size_t>(t) * int8_row_bytes(cols);
            to[t] = tile.out + static_cast<size_t>(t) * tile.rows + tile.row * tile_rows;
        }
        staged_tile<Levels>(staged, x_rows, to, rows_of(tile), cols, tokens, lanes);
    });
}

// As `picked_products`, the blocks along x sharing out the tiles of the matrix that pick `blockIdx.y` names.
template <typename Arch, typename Levels>
__device__ __forceinline__ void bulk_picked(const typename Levels::Block* const* table, const unsigned* picks,
                                            const uint8_t* x, float* out, int rows, int cols, int x_stride, int per_row,
                                            int count, int span, int lanes) {
    const int m = blockIdx.y, pick = m % count;
    const auto* w = reinterpret_cast<const uint8_t*>(table[m / count * span + picks[pick]]);
    if (w == nullptr) {
        return;
    }
    int same[FEW_TOKENS];
    const int naming = same_picks(picks, count, pick, same);
    if (naming == 0) {
        return;
    }
    const uint8_t* x_rows[FEW_TOKENS];
    float* to[FEW_TOKENS];
#pragma unroll
    for (int t = 0; t < FEW_TOKENS; ++t) {
        x_rows[t] = x + static_cast<size_t>(same[t] / per_row) * x_stride;
        to[t] = out + static_cast<size_t>(m - pick + same[t]) * rows;
    }
    const int tile_rows = blockDim.x / lanes, tiles = (rows + tile_rows - 1) / tile_rows;
    const uint32_t row_bytes = weight_row_bytes<Levels>(cols), tile_bytes = tile_rows * row_bytes;
    const auto rows_of = [&](int i) { return min(tile_rows, rows - i * tile_rows); };
    const auto tile_at = [&](int i) {
        return BulkTile{w + static_cast<size_t>(i) * tile_bytes, rows_of(i) * row_bytes};
    };
    take_in_bulk<Arch>(tiles, tile_bytes, tile_at, [&](int i, const uint8_t* staged) {
        float* into[FEW_TOKENS];
#pragma unroll
        for (int t = 0; t < FEW_TOKENS; ++t) {
            into[t] = to[t] + i * tile_rows;
        }
        staged_tile<Levels>(staged, x_rows, into, rows_of(i), cols, naming, lanes);
    });
}

// TODO: stage the tokens' rows too, as Ampere's spread rows do, a warp's first chunk decoded before, for yas to time.
// TODO: time loads of 8 bytes from a stage for the types whose blocks align to 2, as `WordPairs` has them from the L2: 1.3 to 7% less there (RTX 2080 Ti).
// TODO: matrices with spans of tokens, those of the mixed types, those in STQ and the write to the streams in bulk too.
#define BULK_ROWS(Arch, name, Levels)                                                                            \
    extern "C" __global__ void __launch_bounds__(BULK_THREADS, 1)                                                \
        int8_bulk_one_row_##name(const __grid_constant__ OneRow matrices, const uint8_t* x, int cols,            \
                                 int tokens, int tiles, int lanes) {                                             \
        bulk_one_row<Arch, StagedLevels<Levels>::Type>(matrices, x, cols, tokens, tiles, lanes);                 \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(BULK_THREADS, 1)                                                \
        int8_bulk_picked_##name(const Levels::Block* const* table, const unsigned* picks, const uint8_t* x,      \
                                float* out, int rows, int cols, int x_stride, int per_row, int count, int span,  \
                                int lanes) {                                                                     \
        bulk_picked<Arch, StagedLevels<Levels>::Type>(table, picks, x, out, rows, cols, x_stride, per_row,       \
                                                      count, span, lanes);                                       \
    }
