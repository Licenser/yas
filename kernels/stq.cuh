// Products of matrices in STQ with tokens, each scaled, rotated and halved for its matrix. A tile of 16 x 16 weights
// is 128 windows of 16 bits, each two neighbouring weights: a lane's four are what it holds of a tensor-core fragment.
//
// Its waits, starts of dependents and requests to the L2 derive from Aether's `exl3_kernels.cu` and `stq_dense.cu`,
// Basalt's files (the second its #3637 by florian862-art), under the two projects' MIT licences in `third_party/`.

#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

#include "architecture.cuh"
#include "int8.cuh"
#include "sizes.cuh"

// Rows and columns that are rotated together, and those of a tile.
constexpr int STQ_RUN = 128, STQ_SIDE = 16;

// Rows a warp multiplies, two of tiles, and the columns it fetches at once, ahead of those it multiplies.
constexpr int STQ_ROWS = 2 * STQ_SIDE, STQ_CHUNK = 64;

// Two f16 as the register that holds them, the first in its low half.
__device__ __forceinline__ __half2 stq_halves(uint32_t bits) { return *reinterpret_cast<const __half2*>(&bits); }
__device__ __forceinline__ uint32_t stq_bits(__half2 halves) { return *reinterpret_cast<const uint32_t*>(&halves); }

// Multiplies a lane's values of a run by their f16 at `scales`.
__device__ __forceinline__ void stq_scale(float (&values)[NEIGHBOURS], const __half* scales) {
    const uint2 held = *reinterpret_cast<const uint2*>(scales);
    const float2 low = __half22float2(stq_halves(held.x)), high = __half22float2(stq_halves(held.y));
    values[0] *= low.x;
    values[1] *= low.y;
    values[2] *= high.x;
    values[3] *= high.y;
}

// Row `row` of the tokens or of the products, and the f16 that scale its values.
struct StqRow {
    const __half* scales;
    uint32_t row;
};

// A matrix and its tokens, rows `first` to `first + count` of the prepared ones and of the products.
struct StqPiece {
    // Two rows of tiles at a time, column by column, the upper tile before the lower.
    const uint4* tiles;
    uint32_t first, count;
    // 32-bit words of a tile. A window's product with `factor` holds two f16 under the first mask, whose sum is its
    // first weight, and after a turn to the left two under the second mask, whose sum is the other.
    uint32_t words, factor, turn, masks[2];
};

// The piece of pick `pick`, a token's of its own: each run of `count` picks takes from the next `span` matrices of
// `table`, pieces of a token each, or of none where there is no matrix, those that `ids` names.
__device__ __forceinline__ StqPiece stq_picked(const StqPiece* table, const uint32_t* ids, uint32_t pick, int count,
                                               int span) {
    StqPiece piece = table[pick / count * span + ids[pick % count]];
    piece.first = pick;
    return piece;
}

// The f16 that scale the columns of the piece's matrix, before those that scale its rows.
__device__ __forceinline__ const __half* stq_scales(const StqPiece& piece, int rows, int cols) {
    return reinterpret_cast<const __half*>(piece.tiles) + static_cast<size_t>(rows) * cols / 128 * piece.words;
}

// The most words of a tile whose lanes each find their four windows within 32 bits.
constexpr uint32_t STQ_NARROW = 21;

// Puts a thread's scaled and rotated `values`, from column `at` on, into row `row` of `out` as f16. Of each 32 columns
// those that a lane holds of two tiles' fragments lie together: 0, 1, 8, 9, 16, 17, 24, 25, 2 ...
__device__ __forceinline__ void stq_put(__half* out, uint32_t row, int cols, int at, const float (&values)[NEIGHBOURS]) {
    uint32_t* to = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(row) * cols + at / 32 * 32);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int pair = at % 32 / 2 + i;
        to[pair % 4 * 4 + pair / 8 * 2 + pair / 4 % 2] = stq_bits(__floats2half2_rn(values[2 * i], values[2 * i + 1]));
    }
}

// Block (y: 1,024 values), a warp 128 of them: the token `from`, scaled and rotated, into row `row` of `out`.
__device__ __forceinline__ void stq_prepare_row(__half* out, uint32_t row, const float* x, StqRow from, int cols) {
    const int at = (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS, lane = threadIdx.x % 32;
    if (at - lane * NEIGHBOURS >= cols) {
        return;
    }
    float values[NEIGHBOURS];
    load_neighbours(x + static_cast<size_t>(from.row) * cols, cols, at, values);
    stq_scale(values, from.scales + at);
    rotate_run(values, lane);
    stq_put(out, row, cols, at, values);
}

// The rows that the kernels queued before a kernel wrote can be read from here on, and the kernels launched as its
// dependents start.
template <Architecture Arch>
__device__ __forceinline__ void stq_follow() {
    Arch::wait_for_previous();
    Arch::start_dependents();
}

// Block (token of the piece, 1,024 values, piece): the row of `x` that `listed` names for the token's row, or that row
// where null. And the tokens of the picks that have a matrix, `per_row` picks in turn the same one's.
#define STQ_PREPARE(Arch)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
        stq_prepare(__half* out, const float* x, const StqPiece* pieces, const uint32_t* listed, int rows, int cols) { \
        stq_follow<Arch>();                                                                                            \
        const StqPiece piece = pieces[blockIdx.z];                                                                     \
        if (blockIdx.x < piece.count) {                                                                                \
            const uint32_t row = piece.first + blockIdx.x, token = listed != nullptr ? listed[row] : row;              \
            stq_prepare_row(out, row, x, {stq_scales(piece, rows, cols), token}, cols);                                \
        }                                                                                                              \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
        stq_prepare_picked(__half* out, const float* x, const StqPiece* table, const uint32_t* ids, int rows,          \
                           int cols, int per_row, int count, int span) {                                               \
        stq_follow<Arch>();                                                                                            \
        const StqPiece piece = stq_picked(table, ids, blockIdx.x, count, span);                                        \
        if (piece.count > 0) {                                                                                         \
            stq_prepare_row(out, blockIdx.x, x, {stq_scales(piece, rows, cols), blockIdx.x % count / per_row}, cols);  \
        }                                                                                                              \
    }

// A thread's `values` of row `row` of `sums`, `width` wide, from value `at` on: its `parts` parts `stride` floats apart
// added up, rotated, and scaled by `scales`.
__device__ __forceinline__ void stq_summed(float (&values)[NEIGHBOURS], const float* sums, uint32_t row,
                                           const __half* scales, int width, int at, int parts, size_t stride) {
#pragma unroll
    for (int k = 0; k < NEIGHBOURS; ++k) {
        values[k] = 0.0f;
    }
    for (int p = 0; p < parts; ++p) {
        float its[NEIGHBOURS];
        load_neighbours(sums + p * stride + static_cast<size_t>(row) * width, width, at, its);
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            values[k] += its[k];
        }
    }
    rotate_run(values, threadIdx.x % 32);
    stq_scale(values, scales + at);
}

// Block (y: 1,024 values), a warp 128 of them: row `to` of `sums` as stq_summed gives it into the same row of `out`,
// zeros where `to` has no scales.
__device__ __forceinline__ void stq_finish_row(float* out, const float* sums, StqRow to, int width, int parts,
                                               size_t stride) {
    const int at = (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS, lane = threadIdx.x % 32;
    if (at - lane * NEIGHBOURS >= width) {
        return;
    }
    float values[NEIGHBOURS] = {};
    if (to.scales != nullptr) {
        stq_summed(values, sums, to.row, to.scales, width, at, parts, stride);
    }
    *reinterpret_cast<float4*>(out + static_cast<size_t>(to.row) * width + at) =
        make_float4(values[0], values[1], values[2], values[3]);
}

// Block (token of the piece, 1,024 values, piece): into the token's row of `out`. And into a row of `out` for each
// pick, zeros for one that has no matrix.
#define STQ_FINISH(Arch)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256)                                                           \
        stq_finish(float* out, const float* sums, const StqPiece* pieces, int width, int cols, int parts,       \
                   size_t stride) {                                                                             \
        stq_follow<Arch>();                                                                                     \
        const StqPiece piece = pieces[blockIdx.z];                                                              \
        if (blockIdx.x < piece.count) {                                                                         \
            const __half* scales = stq_scales(piece, width, cols) + cols;                                       \
            stq_finish_row(out, sums, {scales, piece.first + blockIdx.x}, width, parts, stride);                \
        }                                                                                                       \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(256)                                                           \
        stq_finish_picked(float* out, const float* sums, const StqPiece* table, const uint32_t* ids, int width, \
                          int cols, int parts, size_t stride, int count, int span) {                            \
        stq_follow<Arch>();                                                                                     \
        const StqPiece piece = stq_picked(table, ids, blockIdx.x, count, span);                                 \
        const __half* scales = piece.count > 0 ? stq_scales(piece, width, cols) + cols : nullptr;               \
        stq_finish_row(out, sums, {scales, blockIdx.x}, width, parts, stride);                                  \
    }

// Some of an expert's tokens, picks `first` to `first + count`, and the f16 that scale the products of its gate and of
// its up, and those of its down: of the columns, then of the rows.
struct StqTurn {
    const __half *gate, *up, *down;
    uint32_t first, count;
};

// Block (pick of the turn, 1,024 values, turn): from the sums of the gates, a row a pick, and of the ups, `picks` rows
// on, the pick's activations times its weight, scaled and rotated for its down, into its row of `out`; `owners` gets
// its turn.
__device__ __forceinline__ void stq_turn_row(__half* out, uint32_t* owners, const float* sums, const StqTurn* turns,
                                             const float* weights, int picks, int hidden, int parts, size_t stride,
                                             float limit) {
    const StqTurn turn = turns[blockIdx.z];
    const int at = (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS, lane = threadIdx.x % 32;
    if (blockIdx.x >= turn.count || at - lane * NEIGHBOURS >= hidden) {
        return;
    }
    const uint32_t pick = turn.first + blockIdx.x;
    if (at == 0) {
        owners[pick] = blockIdx.z;
    }
    float gates[NEIGHBOURS], values[NEIGHBOURS];
    stq_summed(gates, sums, pick, turn.gate, hidden, at, parts, stride);
    stq_summed(values, sums, picks + pick, turn.up, hidden, at, parts, stride);
    gate_neighbours(gates, values, weights[pick], limit);
    stq_scale(values, turn.down + at);
    rotate_run(values, lane);
    stq_put(out, pick, hidden, at, values);
}

// Block (token, 1,024 values): adds to the token's row of `out` its picks' rows of the downs' `sums`, as stq_summed
// gives them, in the order of its `per_token` entries of `order`; one past `picks` ends them.
__device__ __forceinline__ void stq_add_row(float* out, const float* sums, const StqTurn* turns,
                                            const uint32_t* owners, const uint32_t* order, int per_token, int picks,
                                            int width, int hidden, int parts, size_t stride) {
    const int at = (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS, lane = threadIdx.x % 32;
    if (at - lane * NEIGHBOURS >= width) {
        return;
    }
    float4* to = reinterpret_cast<float4*>(out + static_cast<size_t>(blockIdx.x) * width + at);
    float4 total = *to;
    for (int k = 0; k < per_token; ++k) {
        const uint32_t pick = order[static_cast<size_t>(blockIdx.x) * per_token + k];
        if (pick >= static_cast<uint32_t>(picks)) {
            break;
        }
        float values[NEIGHBOURS];
        stq_summed(values, sums, pick, turns[owners[pick]].down + hidden, width, at, parts, stride);
        total = make_float4(__fadd_rn(total.x, values[0]), __fadd_rn(total.y, values[1]),
                            __fadd_rn(total.z, values[2]), __fadd_rn(total.w, values[3]));
    }
    *to = total;
}

// An expert's steps between its products.
#define STQ_EXPERTS(Arch)                                                                                           \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        stq_turn(__half* out, uint32_t* owners, const float* sums, const StqTurn* turns, const float* weights,      \
                 int picks, int hidden, int parts, size_t stride, float limit) {                                    \
        stq_follow<Arch>();                                                                                         \
        stq_turn_row(out, owners, sums, turns, weights, picks, hidden, parts, stride, limit);                       \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(256)                                                               \
        stq_add(float* out, const float* sums, const StqTurn* turns, const uint32_t* owners, const uint32_t* order, \
                int per_token, int picks, int width, int hidden, int parts, size_t stride) {                        \
        stq_follow<Arch>();                                                                                         \
        stq_add_row(out, sums, turns, owners, order, per_token, picks, width, hidden, parts, stride);               \
    }

// Where a lane finds its four windows in a tile: the two words that hold each 4 / SPANS of them, how far down the 32
// bits of those lie, and the factors that move each window to their top.
template <int SPANS>
struct StqLane {
    uint32_t low[SPANS], high[SPANS], down[SPANS], up[4];
    __device__ __forceinline__ StqLane(uint32_t lane, uint32_t words) {
        constexpr int EACH = 4 / SPANS;
        // Bits count from the highest of the first word, before which comes the last; window `j` ends before `end(j)`.
        const auto end = [=](int j) { return (4 * lane + j + 1) * words / 4; };
#pragma unroll
        for (int p = 0; p < SPANS; ++p) {
            // The span starts as its first window does, 16 bits before that ends and up to 16 before the tile.
            const uint32_t start = end(EACH * p) + 16, word = start / 32;
            low[p] = word;
            high[p] = word == 0 ? words - 1 : word - 1;
            down[p] = 32 - start % 32;
            if (word == words) {
                low[p] = 0;
            }
#pragma unroll
            for (int j = 0; j < EACH; ++j) {
                up[EACH * p + j] = 1u << (end(EACH * p + j) - end(EACH * p));
            }
        }
    }
    // Window `j` of its span's bits.
    __device__ __forceinline__ uint32_t window(uint32_t span, int j) const {
        return (j % (4 / SPANS) == 0 ? span : span * up[j]) >> 16;
    }
};

// What the stored weights are times for the tensor cores: as they are, small ones are subnormal.
constexpr float STQ_SCALE = 4096.0f;

// How windows give weights.
struct StqCodebook {
    uint32_t factor, turn, masks[2];
    __device__ __forceinline__ explicit StqCodebook(const StqPiece& piece) {
        factor = piece.factor;
        turn = piece.turn;
        masks[0] = piece.masks[0];
        masks[1] = piece.masks[1];
    }
    // The two f16 whose sum is a window's first weight as it is stored, and those of its second.
    __device__ __forceinline__ void halves(uint32_t window, uint32_t& first, uint32_t& second) const {
        const uint32_t product = window * factor;
        first = product & masks[0];
        second = __funnelshift_l(product, product, turn) & masks[1];
    }
    // The two weights of a window as they are stored, the first in the low half.
    __device__ __forceinline__ __half2 stored(uint32_t window) const {
        uint32_t first, second;
        halves(window, first, second);
        return __hadd2(stq_halves(__byte_perm(first, second, 0x5410)), stq_halves(__byte_perm(first, second, 0x7632)));
    }
    // Those times STQ_SCALE and `scale`.
    __device__ __forceinline__ __half2 weights(uint32_t window, float scale) const {
        return __hmul2(stored(window), __float2half2_rn(STQ_SCALE * scale));
    }
};

// Whether the tensor cores keep subnormal inputs, which PTX leaves open: asked of the card, with 16 of the least f16.
template <Architecture Arch>
__device__ __forceinline__ bool stq_keeps_subnormals() {
    const uint32_t least = 0x00010001u, one = 0x3C003C00u, a[4] = {least, least, least, least};
    float sums[4] = {};
    Arch::mma_f16(sums, a, one, one);
    return __all_sync(0xffffffffu, sums[0] == 0x1p-20f);
}

// Quads of 16 bytes in the 128 bytes that one request brings into the L2.
constexpr int STQ_LINE = 8;

// Asks the L2 for the chunks of `quads` quads that a warp reads from `tiles` on, each `apart` quads and `stride` of
// the `cols` columns after the one before: eight lanes take 128 bytes of a chunk each, and every fourth chunk after it.
template <Architecture Arch>
__device__ __forceinline__ void stq_prefetch(const uint4* tiles, int quads, size_t apart, int cols, int stride,
                                             int lane) {
    const int line = STQ_LINE * (lane % 8);
    if (line < quads) {
        size_t chunk = lane / 8;
        for (int col = lane / 8 * stride; col < cols; col += 4 * stride) {
            Arch::prefetch(tiles + chunk * apart + line);
            chunk += 4;
        }
    }
}

// The tiles of a chunk as `stq_sums` takes them from a matrix in STQ: 64 columns of two rows of tiles, column by
// column.
template <int SPANS>
struct StqTiles {
    // The most of a chunk's 16 bytes that a lane fetches.
    static constexpr int FETCHED = 2;
    using Lane = StqLane<SPANS>;
    using Codebook = StqCodebook;
    // Whether a chunk's tiles lie row by row, not column by column.
    static constexpr bool BY_ROWS = false;
    // Which of a matrix's 16 bytes chunk `at` of its two rows of tiles `two_rows` begins with, for chunks of `quads` of
    // them in rows of `across` chunks, and how many further the next chunk does.
    __device__ __forceinline__ static size_t start(int two_rows, int at, int quads, int across) {
        return (static_cast<size_t>(two_rows) * across + at) * quads;
    }
    __device__ __forceinline__ static int step(int quads) { return quads; }
    // Which of the 16 bytes from a chunk's first on is its `k`-th, where rows have `across` chunks.
    __device__ __forceinline__ static int place(int k, int quads, int across) { return k; }
    // Asks the L2 for the chunks from `tiles` on, those of every `parts`-th 64 of `cols` columns.
    template <Architecture Arch>
    __device__ __forceinline__ static void prefetch(const uint4* tiles, int quads, int across, int parts, int cols,
                                                    int stride, int lane) {
        stq_prefetch<Arch>(tiles, quads, static_cast<size_t>(parts) * quads, cols, stride, lane);
    }
    // Gives `put` the four windows a lane finds `at` in `tile`: columns 2 t and 2 t + 8 of row g, then of row g + 8.
    template <typename Put>
    __device__ __forceinline__ static void windows(const uint32_t* tile, const Lane& at, const Put& put) {
#pragma unroll
        for (int p = 0; p < SPANS; ++p) {
            const uint64_t words = static_cast<uint64_t>(tile[at.high[p]]) << 32 | tile[at.low[p]];
            const uint32_t span = static_cast<uint32_t>(words >> at.down[p]);
#pragma unroll
            for (int j = 4 * p / SPANS; j < 4 * (p + 1) / SPANS; ++j) {
                put(j, at.window(span, j));
            }
        }
    }
    // Gives `put` the pairs of weights of those windows, times `scale`.
    template <typename Put>
    __device__ __forceinline__ static void weights(const uint32_t* tile, const Lane& at, const Codebook& codebook,
                                                   float scale, const Put& put) {
        windows(tile, at, [&](int j, uint32_t window) { put(j, codebook.weights(window, scale)); });
    }
};

// What a lane fetches of a chunk: its part of the `Tiles`, and of the tokens' fragments, of each 32 columns the eight
// values that fill an `Eight`.
// TODO: time the tiles copied straight into shared memory (`Arch::copy_16`) on Ada and Blackwell: up to 10% later on an
// A40, 27% on a 2080 Ti.
template <typename Tiles, int EIGHTS, typename Eight = uint4>
struct StqFetched {
    uint4 tiles[Tiles::FETCHED];
    Eight tokens[EIGHTS][2];
    // The lane's part of the chunk's tiles alone.
    __device__ __forceinline__ void fetch_tiles(const uint4* from, int quads, int across, int lane) {
#pragma unroll
        for (int k = 0; k < Tiles::FETCHED; ++k) {
            if (lane + 32 * k < quads) {
                tiles[k] = from[Tiles::place(lane + 32 * k, quads, across)];
            }
        }
    }
    // Its part of the tokens alone.
    template <typename Value>
    __device__ __forceinline__ void fetch_tokens(const Value* const (&rows)[EIGHTS], int col) {
        static_assert(sizeof(Eight) == 8 * sizeof(Value), "eight values");
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int e = 0; e < EIGHTS; ++e) {
                tokens[e][k] = *reinterpret_cast<const Eight*>(rows[e] + col + 32 * k);
            }
        }
    }
    // The `quads` 16 bytes of the chunk from `from` on, and columns `col` on of the lane's `rows` of tokens.
    template <typename Value>
    __device__ __forceinline__ void fetch(const uint4* from, int quads, int across, const Value* const (&rows)[EIGHTS],
                                          int col, int lane) {
        static_assert(sizeof(Eight) == 8 * sizeof(Value), "eight values");
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (lane + 32 * k < quads) {
                tiles[k] = from[Tiles::place(lane + 32 * k, quads, across)];
            }
#pragma unroll
            for (int e = 0; e < EIGHTS; ++e) {
                tokens[e][k] = *reinterpret_cast<const Eight*>(rows[e] + col + 32 * k);
            }
        }
#pragma unroll
        for (int k = 2; k < Tiles::FETCHED; ++k) {
            if (lane + 32 * k < quads) {
                tiles[k] = from[Tiles::place(lane + 32 * k, quads, across)];
            }
        }
    }
};

// A lane's sums of rows g and g + 8 with two tokens, in f32.
template <Architecture Arch>
struct StqSums {
    static constexpr bool BOUNDED = false;
    float all[4];
    __device__ __forceinline__ void add(const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        Arch::mma_f16(all, a, b0, b1);
    }
    __device__ __forceinline__ void end_chunk() {}
};

// The same with those of each chunk of columns in f16: one beyond its range leaves an infinity or a NaN in `all`.
template <Architecture Arch>
struct StqHalfSums {
    static constexpr bool BOUNDED = true;
    float all[4];
    uint32_t chunk[2];
    __device__ __forceinline__ void add(const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        Arch::mma_f16_in_half(chunk, a, b0, b1);
    }
    __device__ __forceinline__ void end_chunk() {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float2 two = __half22float2(stq_halves(chunk[r]));
            all[2 * r] += two.x;
            all[2 * r + 1] += two.y;
            chunk[r] = 0;
        }
    }
};

// Warp (32 rows, part of the columns, piece): the sums of the rows' stored weights with up to 8 EIGHTS tokens over
// every `parts`-th chunk of columns, a part's `stride` floats after another's; `ahead` in a dependent's launch. Gives
// whether it wrote them: not where one was beyond the range of `Sums`. IN_HALVES has the tensor cores add the halves of
// each weight, by multiplying either with the weight's column.
template <Architecture Arch, typename Tiles, typename Sums, int EIGHTS, bool IN_HALVES>
__device__ __forceinline__ bool stq_sums(const StqPiece& piece, const __half* x, float* out, int rows, int cols,
                                         int parts, size_t stride, bool ahead, uint4* chunk) {
    const int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, part = unit % parts, two_rows = unit / parts;
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const typename Tiles::Lane at(lane, piece.words);
    const typename Tiles::Codebook codebook(piece);
    // The 16 bytes of a chunk's tiles, as many as a tile has halves of words.
    const int count = piece.count, quads = 2 * piece.words, stride_cols = parts * STQ_CHUNK;
    __builtin_assume(__isGlobal(piece.tiles));
    // The row of tokens that this lane holds of each eight.
    const __half* tokens[EIGHTS];
#pragma unroll
    for (int e = 0; e < EIGHTS; ++e) {
        tokens[e] = x + static_cast<size_t>(piece.first + min(8 * e + g, count - 1)) * cols + 8 * t;
    }
    const int across = cols / STQ_CHUNK;
    const uint4* tiles = piece.tiles + Tiles::start(two_rows, part, quads, across);
    Sums acc[2][EIGHTS] = {};
    StqFetched<Tiles, EIGHTS> next;
    // TODO: time letting the dependents start after the columns, as Aether's dense kernels do, on a Blackwell card.
    if constexpr (SIZED<0, 0, 1> == 0) {
        Arch::start_dependents();
    }
    // A warp launched ahead loads its first chunk and asks for the others while the kernel queued before it runs: no kernel
    // writes the weights, and `stq_prepare`, a plain launch that comes first, has waited for their copies.
    next.fetch_tiles(tiles, quads, across, lane);
    // TODO: time the sums without the L2 asked for the chunks on a Blackwell card.
    if (ahead && SIZED<1, 0> != 0) {
        Tiles::template prefetch<Arch>(tiles, quads, across, parts, cols - part * STQ_CHUNK, stride_cols, lane);
    }
    Arch::wait_for_previous();
    next.fetch_tokens(tokens, part * STQ_CHUNK);
#pragma unroll 1
    for (int col = part * STQ_CHUNK; col < cols; col += stride_cols) {
        // The warp has read the chunk before.
        __syncwarp();
#pragma unroll
        for (int k = 0; k < Tiles::FETCHED; ++k) {
            if (lane + 32 * k < quads) {
                chunk[lane + 32 * k] = next.tiles[k];
            }
        }
        __syncwarp();
        uint4 b[EIGHTS][2];
#pragma unroll
        for (int e = 0; e < EIGHTS; ++e) {
            b[e][0] = next.tokens[e][0];
            b[e][1] = next.tokens[e][1];
        }
        tiles += parts * Tiles::step(quads);
        if (col + stride_cols < cols) {
            next.fetch(tiles, quads, across, tokens, col + stride_cols, lane);
        }
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(chunk);
#pragma unroll
        for (int two = 0; two < STQ_CHUNK / STQ_SIDE; ++two) {
#pragma unroll
            for (int second = 0; second < 2; ++second) {
                const int h = Tiles::BY_ROWS ? two / 2 : second, s = Tiles::BY_ROWS ? 2 * (two % 2) + second : two;
                // Columns 2 t and 2 t + 8 of row g, then of row g + 8.
                const auto place = [](int j) { return j / 2 + 2 * (j % 2); };
                uint32_t a[4], others[4];
                if constexpr (IN_HALVES) {
                    Tiles::windows(tile, at, [&](int j, uint32_t window) {
                        codebook.halves(window, a[place(j)], others[place(j)]);
                    });
                } else {
                    Tiles::weights(tile, at, codebook, 1.0f,
                                   [&](int j, __half2 pair) { a[place(j)] = stq_bits(pair); });
                }
#pragma unroll
                for (int e = 0; e < EIGHTS; ++e) {
                    const uint4 its = b[e][s / 2];
                    const uint32_t b0 = s % 2 ? its.z : its.x, b1 = s % 2 ? its.w : its.y;
                    if constexpr (IN_HALVES) {
                        acc[h][e].add(a, __byte_perm(b0, b0, 0x1010), __byte_perm(b1, b1, 0x1010));
                        acc[h][e].add(others, __byte_perm(b0, b0, 0x3232), __byte_perm(b1, b1, 0x3232));
                    } else {
                        acc[h][e].add(a, b0, b1);
                    }
                }
                tile += piece.words;
            }
        }
#pragma unroll
        for (int e = 0; e < EIGHTS; ++e) {
            acc[0][e].end_chunk();
            acc[1][e].end_chunk();
        }
    }
    if constexpr (SIZED<0, 0, 1> != 0) {
        Arch::start_dependents();
    }
    if constexpr (Sums::BOUNDED) {
        float sizes = 0.0f;
#pragma unroll
        for (int i = 0; i < 8 * EIGHTS; ++i) {
            sizes += fabsf(acc[i % 2][i / 8].all[i / 2 % 4]);
        }
        if (!__all_sync(0xffffffffu, isfinite(sizes))) {
            return false;
        }
    }
    constexpr float SCALE = IN_HALVES ? STQ_SCALE : 1.0f;
    float* to = out + part * stride + two_rows * STQ_ROWS + g;
#pragma unroll
    for (int e = 0; e < EIGHTS; ++e) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int token = 8 * e + 2 * t + i;
            if (token < count) {
                float* its = to + static_cast<size_t>(piece.first + token) * rows;
                its[0] = SCALE * acc[0][e].all[i];
                its[8] = SCALE * acc[0][e].all[2 + i];
                its[16] = SCALE * acc[1][e].all[i];
                its[24] = SCALE * acc[1][e].all[2 + i];
            }
        }
    }
    return true;
}

// Which tiles hold those of a matrix in STQ, whatever its rate.
struct Stq {
    // The most of a chunk's 16 bytes.
    static constexpr int QUADS = 64;
    // Whether a weight is the sum of two f16 that its window's product holds.
    static constexpr bool HALVES = true;
    // What `run` gives for the tiles, a value of the type `StqTiles<...>*`.
    template <typename Run>
    __device__ __forceinline__ static auto with_tiles(uint32_t words, const Run& run) {
        return words <= STQ_NARROW ? run(static_cast<StqTiles<1>*>(nullptr)) : run(static_cast<StqTiles<2>*>(nullptr));
    }
};

// The sums of a piece of a matrix in `Format`, and whether it wrote them.
template <Architecture Arch, typename Format, typename Sums, int EIGHTS, bool IN_HALVES = false>
__device__ __forceinline__ bool stq_piece(StqPiece piece, const __half* x, float* out, int rows, int cols, int parts,
                                          size_t stride, bool ahead, uint4* chunk) {
    return Format::with_tiles(piece.words, [&]<typename Tiles>(Tiles*) {
        return stq_sums<Arch, Tiles, Sums, EIGHTS, IN_HALVES>(piece, x, out, rows, cols, parts, stride, ahead, chunk);
    });
}

// Those in f32, with the weights in halves for up to 8 tokens, which leave the tensor cores time for that, on a card that
// keeps small ones.
template <Architecture Arch, typename Format, int EIGHTS>
__device__ __forceinline__ void stq_piece_in_f32(const StqPiece& piece, const __half* x, float* out, int rows, int cols,
                                                 int parts, size_t stride, bool ahead, uint4* chunk) {
    if constexpr (EIGHTS == 1 && Format::HALVES) {
        if (stq_keeps_subnormals<Arch>()) {
            stq_piece<Arch, Format, StqSums<Arch>, EIGHTS, true>(piece, x, out, rows, cols, parts, stride, ahead,
                                                                 chunk);
            return;
        }
    }
    stq_piece<Arch, Format, StqSums<Arch>, EIGHTS>(piece, x, out, rows, cols, parts, stride, ahead, chunk);
}

// The blocks at once on a multiprocessor of a kernel that takes `BLOCKS` in the build that yas runs.
template <int BLOCKS>
constexpr int STQ_BLOCKS = SIZED<BLOCKS, BLOCKS, BLOCKS, BLOCKS / 2>;

// The sums of pieces of up to 8 EIGHTS tokens, whatever the rates of their matrices in `Format`, in blocks of a warp,
// BLOCKS of them at once on a multiprocessor: as many as leave a lane registers for what it fetches ahead.
#define STQ_SUMS(Arch, Format, name, EIGHTS, BLOCKS)                                                              \
    extern "C" __global__ void __launch_bounds__(32, STQ_BLOCKS<BLOCKS>)                                          \
        name(const StqPiece* pieces, const __half* x, float* out, int rows, int cols, int parts, size_t stride,  \
             int ahead) {                                                                                         \
        __shared__ uint4 chunk[Format::QUADS];                                                                    \
        stq_piece_in_f32<Arch, Format, EIGHTS>(pieces[blockIdx.y], x, out, rows, cols, parts, stride, ahead != 0, \
                                               chunk);                                                            \
    }

// The same with sums in f16, and in f32 for the pieces that f16 does not hold those of.
#define STQ_HALF_SUMS(Arch, Format, name, EIGHTS, BLOCKS)                                                         \
    extern "C" __global__ void __launch_bounds__(32, STQ_BLOCKS<BLOCKS>)                                          \
        name(const StqPiece* pieces, const __half* x, float* out, int rows, int cols, int parts, size_t stride,  \
             int ahead) {                                                                                         \
        __shared__ uint4 chunk[Format::QUADS];                                                                    \
        const StqPiece piece = pieces[blockIdx.y];                                                                \
        if (!stq_piece<Arch, Format, StqHalfSums<Arch>, EIGHTS>(piece, x, out, rows, cols, parts, stride,         \
                                                                ahead != 0, chunk)) {                             \
            stq_piece<Arch, Format, StqSums<Arch>, EIGHTS>(piece, x, out, rows, cols, parts, stride, false,       \
                                                           chunk);                                                \
        }                                                                                                         \
    }

// The sums of the picks that have a matrix. A block without one waits too, so that the kernel ends after those
// queued before it.
#define STQ_PICKED_SUMS(Arch, Format, name, BLOCKS)                                                                 \
    extern "C" __global__ void __launch_bounds__(32, STQ_BLOCKS<BLOCKS>)                                            \
        name(const StqPiece* table, const uint32_t* ids, const __half* x, float* out, int rows, int cols, int parts, \
             size_t stride, int count, int span, int ahead) {                                                       \
        __shared__ uint4 chunk[Format::QUADS];                                                                      \
        const StqPiece piece = stq_picked(table, ids, blockIdx.y, count, span);                                     \
        if (piece.count > 0) {                                                                                      \
            stq_piece_in_f32<Arch, Format, 1>(piece, x, out, rows, cols, parts, stride, ahead != 0, chunk);         \
        } else {                                                                                                    \
            Arch::start_dependents();                                                                               \
            Arch::wait_for_previous();                                                                              \
        }                                                                                                           \
    }

// The kernels of an architecture: those around the sums, and the sums for up to 8 and up to 32 tokens a piece, and
// for picks.
// TODO: sums in f16 for up to 8 tokens a piece and for picks too, for yas to time where they are allowed.
#define STQ_KERNELS(Arch)                             \
    STQ_PREPARE(Arch)                                 \
    STQ_FINISH(Arch)                                  \
    STQ_EXPERTS(Arch)                                 \
    STQ_SUMS(Arch, Stq, stq_few, 1, 16)               \
    STQ_SUMS(Arch, Stq, stq_many, 4, 10)              \
    STQ_HALF_SUMS(Arch, Stq, stq_many_in_half, 4, 10) \
    STQ_PICKED_SUMS(Arch, Stq, stq_few_picked, 16)
