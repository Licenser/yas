// Products of a matrix with tokens: a warp per row, each lane taking every 32nd column. The kernels every
// architecture runs, and the templates of those on the tensor cores, which each architecture's file instantiates.

#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "architecture.cuh"
#include "half_gemm.cuh"
#include "int8.cuh"
#include "levels.cuh"
#include "sizes.cuh"
#include "warp_rows.cuh"

// The f32 of an IEEE half given as its bits.
__device__ __forceinline__ float from_f16(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// The value of the E4M3 code `k` of four: as an f32's bits a code is 2^-120 times it, subnormal under exponent 0.
__device__ __forceinline__ float e4m3(uint32_t codes, int k) {
    const int32_t top = static_cast<int32_t>(codes << (24 - 8 * k));
    return __uint_as_float(static_cast<uint32_t>(top >> 4) & 0x87F00000) * 0x1p120f;
}

// Whether one of four E4M3 codes stands for no number.
__device__ __forceinline__ bool e4m3_none(uint32_t codes) {
    return ((codes & 0x7F7F7F7F) + 0x01010101) & 0x80808080;
}

// The power of two of an MXFP8 scale, 127 above its own; no number where `none`, as a row's products are with one
// such value.
__device__ __forceinline__ float mxfp8_scale(uint32_t scale, bool none) {
    return __uint_as_float(none ? 0x7FC00000 : max(scale << 23, 0x00400000u));
}

// What a lane loads for four values of a row of MXFP8 from column `col`, a multiple of 4, and the values: their codes
// are one load, as in Aether's `native_mmvq_mx.cu`, Basalt's file, under the MIT licences in `third_party/`.
struct Mxfp8Run {
    using Block = BlockMxfp8;
    static constexpr int PER = 128;
    uint32_t codes, scale;

    __device__ __forceinline__ void load(const BlockMxfp8* row, int col) {
        const BlockMxfp8& block = row[col / 128];
        codes = *reinterpret_cast<const uint32_t*>(block.codes + col % 128);
        scale = block.scales[col % 128 / 32];
    }

    __device__ __forceinline__ void values(float (&run)[4]) const {
        const float all = mxfp8_scale(scale, e4m3_none(codes));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            run[k] = e4m3(codes, k) * all;
        }
    }
};

// The same of a row of HC8.
struct Hc8Run {
    using Block = BlockHc8;
    static constexpr int PER = 64;
    uint32_t levels;
    float scale;

    __device__ __forceinline__ void load(const BlockHc8* row, int col) {
        levels = hc8_levels(row, col);
        scale = hc8_scale(row, col);
    }

    __device__ __forceinline__ void values(float (&run)[4]) const {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            run[k] = hc8_value(levels, k, scale);
        }
    }
};

// Four values of a row of MXFP8 or HC8 from column `col`, a multiple of 4.
template <typename Run>
__device__ __forceinline__ void run_of(const typename Run::Block* row, int col, float (&run)[4]) {
    Run its;
    its.load(row, col);
    its.values(run);
}
__device__ __forceinline__ void mxfp8(const BlockMxfp8* row, int col, float (&run)[4]) {
    run_of<Mxfp8Run>(row, col, run);
}
__device__ __forceinline__ void hc8(const BlockHc8* row, int col, float (&run)[4]) {
    run_of<Hc8Run>(row, col, run);
}

// Tokens a warp multiplies its row with at once, each value decoded once for all of them.
constexpr int TOKENS = 8;

// Adds the products of a run of decoded values with a token's inputs at the same columns to `sum`.
template <int RUN>
__device__ __forceinline__ void accumulate(float& sum, const float (&w)[RUN], const float* inputs) {
    if constexpr (RUN % 4 == 0) {
        // A run starts at a multiple of its length, so its inputs are 16-byte aligned.
        const float4* quads = reinterpret_cast<const float4*>(inputs);
#pragma unroll
        for (int k = 0; k < RUN / 4; ++k) {
            const float4 in = quads[k];
            sum += w[4 * k] * in.x;
            sum += w[4 * k + 1] * in.y;
            sum += w[4 * k + 2] * in.z;
            sum += w[4 * k + 3] * in.w;
        }
    } else {
#pragma unroll
        for (int k = 0; k < RUN; ++k) {
            sum += w[k] * inputs[k];
        }
    }
}

// Writes `N` tokens' products with this warp's row; each lane decodes `RUN` consecutive values at
// a time with `decode(col, w)`. `N` is known when compiling, so the sums stay in registers.
// TODO: load several runs of a row before their sums, as `add_steps` does for floats, timed for each type.
// TODO: multiply several rows a warp for the level types' rows, as `rows_a_warp` does for floats, timed for each type.
template <int N, int RUN, typename Decode>
__device__ __forceinline__ void some_products(Decode decode, int row, const float* x, float* out,
                                              int rows, int cols) {
    const int lane = threadIdx.x % 32;
    float sums[N] = {};
    for (int col = RUN * lane; col < cols; col += 32 * RUN) {
        float w[RUN];
        decode(col, w);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            accumulate<RUN>(sums[t], w, x + static_cast<size_t>(t) * cols + col);
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const float sum = warp_sum(sums[t]);
        if (lane == 0) {
            out[static_cast<size_t>(t) * rows + row] = sum;
        }
    }
}

// Writes `count` tokens' products, `count` from 1 to `N`.
template <int N, int RUN, typename Decode>
__device__ __forceinline__ void counted_products(int count, Decode decode, int row,
                                                 const float* x, float* out, int rows, int cols) {
    if constexpr (N > 1) {
        if (count < N) {
            counted_products<N - 1, RUN>(count, decode, row, x, out, rows, cols);
            return;
        }
    }
    some_products<N, RUN>(decode, row, x, out, rows, cols);
}

// Writes the products of this warp's row with the tokens from `begin` to `end`, `TOKENS` at once, as `products` does.
template <int RUN, typename Decode>
__device__ __forceinline__ void products_between(Decode decode, int row, const float* x, float* out, int rows,
                                                 int cols, int begin, int end) {
    for (int first = begin; first < end; first += TOKENS) {
        counted_products<TOKENS, RUN>(min(TOKENS, end - first), decode, row,
                                      x + static_cast<size_t>(first) * cols,
                                      out + static_cast<size_t>(first) * rows, rows, cols);
    }
}

// Writes each token's product with this warp's row into `out`, a token's outputs after another's;
// `decode(col, w)` decodes the `RUN` values of the row from column `col`, which `cols` holds whole.
// The blocks along the grid's second dimension share the tokens, whole groups of `TOKENS` each, or
// a token each where there are as many blocks as tokens.
template <int RUN, typename Decode>
__device__ void products(Decode decode, int row, const float* x, float* out, int rows, int cols,
                         int tokens) {
    if (static_cast<int>(gridDim.y) == tokens) {
        const size_t t = blockIdx.y;
        some_products<1, RUN>(decode, row, x + t * cols, out + t * rows, rows, cols);
        return;
    }
    const int groups = (tokens + TOKENS - 1) / TOKENS;
    const int share = (groups + gridDim.y - 1) / gridDim.y * TOKENS;
    const int begin = blockIdx.y * share;
    products_between<RUN>(decode, row, x, out, rows, cols, begin, min(tokens, begin + share));
}

// Steps of 32 columns a lane loads at once in a warp of `N` tokens, so that a row waits for its loads once a batch.
// TODO: time the batches on Ada and Blackwell cards: timed with `matrix_bf16_few` on an A40 and a 2080 Ti.
// TODO: time batches of their own for f32: `matrix_f32_few` is up to 8% (A40), 20% (2080 Ti) behind `matrix_f32`.
// TODO: time rows copied ahead to shared memory on Ada and Blackwell: BF16 43 us a pass more on an A40 (Mistral 5 Nano, one token).
template <int N>
constexpr int OWN_BATCH = N == 1 ? 1 : N == 3 ? 12 : N <= 4 ? 16 : N == 5 ? 8 : N <= 7 ? 6 : 2;
template <int N>
constexpr int BATCH = SIZED<OWN_BATCH<N>, N == 1 ? 32 : 2 * OWN_BATCH<N>, N == 1 ? 16 : OWN_BATCH<N> / 2>;
// Tokens of a warp of `N` whose inputs a lane loads before their products, timed with the batches.
template <int N>
constexpr int GROUP = N == 2 || N == 4 ? 2 : N;

// The batch that takes the steps left after whole batches of `steps`: the largest power of two under it.
__host__ __device__ constexpr int rest_of(int steps) {
    int rest = 1;
    while (2 * rest < steps) {
        rest *= 2;
    }
    return rest;
}

// Adds this lane's `STEPS` steps from column `col` to each token's sum, loading `TOGETHER` tokens' inputs at once.
template <int N, int STEPS, int TOGETHER, typename Value>
__device__ __forceinline__ void add_steps(float (&sums)[N], Value value, const float* x, int cols,
                                          int col) {
    float w[STEPS];
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        w[s] = value(col + 32 * s);
    }
#pragma unroll
    for (int first = 0; first < N; first += TOGETHER) {
        float in[TOGETHER][STEPS];
#pragma unroll
        for (int t = first; t < min(first + TOGETHER, N); ++t) {
#pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                in[t - first][s] = x[static_cast<size_t>(t) * cols + col + 32 * s];
            }
        }
#pragma unroll
        for (int t = first; t < min(first + TOGETHER, N); ++t) {
#pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                sums[t] += w[s] * in[t - first][s];
            }
        }
    }
}

// Adds the steps left under twice `STEPS` from `col` on: a batch of `STEPS` where it fits, then of half.
template <int N, int STEPS, typename Value>
__device__ __forceinline__ void add_rest(float (&sums)[N], Value value, const float* x, int cols,
                                         int& col) {
    if (col + 32 * (STEPS - 1) < cols) {
        add_steps<N, STEPS, GROUP<N>>(sums, value, x, cols, col);
        col += 32 * STEPS;
    }
    if constexpr (STEPS > 1) {
        add_rest<N, STEPS / 2>(sums, value, x, cols, col);
    }
}

// Writes the sums of `some_products<N, 1>` for a row of floats `value(col)`, a lane loading `STEPS` steps at once.
template <int N, int STEPS = BATCH<N>, typename Value>
__device__ __forceinline__ void some_float_products(Value value, int row, const float* x, float* out,
                                                    int rows, int cols) {
    if constexpr (STEPS == 1) {
        some_products<N, 1>([=](int col, float (&w)[1]) { w[0] = value(col); }, row, x, out, rows, cols);
    } else {
        const int lane = threadIdx.x % 32;
        float sums[N] = {};
        int col = lane;
        for (; col + 32 * (STEPS - 1) < cols; col += 32 * STEPS) {
            add_steps<N, STEPS, GROUP<N>>(sums, value, x, cols, col);
        }
        add_rest<N, rest_of(STEPS)>(sums, value, x, cols, col);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float sum = warp_sum(sums[t]);
            if (lane == 0) {
                out[static_cast<size_t>(t) * rows + row] = sum;
            }
        }
    }
}

// Writes `count` tokens' products with a row of floats, `count` from 1 to `N`.
template <int N, typename Value>
__device__ __forceinline__ void counted_float_products(int count, Value value, int row,
                                                       const float* x, float* out, int rows,
                                                       int cols) {
    if constexpr (N > 1) {
        if (count < N) {
            counted_float_products<N - 1>(count, value, row, x, out, rows, cols);
            return;
        }
    }
    some_float_products<N>(value, row, x, out, rows, cols);
}

// Tokens each block along the grid's second dimension takes: an even share, a multiple of `group` where it exceeds it.
__device__ __forceinline__ int token_share(int tokens, int group) {
    const int share = (tokens + gridDim.y - 1) / gridDim.y;
    return share > group ? (share + group - 1) / group * group : share;
}

// Tokens a warp multiplies its row of floats with at once.
constexpr int FLOAT_TOKENS = 8;

// Writes the products of this warp's row of floats with its block's share of the tokens, `FLOAT_TOKENS` at once.
template <typename Value>
__device__ void float_products(Value value, int row, const float* x, float* out, int rows, int cols,
                               int tokens) {
    if (static_cast<int>(gridDim.y) == tokens) {
        const size_t t = blockIdx.y;
        some_float_products<1>(value, row, x + t * cols, out + t * rows, rows, cols);
        return;
    }
    const int share = token_share(tokens, FLOAT_TOKENS);
    const int begin = blockIdx.y * share, end = min(tokens, begin + share);
    for (int first = begin; first < end; first += FLOAT_TOKENS) {
        counted_float_products<FLOAT_TOKENS>(min(FLOAT_TOKENS, end - first), value, row,
                                             x + static_cast<size_t>(first) * cols,
                                             out + static_cast<size_t>(first) * rows, rows, cols);
    }
}

// Eight bytes from `at`, which is 2-byte aligned.
__device__ __forceinline__ void eight_bytes(const uint8_t* at, uint8_t (&bytes)[8]) {
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(at);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint16_t pair = pairs[k];
        bytes[2 * k] = pair & 0xFF;
        bytes[2 * k + 1] = pair >> 8;
    }
}

extern "C" __global__ void FOUR_BLOCKS matrix_f32(const float* w, const float* x, float* out, int rows,
                                      int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const float* values = w + static_cast<size_t>(row) * cols;
    products<1>([=](int col, float (&run)[1]) { run[0] = values[col]; }, row, x, out, rows, cols,
                tokens);
}

extern "C" __global__ void FOUR_BLOCKS matrix_f16(const uint16_t* w, const float* x, float* out, int rows,
                                      int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const uint16_t* values = w + static_cast<size_t>(row) * cols;
    products<1>([=](int col, float (&run)[1]) { run[0] = from_f16(values[col]); }, row, x, out,
                rows, cols, tokens);
}

extern "C" __global__ void FOUR_BLOCKS matrix_bf16(const uint16_t* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const uint16_t* values = w + static_cast<size_t>(row) * cols;
    products<1>([=](int col, float (&run)[1]) { run[0] = from_bf16(values[col]); }, row, x, out,
                rows, cols, tokens);
}

// Defines `matrix_name` for blocks of `PER` 8-bit values, of which `name` gives four of a row.
#define BYTES_KERNEL(name, Block, PER)                                                                           \
    extern "C" __global__ void FOUR_BLOCKS matrix_##name(const Block* w, const float* x, float* out, int rows,   \
                                                         int cols, int tokens) {                                 \
        const int row = warp_row();                                                                              \
        if (row >= rows) {                                                                                       \
            return;                                                                                              \
        }                                                                                                        \
        const Block* blocks = w + static_cast<size_t>(row) * (cols / PER);                                       \
        const auto decode = [=](int col, float (&run)[4]) { name(blocks, col, run); };                           \
        products<4>(decode, row, x, out, rows, cols, tokens);                                                    \
    }

BYTES_KERNEL(mxfp8, BlockMxfp8, 128)
BYTES_KERNEL(hc8, BlockHc8, 64)

// TODO: time kernels of their own for 1 to 4 and 5 to 8 tokens: a count's machine code changes with the others'.
// Defines `matrix_name_few`: `matrix_name` for launches of at most `FLOAT_TOKENS` tokens, by `float_products`.
#define FEW_KERNEL(name, Value, from)                                                                            \
    extern "C" __global__ void FOUR_BLOCKS matrix_##name##_few(const Value* w, const float* x, float* out,       \
                                                               int rows, int cols, int tokens) {                 \
        const int row = warp_row();                                                                              \
        if (row >= rows) {                                                                                       \
            return;                                                                                              \
        }                                                                                                        \
        const Value* values = w + static_cast<size_t>(row) * cols;                                               \
        float_products([=](int col) { return from(values[col]); }, row, x, out, rows, cols, tokens);             \
    }

FEW_KERNEL(f32, float, )
FEW_KERNEL(f16, uint16_t, from_f16)
FEW_KERNEL(bf16, uint16_t, from_bf16)

// Columns of its row and token that a lane loads at once in `matrix_<type>_ahead`, before their products.
// TODO: time other counts on Ada and Blackwell cards: timed with BF16 on an A40 and a 2080 Ti.
constexpr int AHEAD = 32;

// Defines `matrix_name_ahead`: `matrix_name_few` for a token a block, a lane loading `AHEAD` steps at once.
#define AHEAD_KERNEL(name, Value, from)                                                                          \
    extern "C" __global__ void FOUR_BLOCKS matrix_##name##_ahead(const Value* w, const float* x, float* out,     \
                                                                 int rows, int cols, int) {                      \
        const int row = warp_row();                                                                              \
        if (row >= rows) {                                                                                       \
            return;                                                                                              \
        }                                                                                                        \
        const Value* values = w + static_cast<size_t>(row) * cols;                                               \
        const size_t t = blockIdx.y;                                                                             \
        some_float_products<1, AHEAD>([=](int col) { return from(values[col]); }, row, x + t * cols,             \
                                      out + t * rows, rows, cols);                                               \
    }

AHEAD_KERNEL(f32, float, )
AHEAD_KERNEL(f16, uint16_t, from_f16)
AHEAD_KERNEL(bf16, uint16_t, from_bf16)

// Defines `matrix_name_few` of BYTES_KERNEL's types: `matrix_name` for few tokens.
#define FEW_BYTES_KERNEL(name, Block, PER)                                                                       \
    extern "C" __global__ void FOUR_BLOCKS matrix_##name##_few(const Block* w, const float* x, float* out,       \
                                                               int rows, int cols, int tokens) {                 \
        const int row = warp_row();                                                                              \
        if (row >= rows) {                                                                                       \
            return;                                                                                              \
        }                                                                                                        \
        const Block* blocks = w + static_cast<size_t>(row) * (cols / PER);                                       \
        const int share = token_share(tokens, TOKENS), begin = blockIdx.y * share;                               \
        const auto decode = [=](int col, float (&run)[4]) { name(blocks, col, run); };                           \
        products_between<4>(decode, row, x, out, rows, cols, begin, min(tokens, begin + share));                 \
    }

FEW_BYTES_KERNEL(mxfp8, BlockMxfp8, 128)
FEW_BYTES_KERNEL(hc8, BlockHc8, 64)

// `RUN` floats from `at`, four aligned to their bytes.
template <int RUN>
__device__ __forceinline__ void inputs_at(const float* at, float (&v)[RUN]) {
    if constexpr (RUN == 4) {
        const float4 a = *reinterpret_cast<const float4*>(at);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    } else {
        static_assert(RUN == 1, "a lane takes one value a step or four");
        v[0] = *at;
    }
}

// Adds this lane's `STEPS` steps of `RUN` columns from `col` for `B` rows and `N` tokens, loaded first; past the end it
// loads the last.
template <int N, int B, int STEPS, int RUN, typename Decode>
__device__ __forceinline__ void add_rows_steps(float (&sums)[N][B], Decode decode, const float* x, int row,
                                               int rows, int cols, int count, int col) {
    float w[B][STEPS][RUN], in[N][STEPS][RUN];
#pragma unroll
    for (int b = 0; b < B; ++b) {
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            decode(min(row + b, rows - 1), col + 32 * RUN * s, w[b][s]);
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            inputs_at(x + static_cast<size_t>(min(t, count - 1)) * cols + col + 32 * RUN * s, in[t][s]);
        }
    }
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
#pragma unroll
        for (int r = 0; r < RUN; ++r) {
#pragma unroll
            for (int t = 0; t < N; ++t) {
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    sums[t][b] += w[b][s][r] * in[t][s][r];
                }
            }
        }
    }
}

// Writes `count` of `N` tokens' products with this warp's `B` rows from `row`: `N * B` a step from `N + B` loads.
template <int N, int B, int STEPS, int RUN, typename Decode>
__device__ __forceinline__ void rows_products(Decode decode, int row, const float* x, float* out, int rows,
                                              int cols, int count) {
    const int lane = threadIdx.x % 32;
    float sums[N][B] = {};
    int col = RUN * lane;
    for (; col + 32 * RUN * (STEPS - 1) < cols; col += 32 * RUN * STEPS) {
        add_rows_steps<N, B, STEPS, RUN>(sums, decode, x, row, rows, cols, count, col);
    }
    for (; col < cols; col += 32 * RUN) {
        add_rows_steps<N, B, 1, RUN>(sums, decode, x, row, rows, cols, count, col);
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float sum = warp_sum(sums[t][b]);
            if (lane == 0 && t < count && row + b < rows) {
                out[static_cast<size_t>(t) * rows + row + b] = sum;
            }
        }
    }
}

// `rows_products` for `count` tokens by the smallest of `N`, `N / 2` and `N / 4` tokens that holds them.
template <int N, int B, int STEPS, int RUN, typename Decode>
__device__ __forceinline__ void counted_rows_products(Decode decode, int row, const float* x, float* out,
                                                      int rows, int cols, int count) {
    if constexpr (N > 2) {
        if (count <= N / 2) {
            counted_rows_products<N / 2, B, STEPS, RUN>(decode, row, x, out, rows, cols, count);
            return;
        }
    }
    rows_products<N, B, STEPS, RUN>(decode, row, x, out, rows, cols, count);
}

// Writes the products of this warp's `B` rows of floats with its block's share of the tokens, `A` tokens at once;
// `decode(row, col, run)` gives the `RUN` values of a row from column `col`, a lane's of a step.
template <int A, int B, int STEPS, int RUN, typename Decode>
__device__ __forceinline__ void rows_a_warp(Decode decode, const float* x, float* out, int rows, int cols,
                                            int tokens) {
    const int row = warp_row() * B;
    if (row >= rows) {
        return;
    }
    const int groups = (tokens + A - 1) / A;
    const int share = (groups + gridDim.y - 1) / gridDim.y * A;
    const int begin = blockIdx.y * share, end = min(tokens, begin + share);
    for (int first = begin; first < end; first += A) {
        counted_rows_products<A, B, STEPS, RUN>(decode, row, x + static_cast<size_t>(first) * cols,
                                                out + static_cast<size_t>(first) * rows, rows, cols,
                                                min(A, end - first));
    }
}

// The `RUN` values a lane takes a step of row `row` of a matrix of f16, of bf16, of MXFP8 and of HC8.
__device__ __forceinline__ void run_f16(const uint16_t* w, int row, int col, int cols, float (&run)[1]) {
    run[0] = from_f16(w[static_cast<size_t>(row) * cols + col]);
}
__device__ __forceinline__ void run_bf16(const uint16_t* w, int row, int col, int cols, float (&run)[1]) {
    run[0] = from_bf16(w[static_cast<size_t>(row) * cols + col]);
}
__device__ __forceinline__ void run_mxfp8(const BlockMxfp8* w, int row, int col, int cols, float (&run)[4]) {
    mxfp8(w + static_cast<size_t>(row) * (cols / 128), col, run);
}
__device__ __forceinline__ void run_hc8(const BlockHc8* w, int row, int col, int cols, float (&run)[4]) {
    hc8(w + static_cast<size_t>(row) * (cols / 64), col, run);
}

// Defines `matrix_name_AxB`: `matrix_name` by warps of `B` rows and `A` tokens, with `PER` blocks a multiprocessor.
#define ROWS_A_WARP(name, Value, RUN, A, B, STEPS, PER)                                                          \
    extern "C" __global__ void __launch_bounds__(THREADS, PER)                                                   \
        matrix_##name##_##A##x##B(const Value* w, const float* x, float* out, int rows, int cols, int tokens) {  \
        const auto decode = [=](int row, int col, float (&run)[RUN]) { run_##name(w, row, col, cols, run); };    \
        rows_a_warp<A, B, SIZED<STEPS, 2 * (STEPS), ((STEPS) + 1) / 2>, RUN>(decode, x, out, rows, cols, tokens); \
    }

// A type's kernels of several rows a warp, a lane loading 8 or 4 of a row's values at once, their loads and blocks as
// timed with BF16 on an A40 and a 2080 Ti.
// TODO: time each form's steps and blocks on Ada and Blackwell cards.
// TODO: time 4 tokens by 4 rows and 8 by 2 a warp, 4 blocks a multiprocessor: faster for 3,072 rows on an A40.
// TODO: time 8 steps a load for 4 tokens by 2 rows on Turing: faster at 3,072 columns, slower at 1,000.
#define ROWS_A_WARP_KERNELS(name, Value, RUN)                                                                    \
    ROWS_A_WARP(name, Value, RUN, 2, 2, 8 / RUN, 4)                                                              \
    ROWS_A_WARP(name, Value, RUN, 4, 2, 4 / RUN, 4)                                                              \
    ROWS_A_WARP(name, Value, RUN, 8, 4, 4 / RUN, 2)

// TODO: time the forms for f32: with BF16's thresholds 3,072 rows of 768 columns lose up to 18% on a 2080 Ti.
ROWS_A_WARP_KERNELS(f16, uint16_t, 1)
ROWS_A_WARP_KERNELS(bf16, uint16_t, 1)
ROWS_A_WARP_KERNELS(mxfp8, BlockMxfp8, 4)
ROWS_A_WARP_KERNELS(hc8, BlockHc8, 4)

// Rows of a block of the tiled kernels, and the columns they take a step.
constexpr int TILE_ROWS = 64, TILE_COLS = 32;

// `N` floats from `at` in shared memory, aligned to their bytes.
template <int N>
__device__ __forceinline__ void floats_at(const float* at, float (&v)[N]) {
    if constexpr (N == 8) {
        const float4 a = reinterpret_cast<const float4*>(at)[0], b = reinterpret_cast<const float4*>(at)[1];
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    } else if constexpr (N == 4) {
        const float4 a = *reinterpret_cast<const float4*>(at);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    } else {
        const float2 a = *reinterpret_cast<const float2*>(at);
        v[0] = a.x, v[1] = a.y;
    }
}

// TODO: time loads 2 steps ahead in tiles of 32 and 64 tokens on Ampere: a router's 256 tokens took 112 us against 127.
// Writes the products of 64 rows with 16 `A` tokens, a block of 256 threads each taking `A` tokens of 4 rows;
// `fetch(row, col)` loads 8 values of a row from a column that is a multiple of 8, `decode(raw, v)` makes them floats.
template <int A, typename Fetch, typename Decode>
__device__ __forceinline__ void tiled_products(Fetch fetch, Decode decode, const float* x, float* out, int rows,
                                               int cols, int tokens) {
    constexpr int TILE_TOKENS = 16 * A, LOADS = A / 2;
    // A step's columns of the tokens and the rows, transposed; the padding spreads the stores' banks.
    __shared__ __align__(16) float xs[TILE_COLS][TILE_TOKENS + 4], ws[TILE_COLS][TILE_ROWS + 4];
    const int first_row = blockIdx.x * TILE_ROWS, first_token = blockIdx.y * TILE_TOKENS;
    const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    const int xc = (tid % 8) * 4, wr = tid / 4, wc = (tid % 4) * 8;
    // A row past the matrix loads its last row, and its products are never written.
    const int row = min(first_row + wr, rows - 1);
    float4 xv[LOADS];
    decltype(fetch(0, 0)) wv;
    // Loads this thread's values of the step at column `k0`, zeros past the columns and the tokens.
    const auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const int t = tid / 8 + 32 * i;
            xv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k0 < cols && first_token + t < tokens) {
                xv[i] = *reinterpret_cast<const float4*>(x + static_cast<size_t>(first_token + t) * cols + k0 + xc);
            }
        }
        wv = {};
        if (k0 < cols) {
            wv = fetch(row, k0 + wc);
        }
    };
    load(0);
    float acc[A][4] = {};
    for (int k0 = 0; k0 < cols; k0 += TILE_COLS) {
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const int t = tid / 8 + 32 * i;
            xs[xc][t] = xv[i].x;
            xs[xc + 1][t] = xv[i].y;
            xs[xc + 2][t] = xv[i].z;
            xs[xc + 3][t] = xv[i].w;
        }
        {
            float v[8];
            decode(wv, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ws[wc + j][wr] = v[j];
            }
        }
        __syncthreads();
        // The next step's loads are issued a step ahead, to arrive while this step multiplies.
        load(k0 + TILE_COLS);
        // A sum of its own for each step keeps each chain of roundings as short as a warp's.
        float part[A][4] = {};
#pragma unroll
        for (int k = 0; k < TILE_COLS; ++k) {
            float a[A];
            floats_at<A>(&xs[k][ty * A], a);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tx * 4]);
            const float w[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < A; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    part[i][j] = fmaf(a[i], w[j], part[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < A; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] += part[i][j];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < A; ++i) {
        const int token = first_token + ty * A + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = first_row + tx * 4 + j;
            if (token < tokens && row < rows) {
                out[static_cast<size_t>(token) * rows + row] = acc[i][j];
            }
        }
    }
}

// Eight values of a row of f32 as loaded.
struct EightFloats {
    float4 a, b;
};

// Eight codes of a row of MXFP8 or levels of one of HC8 as loaded, and their scale.
struct EightCodes {
    uint32_t low, high, scale;
};

// Eight values of row `row` from `col`, a multiple of 8, as loaded: of f32, of f16 or bf16, of MXFP8 and of HC8.
__device__ __forceinline__ EightFloats raw_f32(const float* w, int row, int col, int cols) {
    const float4* at = reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * cols + col);
    return {at[0], at[1]};
}
__device__ __forceinline__ uint4 raw_f16(const uint16_t* w, int row, int col, int cols) {
    return *reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols + col);
}
__device__ __forceinline__ uint4 raw_bf16(const uint16_t* w, int row, int col, int cols) {
    return *reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols + col);
}
__device__ __forceinline__ EightCodes raw_mxfp8(const BlockMxfp8* w, int row, int col, int cols) {
    const BlockMxfp8& block = w[static_cast<size_t>(row) * (cols / 128) + col / 128];
    const uint32_t* codes = reinterpret_cast<const uint32_t*>(block.codes + col % 128);
    return {codes[0], codes[1], block.scales[col % 128 / 32]};
}
__device__ __forceinline__ EightCodes raw_hc8(const BlockHc8* w, int row, int col, int cols) {
    const BlockHc8& block = w[static_cast<size_t>(row) * (cols / 64) + col / 64];
    const uint32_t* levels = reinterpret_cast<const uint32_t*>(block.levels + col % 64);
    return {levels[0], levels[1], block.scales[col % 64 / 32]};
}

// Eight loaded values of a row of f32, of f16, of bf16, of MXFP8 and of HC8, as floats.
__device__ __forceinline__ void tile_f32(const EightFloats& raw, float (&v)[8]) {
    const float4 a = raw.a, b = raw.b;
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
__device__ __forceinline__ void tile_f16(const uint4& q, float (&v)[8]) {
    const uint32_t pairs[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = from_f16(static_cast<uint16_t>(pairs[i]));
        v[2 * i + 1] = from_f16(static_cast<uint16_t>(pairs[i] >> 16));
    }
}
__device__ __forceinline__ void tile_bf16(const uint4& q, float (&v)[8]) {
    const uint32_t pairs[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = __uint_as_float(pairs[i] << 16);
        v[2 * i + 1] = __uint_as_float(pairs[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ void tile_mxfp8(const EightCodes& raw, float (&v)[8]) {
    const float scale = mxfp8_scale(raw.scale, e4m3_none(raw.low) || e4m3_none(raw.high));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = e4m3(raw.low, i) * scale;
        v[i + 4] = e4m3(raw.high, i) * scale;
    }
}

__device__ __forceinline__ void tile_hc8(const EightCodes& raw, float (&v)[8]) {
    const float scale = from_f16(static_cast<uint16_t>(raw.scale));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = hc8_value(raw.low, i, scale);
        v[i + 4] = hc8_value(raw.high, i, scale);
    }
}

// Defines `tiled_name` with `SIZE` after it: the tiled products of a matrix of `Value`s, 16 `A` tokens a tile.
#define TILED(name, SIZE, A, Value)                                                                              \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        tiled_##name##SIZE(const Value* w, const float* x, float* out, int rows, int cols, int tokens) {         \
        const auto fetch = [=](int row, int col) { return raw_##name(w, row, col, cols); };                      \
        const auto decode = [](const auto& raw, float (&v)[8]) { tile_##name(raw, v); };                         \
        tiled_products<A>(fetch, decode, x, out, rows, cols, tokens);                                            \
    }

// The tiled kernels of a type: tiles of 128 tokens, and of 64 and of 32 for launches of few tiles.
#define TILED_KERNELS(name, Value)                                                                               \
    TILED(name, , 8, Value)                                                                                      \
    TILED(name, _64, 4, Value)                                                                                   \
    TILED(name, _32, 2, Value)

TILED_KERNELS(f32, float)
TILED_KERNELS(f16, uint16_t)
TILED_KERNELS(bf16, uint16_t)
TILED_KERNELS(mxfp8, BlockMxfp8)
TILED_KERNELS(hc8, BlockHc8)

extern "C" __global__ void FOUR_BLOCKS matrix_q8_0(const BlockQ8_0* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ8_0* blocks = w + static_cast<size_t>(row) * (cols / 32);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockQ8_0& block = blocks[col / 32];
            uint8_t levels[8];
            eight_bytes(reinterpret_cast<const uint8_t*>(block.qs) + col % 32, levels);
            const float d = __half2float(block.d);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                run[k] = d * static_cast<int8_t>(levels[k]);
            }
        },
        row, x, out, rows, cols, tokens);
}

// The 6-bit scale and min of sub-block `j` of a K-quant super-block.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& scale, int& min) {
    if (j < 4) {
        scale = q[j] & 63;
        min = q[j + 4] & 63;
    } else {
        scale = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Values `v` to `v + 7` of a Q5_K block: sub-blocks pair up, the first taking low nibbles, the
// second high.
__device__ __forceinline__ void q5_k(const BlockQ5_K& block, int v, float (&run)[8]) {
    const int pair = v / 64, high = (v / 32) % 2, l = v % 32;
    uint8_t lows[8], fifths[8];
    eight_bytes(block.qs + 32 * pair + l, lows);
    eight_bytes(block.qh + l, fifths);
    int scale, min;
    scale_min_k4(2 * pair + high, block.scales, scale, min);
    const float d = __half2float(block.d) * scale;
    const float m = __half2float(block.dmin) * min;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int fifth = (fifths[k] >> (2 * pair + high)) & 1;
        const int level = (high ? lows[k] >> 4 : lows[k] & 0xF) + 16 * fifth;
        run[k] = d * level - m;
    }
}

// Bounded to 64 registers, it spills and loses a fifth of its speed on a single token.
extern "C" __global__ void matrix_q5_k(const BlockQ5_K* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ5_K* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>([=](int col, float (&run)[8]) { q5_k(blocks[col / 256], col % 256, run); }, row, x,
                out, rows, cols, tokens);
}

// Values `v` to `v + 7` of a Q2_K block, which share a scale and a minimum.
__device__ __forceinline__ void q2_k(const BlockQ2_K& block, int v, float (&run)[8]) {
    const int quarter = (v % 128) / 32;
    const uint32_t* bytes = reinterpret_cast<const uint32_t*>(block.qs + 32 * (v / 128) + v % 32);
    const float d = __half2float(block.d) * (block.scales[v / 16] & 0xF);
    const float m = __half2float(block.dmin) * (block.scales[v / 16] >> 4);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * static_cast<int>(bytes[k / 4] >> (8 * (k % 4) + 2 * quarter) & 3) - m;
    }
}

extern "C" __global__ void FOUR_BLOCKS matrix_q2_k(const BlockQ2_K* w, const float* x, float* out, int rows,
                                                  int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ2_K* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>([=](int col, float (&run)[8]) { q2_k(blocks[col / 256], col % 256, run); }, row, x,
                out, rows, cols, tokens);
}

// Values `v` to `v + 7` of a Q3_K block, which share a scale.
__device__ __forceinline__ void q3_k(const BlockQ3_K& block, int v, float (&run)[8]) {
    const int sub = v / 16, quarter = (v % 128) / 32;
    uint8_t lows[8], thirds[8];
    eight_bytes(block.qs + 32 * (v / 128) + v % 32, lows);
    eight_bytes(block.hmask + v % 32, thirds);
    const int nibble = block.scales[sub % 8] >> (4 * (sub / 8)) & 0xF;
    const int top = block.scales[8 + sub % 4] >> (2 * (sub / 4)) & 3;
    const float d = __half2float(block.d) * ((nibble | top << 4) - 32);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * ((lows[k] >> (2 * quarter) & 3 | (thirds[k] >> (v / 32) & 1) << 2) - 4);
    }
}

extern "C" __global__ void FOUR_BLOCKS matrix_q3_k(const BlockQ3_K* w, const float* x, float* out, int rows,
                                                  int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ3_K* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>([=](int col, float (&run)[8]) { q3_k(blocks[col / 256], col % 256, run); }, row, x,
                out, rows, cols, tokens);
}

// Values `v` to `v + 7` of a Q4_K block, paired as Q5_K's: 16-aligned blocks make the eight bytes one load.
__device__ __forceinline__ void q4_k(const BlockQ4_K& block, int v, float (&run)[8]) {
    const int pair = v / 64, high = (v / 32) % 2, l = v % 32;
    const uint2 nibbles = *reinterpret_cast<const uint2*>(block.qs + 32 * pair + l);
    int scale, min;
    scale_min_k4(2 * pair + high, block.scales, scale, min);
    const float d = __half2float(block.d) * scale;
    const float m = __half2float(block.dmin) * min;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t word = (k < 4 ? nibbles.x : nibbles.y) >> (8 * (k % 4) + 4 * high);
        run[k] = d * static_cast<int>(word & 0xF) - m;
    }
}

extern "C" __global__ void FOUR_BLOCKS matrix_q4_k(const BlockQ4_K* w, const float* x, float* out, int rows,
                                                  int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ4_K* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>([=](int col, float (&run)[8]) { q4_k(blocks[col / 256], col % 256, run); }, row, x,
                out, rows, cols, tokens);
}

// Values `v` to `v + 7` of a Q6_K block: each half's four quarters share bytes of low and high
// bits, and the eight share a scale.
__device__ __forceinline__ void q6_k(const BlockQ6_K& block, int v, float (&run)[8]) {
    const int half = v / 128, quarter = (v % 128) / 32, l = v % 32;
    uint8_t lows[8], highs[8];
    eight_bytes(block.ql + 64 * half + 32 * (quarter % 2) + l, lows);
    eight_bytes(block.qh + 32 * half + l, highs);
    const float d = __half2float(block.d) * block.scales[8 * half + l / 16 + 2 * quarter];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int high = (highs[k] >> (2 * quarter)) & 3;
        const int level = ((quarter < 2 ? lows[k] & 0xF : lows[k] >> 4) | (high << 4)) - 32;
        run[k] = d * level;
    }
}

extern "C" __global__ void FOUR_BLOCKS matrix_q6_k(const BlockQ6_K* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ6_K* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>([=](int col, float (&run)[8]) { q6_k(blocks[col / 256], col % 256, run); }, row, x,
                out, rows, cols, tokens);
}

// The grids and sign patterns, filled from the host's tables when the host loads the module.
__device__ uint8_t ksigns_iq2xs[128];
__device__ uint64_t iq2xxs_grid[256];
__device__ uint64_t iq2xs_grid[512];
__device__ uint32_t e8p_nibbles[256];
// The IQ types' grids with 4 bits a value: its rank among its grid's values, the lowest 0.
__device__ uint32_t iq2xxs_nibbles[256];
__device__ uint32_t iq2xs_nibbles[512];
__device__ uint32_t iq2s_nibbles[1024];
__device__ uint32_t iq1s_nibbles[2048];
__device__ uint16_t iq3xxs_nibbles[256];
// IQ3_S's grid with 4 bits a value, the values themselves: the first two the low nibbles of the entry's bytes.
__device__ uint16_t iq3s_nibbles[512];
__device__ uint64_t iq1s_grid[2048];

// Eight grid magnitudes times `scale`, each negated where its bit of `signs` is set.
__device__ __forceinline__ void signed_grid(float scale, uint64_t grid, uint8_t signs,
                                            float (&run)[8]) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float magnitude = scale * static_cast<float>((grid >> (8 * k)) & 0xFF);
        run[k] = (signs >> k) & 1 ? -magnitude : magnitude;
    }
}

// 256 values: a scale, then per 32 values four grid indices and a word of signs and sub-scale.
struct BlockIQ2_XXS {
    __half d;
    uint16_t qs[32];
};
static_assert(sizeof(BlockIQ2_XXS) == 66, "an IQ2_XXS block is 66 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_iq2_xxs(const BlockIQ2_XXS* w, const float* x,
                                                      float* out, int rows, int cols,
                                                      int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ2_XXS* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ2_XXS& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const uint16_t* q = block.qs + 4 * sub;
            const uint32_t signs = q[2] | static_cast<uint32_t>(q[3]) << 16;
            const float scale = __half2float(block.d) * (0.5f + (signs >> 28)) * 0.25f;
            const uint8_t index = (q[eighth / 2] >> (8 * (eighth % 2))) & 0xFF;
            signed_grid(scale, iq2xxs_grid[index], ksigns_iq2xs[(signs >> (7 * eighth)) & 127],
                        run);
        },
        row, x, out, rows, cols, tokens);
}

// 256 values: a scale, per 8 a 9-bit grid index and 7 sign bits, per 32 two 4-bit sub-scales.
struct BlockIQ2_XS {
    __half d;
    uint16_t qs[32];
    uint8_t scales[8];
};
static_assert(sizeof(BlockIQ2_XS) == 74, "an IQ2_XS block is 74 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_iq2_xs(const BlockIQ2_XS* w, const float* x,
                                                     float* out, int rows, int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ2_XS* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ2_XS& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const uint8_t scales = block.scales[sub];
            const int nibble = eighth < 2 ? scales & 0xF : scales >> 4;
            const float scale = __half2float(block.d) * (0.5f + nibble) * 0.25f;
            const uint16_t q = block.qs[4 * sub + eighth];
            signed_grid(scale, iq2xs_grid[q & 511], ksigns_iq2xs[q >> 9], run);
        },
        row, x, out, rows, cols, tokens);
}

// 256 values: 11-bit grid indices split over qs and qh; the scales' top nibbles hold the f16 scale.
struct BlockIQ1_M {
    uint8_t qs[32];
    uint8_t qh[16];
    uint16_t scales[4];
};
static_assert(sizeof(BlockIQ1_M) == 56, "an IQ1_M block is 56 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_iq1_m(const BlockIQ1_M* w, const float* x,
                                                    float* out, int rows, int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ1_M* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ1_M& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const uint16_t* sc = block.scales;
            const uint16_t bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) |
                                  ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
            const float d = __half2float(__ushort_as_half(bits));
            const int s = sc[sub / 2] >> (6 * (sub % 2));
            const float scale = d * (2 * ((s >> (3 * (eighth / 2))) & 7) + 1);
            const uint8_t high = block.qh[2 * sub + eighth / 2];
            const int shift = eighth % 2 ? 4 : 8;
            const int index = block.qs[4 * sub + eighth] | ((high << shift) & 0x700);
            const float delta = high & (eighth % 2 ? 0x80 : 0x08) ? -0.125f : 0.125f;
            const uint64_t grid = iq1s_grid[index];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                run[k] = scale * (static_cast<int8_t>((grid >> (8 * k)) & 0xFF) + delta);
            }
        },
        row, x, out, rows, cols, tokens);
}

// 32 values: an E8M0 exponent, then each value's 4-bit code, values `j` and `j + 16` in byte `j`'s nibbles.
struct BlockMXFP4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(BlockMXFP4) == 17, "an MXFP4 block is 17 bytes");

// 128 values: a scale, then per 16 values a UE4M3 one in its units, and per 32 their codes as in an MXFP4 block.
struct BlockNVFP4 {
    float d;
    uint8_t scales[8];
    uint8_t qs[64];
};
static_assert(sizeof(BlockNVFP4) == 76, "an NVFP4 block is 76 bytes");

// The scale of MXFP4's levels, 2^(e - 128), from its E8M0 exponent `e`; subnormal below 2.
__device__ __forceinline__ float e8m0_half(uint32_t e) {
    return __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
}

// MXFP4's level of the 4-bit `code`: twice an E2M1 value, the sign in bit 3.
__device__ __forceinline__ int mxfp4_level(uint32_t code) {
    const int magnitude = static_cast<int>(__byte_perm(0x03020100u, 0x0C080604u, code) & 0xFF);
    return code & 8 ? -magnitude : magnitude;
}

extern "C" __global__ void FOUR_BLOCKS matrix_mxfp4(const BlockMXFP4* w, const float* x, float* out, int rows,
                                                    int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockMXFP4* blocks = w + static_cast<size_t>(row) * (cols / 32);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockMXFP4& block = blocks[col / 32];
            const int v = col % 32, shift = v < 16 ? 0 : 4;
            const float d = e8m0_half(block.e);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                run[k] = d * mxfp4_level((block.qs[v % 16 + k] >> shift) & 0xF);
            }
        },
        row, x, out, rows, cols, tokens);
}

// 32 values: a scale, then each value's 4-bit code, values `j` and `j + 16` in byte `j`'s nibbles.
struct BlockIQ4_NL {
    __half d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18, "an IQ4_NL block is 18 bytes");

// ggml's IQ4_NL levels by code, four to a word.
constexpr uint32_t IQ4_NL_0 = 0xBFAD9881u, IQ4_NL_4 = 0xF6EADDCFu, IQ4_NL_8 = 0x26190D01u, IQ4_NL_12 = 0x71594535u;

// IQ4_NL's level of the 4-bit `code`.
__device__ __forceinline__ int iq4_nl_level(uint32_t code) {
    const uint32_t four = code & 8 ? __byte_perm(IQ4_NL_8, IQ4_NL_12, code) : __byte_perm(IQ4_NL_0, IQ4_NL_4, code);
    return static_cast<int8_t>(four & 0xFF);
}

extern "C" __global__ void FOUR_BLOCKS matrix_iq4_nl(const BlockIQ4_NL* w, const float* x, float* out, int rows,
                                                     int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ4_NL* blocks = w + static_cast<size_t>(row) * (cols / 32);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ4_NL& block = blocks[col / 32];
            const int v = col % 32, shift = v < 16 ? 0 : 4;
            uint8_t codes[8];
            eight_bytes(block.qs + v % 16, codes);
            const float d = __half2float(block.d);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                run[k] = d * iq4_nl_level((codes[k] >> shift) & 0xF);
            }
        },
        row, x, out, rows, cols, tokens);
}

// 256 values: a scale, then per 32 values two bits and a nibble of a scale of theirs, and codes as IQ4_NL's.
struct BlockIQ4_XS {
    __half d;
    uint16_t scales_h;
    uint32_t scales_l;
    uint8_t qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136, "an IQ4_XS block is 136 bytes");

// The scale of the 32 values of sub-block `sub` of an IQ4_XS block, of its two bits in `tops` and nibble in `nibbles`.
__device__ __forceinline__ int iq4_xs_scale(uint32_t tops, uint32_t nibbles, int sub) {
    return static_cast<int>((nibbles >> (4 * sub) & 0xF) | (tops >> (2 * sub) & 3) << 4) - 32;
}

extern "C" __global__ void FOUR_BLOCKS matrix_iq4_xs(const BlockIQ4_XS* w, const float* x, float* out, int rows,
                                                     int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ4_XS* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ4_XS& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, shift = v % 32 < 16 ? 0 : 4;
            const uint2 codes = *reinterpret_cast<const uint2*>(block.qs + 16 * sub + v % 16);
            const float d = __half2float(block.d) * iq4_xs_scale(block.scales_h, block.scales_l, sub);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                run[k] = d * iq4_nl_level((k < 4 ? codes.x : codes.y) >> (8 * (k % 4) + shift) & 0xF);
            }
        },
        row, x, out, rows, cols, tokens);
}

// The products of floats with rows of blocks of `VALUES` values: `name_run` gives eight from value `v` of one on.
#define SMALL_BLOCKS(name, Block, VALUES)                                                                        \
    extern "C" __global__ void FOUR_BLOCKS matrix_##name(const Block* w, const float* x, float* out, int rows,   \
                                                         int cols, int tokens) {                                 \
        const int row = warp_row();                                                                              \
        if (row >= rows) {                                                                                       \
            return;                                                                                              \
        }                                                                                                        \
        const Block* blocks = w + static_cast<size_t>(row) * (cols / VALUES);                                    \
        products<8>([=](int col, float (&run)[8]) { name##_run(blocks[col / VALUES], col % VALUES, run); }, row, \
                    x, out, rows, cols, tokens);                                                                 \
    }

// 32 values: a scale, then each value's 4-bit level, values `j` and `j + 16` in byte `j`'s nibbles.
struct BlockQ4_0 {
    __half d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "a Q4_0 block is 18 bytes");

// 32 values: a scale and a minimum, then levels as Q4_0's.
struct BlockQ4_1 {
    __half d, m;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_1) == 20, "a Q4_1 block is 20 bytes");

// The 4-bit levels of values `v` to `v + 7` of a block that holds them in `qs`.
__device__ __forceinline__ void nibble_run(const uint8_t* qs, int v, int (&levels)[8]) {
    uint8_t codes[8];
    eight_bytes(qs + v % 16, codes);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        levels[k] = codes[k] >> (v < 16 ? 0 : 4) & 0xF;
    }
}

__device__ __forceinline__ void q4_0_run(const BlockQ4_0& block, int v, float (&run)[8]) {
    int levels[8];
    nibble_run(block.qs, v, levels);
    const float d = __half2float(block.d);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * (levels[k] - 8);
    }
}

__device__ __forceinline__ void q4_1_run(const BlockQ4_1& block, int v, float (&run)[8]) {
    int levels[8];
    nibble_run(block.qs, v, levels);
    const float d = __half2float(block.d), m = __half2float(block.m);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * levels[k] + m;
    }
}

SMALL_BLOCKS(q4_0, BlockQ4_0, 32)
SMALL_BLOCKS(q4_1, BlockQ4_1, 32)

// 32 values: a scale, the fifth bits of their levels, value `j`'s bit `j`, then nibbles as Q4_0's.
struct BlockQ5_0 {
    __half d;
    uint16_t qh[2];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_0) == 22, "a Q5_0 block is 22 bytes");

// 32 values: a scale and a minimum, then levels as Q5_0's.
struct BlockQ5_1 {
    __half d, m;
    uint16_t qh[2];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24, "a Q5_1 block is 24 bytes");

// The 5-bit levels of values `v` to `v + 7` of `block`.
template <typename Block>
__device__ __forceinline__ void topped_run(const Block& block, int v, int (&levels)[8]) {
    nibble_run(block.qs, v, levels);
    const int fifths = block.qh[v / 16] >> (v % 16);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        levels[k] |= (fifths >> k & 1) << 4;
    }
}

__device__ __forceinline__ void q5_0_run(const BlockQ5_0& block, int v, float (&run)[8]) {
    int levels[8];
    topped_run(block, v, levels);
    const float d = __half2float(block.d);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * (levels[k] - 16);
    }
}

__device__ __forceinline__ void q5_1_run(const BlockQ5_1& block, int v, float (&run)[8]) {
    int levels[8];
    topped_run(block, v, levels);
    const float d = __half2float(block.d), m = __half2float(block.m);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * levels[k] + m;
    }
}

SMALL_BLOCKS(q5_0, BlockQ5_0, 32)
SMALL_BLOCKS(q5_1, BlockQ5_1, 32)

// 64 values: a scale, then each value's 2-bit level, four in order to a byte.
struct BlockQ2_0 {
    __half d;
    uint16_t qs[8];
};
static_assert(sizeof(BlockQ2_0) == 18, "a Q2_0 block is 18 bytes");

__device__ __forceinline__ void q2_0_run(const BlockQ2_0& block, int v, float (&run)[8]) {
    const int codes = block.qs[v / 8];
    const float d = __half2float(block.d);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * ((codes >> (2 * k) & 3) - 1);
    }
}

SMALL_BLOCKS(q2_0, BlockQ2_0, 64)

// ggml's IQ3_XXS grid, four magnitudes to an entry, filled when the host loads the module.
__device__ uint32_t iq3xxs_grid[256];

// 256 values: a scale, per 32 values eight grid indices, then per 32 a word of signs and sub-scale.
struct BlockIQ3_XXS {
    __half d;
    uint8_t qs[64];
    uint16_t signs[16];
};
static_assert(sizeof(BlockIQ3_XXS) == 98, "an IQ3_XXS block is 98 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_iq3_xxs(const BlockIQ3_XXS* w, const float* x,
                                                      float* out, int rows, int cols,
                                                      int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ3_XXS* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ3_XXS& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const uint32_t signs = block.signs[2 * sub] | static_cast<uint32_t>(block.signs[2 * sub + 1]) << 16;
            const float scale = __half2float(block.d) * (0.5f + (signs >> 28)) * 0.5f;
            const uint8_t* q = block.qs + 8 * sub + 2 * eighth;
            const uint64_t grid = iq3xxs_grid[q[0]] | static_cast<uint64_t>(iq3xxs_grid[q[1]]) << 32;
            signed_grid(scale, grid, ksigns_iq2xs[(signs >> (7 * eighth)) & 127], run);
        },
        row, x, out, rows, cols, tokens);
}

// 256 values: a scale, the low bytes of 11-bit grid indices, and per 32 values a word of their indices'
// top bits, their 3-bit scale and the sign of their shift.
struct BlockIQ1_S {
    __half d;
    uint8_t qs[32];
    uint16_t qh[8];
};
static_assert(sizeof(BlockIQ1_S) == 50, "an IQ1_S block is 50 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_iq1_s(const BlockIQ1_S* w, const float* x,
                                                    float* out, int rows, int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ1_S* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ1_S& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const uint16_t qh = block.qh[sub];
            const float scale = __half2float(block.d) * (2 * ((qh >> 12) & 7) + 1);
            const int index = block.qs[4 * sub + eighth] | (((qh >> (3 * eighth)) & 7) << 8);
            const float delta = qh & 0x8000 ? -0.125f : 0.125f;
            const uint64_t grid = iq1s_grid[index];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                run[k] = scale * (static_cast<int8_t>((grid >> (8 * k)) & 0xFF) + delta);
            }
        },
        row, x, out, rows, cols, tokens);
}

// IQ3_S's grid of four magnitudes an entry, filled from ggml's table when the host loads the module.
__device__ uint32_t iq3s_grid[512];

// 256 values: a scale, per 4 a grid index topped by a bit of `qh`, per value a sign bit, per 32 a 4-bit sub-scale.
struct BlockIQ3_S {
    __half d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
static_assert(sizeof(BlockIQ3_S) == 110, "an IQ3_S block is 110 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_iq3_s(const BlockIQ3_S* w, const float* x, float* out, int rows,
                                                    int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ3_S* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ3_S& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const int nibble = (block.scales[sub / 2] >> (4 * (sub % 2))) & 0xF;
            const float scale = __half2float(block.d) * (2 * nibble + 1);
            const uint32_t high = block.qh[sub] >> (2 * eighth);
            const uint8_t* q = block.qs + 8 * sub + 2 * eighth;
            const uint64_t grid = iq3s_grid[q[0] | (high & 1) << 8] |
                                  static_cast<uint64_t>(iq3s_grid[q[1] | (high & 2) << 7]) << 32;
            signed_grid(scale, grid, block.signs[4 * sub + eighth], run);
        },
        row, x, out, rows, cols, tokens);
}

// 256 values: a scale, per 8 the low byte of a 10-bit grid index and a byte of signs, per 32 the
// indices' top bits and two 4-bit sub-scales.
struct BlockIQ2_S {
    __half d;
    uint8_t qs[32];
    uint8_t signs[32];
    uint8_t qh[8];
    uint8_t scales[8];
};
static_assert(sizeof(BlockIQ2_S) == 82, "an IQ2_S block is 82 bytes");

// IQ2_S's grid, filled from ggml's `iq2s_grid` when the host loads the module.
__device__ uint64_t iq2s_grid[1024];

extern "C" __global__ void FOUR_BLOCKS matrix_iq2_s(const BlockIQ2_S* w, const float* x, float* out, int rows,
                                                    int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ2_S* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ2_S& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const uint8_t scales = block.scales[sub];
            const int nibble = eighth < 2 ? scales & 0xF : scales >> 4;
            const float scale = __half2float(block.d) * (0.5f + nibble) * 0.25f;
            const int index = block.qs[4 * sub + eighth] | ((block.qh[sub] << (8 - 2 * eighth)) & 0x300);
            signed_grid(scale, iq2s_grid[index], block.signs[4 * sub + eighth], run);
        },
        row, x, out, rows, cols, tokens);
}

// Int8 products of a chunk's tokens on the tensor cores, for GPUs of compute capability 8 and later.


// Thread a float: sums the `count` parts of the products, `n` floats apart in `parts`, into `out`, in order.
extern "C" __global__ void sum_parts(const float* __restrict__ parts, float* __restrict__ out, int n, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sum = 0.0f;
        for (int p = 0; p < count; ++p) {
            sum += parts[static_cast<size_t>(p) * n + i];
        }
        out[i] = sum;
    }
}

// Block (token, 1,024 values), a warp 128 of them: rounds the token's row of `cols` floats
// in `x` to int8 levels, each group scaled so its largest magnitude is 127, into its row of `out`,
// with each group's scale and the sum of the values its levels stand for.
extern "C" __global__ void __launch_bounds__(256) round_to_int8(uint8_t* out, const float* x, int cols) {
    const int at = (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS, lane = threadIdx.x % 32;
    const size_t token = blockIdx.x;
    float values[NEIGHBOURS];
    load_neighbours(x + token * cols, cols, at, values);
    round_groups(values, out + token * int8_row_bytes(cols), cols, at, lane);
}

// As `round_to_int8` for the rows rotated, each run of 128 values of its own; `cols` are whole runs.
extern "C" __global__ void __launch_bounds__(256) round_to_int8_rotated(uint8_t* out, const float* x, int cols) {
    const int at = (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS, lane = threadIdx.x % 32;
    const size_t token = blockIdx.x;
    float values[NEIGHBOURS];
    load_neighbours(x + token * cols, cols, at, values);
    rotate_run(values, lane);
    round_groups(values, out + token * int8_row_bytes(cols), cols, at, lane);
}

// Four signs, a bit each, as masks: each bit goes to the top of a byte, which selectors 8 to 11 spread over it.
__device__ __forceinline__ uint32_t sign_masks(uint32_t signs) {
    return pick_bytes(signs * 0x10204080u, 0, 0xBA98);
}

// The four bytes of `grid` negated where those of `masks` are ones.
__device__ __forceinline__ int negated_bytes(uint32_t grid, uint32_t masks) {
    return static_cast<int>(__vsub4(grid ^ masks, masks));
}

// The four bytes of `grid` negated where their bits of `signs` are set.
// TODO: `sign_masks` here for IQ3_XXS: 1 to 8 tokens' packed picks take up to 2% less on an A40, 5% on a 2080 Ti.
__device__ __forceinline__ int signed_bytes(uint32_t grid, uint32_t signs) {
    const uint32_t mask = ((signs * 0x00204081u) & 0x01010101u) * 0xFFu;
    return static_cast<int>(__vsub4(grid ^ mask, mask));
}

// Each decoder gives the 64 levels of a row from column `col`, a multiple of 64, four to an int in
// `q`, with the scale of each `SCALE` of them in `d` and, where the type has them, minimums in `m`:
// value = d * level - m. `ROWS` warps, a row each, make a block of the single-token kernel.

// An IQ2 grid as f16, eight values to an entry, for decoding straight to f16 from shared memory.
template <int ENTRIES>
__device__ void half_grid(const uint64_t* grid, uint4* table) {
    for (int i = threadIdx.x; i < ENTRIES; i += blockDim.x) {
        const uint64_t entry = grid[i];
        uint32_t h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 pair = __floats2half2_rn(static_cast<float>((entry >> (16 * j)) & 0xFF),
                                                   static_cast<float>((entry >> (16 * j + 8)) & 0xFF));
            h[j] = *reinterpret_cast<const uint32_t*>(&pair);
        }
        table[i] = make_uint4(h[0], h[1], h[2], h[3]);
    }
}

// Eight f16 grid values times `k`, exact in f16, negated where `signs`' seven bits or their parity
// say, times `scale`, as four pairs.
__device__ __forceinline__ void signed_halves(uint4 grid, __half2 k, __half2 scale, uint32_t signs, uint32_t* h) {
    signs |= (__popc(signs) & 1) << 7;
    const uint32_t g[4] = {grid.x, grid.y, grid.z, grid.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 product = __hmul2(*reinterpret_cast<const __half2*>(&g[j]), k);
        const uint32_t negated = *reinterpret_cast<const uint32_t*>(&product) ^
                                 (((signs >> (2 * j)) & 1) << 15) ^ (((signs >> (2 * j + 1)) & 1) << 31);
        const __half2 value = __hmul2(*reinterpret_cast<const __half2*>(&negated), scale);
        h[j] = *reinterpret_cast<const uint32_t*>(&value);
    }
}

// Seven sign bits and their parity as the eighth, so that an even number are set: ggml's `ksigns_iq2xs`.
__device__ __forceinline__ uint32_t with_parity(uint32_t signs) { return signs | (__popc(signs) & 1) << 7; }

// `acc` plus the dot product of the levels `x` with four grid bytes, each negated where `signs` has its bit set.
__device__ __forceinline__ int signed_dot(uint32_t grid, uint32_t signs, int x, int acc) {
    const uint32_t ones = (signs * 0x00204081u) & 0x01010101u;
    return __dp4a(static_cast<int>(grid ^ (ones * 0xFFu)), x, __dp4a(static_cast<int>(ones), x, acc));
}

// Eight values of a grid, a byte each.
struct EightValues {
    uint32_t low, high;
};

// The grids' entries as `quant::grids` holds them.
struct WholeGrids {
    __device__ static EightValues halves(uint64_t entry) {
        return {static_cast<uint32_t>(entry), static_cast<uint32_t>(entry >> 32)};
    }
    __device__ static EightValues iq2_xxs(uint32_t entry) { return halves(iq2xxs_grid[entry]); }
    __device__ static EightValues iq2_xs(uint32_t entry) { return halves(iq2xs_grid[entry]); }
    __device__ static EightValues iq2_s(uint32_t entry) { return halves(iq2s_grid[entry]); }
    __device__ static uint32_t iq3_xxs(uint32_t entry) { return iq3xxs_grid[entry]; }
    __device__ static uint32_t iq3_s(uint32_t entry) { return iq3s_grid[entry]; }
    // `sum` and the dot product of an entry of IQ1's grid with the levels `low` and `high`.
    __device__ static int iq1_dot(uint32_t entry, int low, int high, int sum) {
        const uint64_t grid = iq1s_grid[entry];
        return __dp4a(static_cast<int>(grid), low, __dp4a(static_cast<int>(grid >> 32), high, sum));
    }
    // `sum` and what `iq1_dot` gives too much for the levels `low` and `high`.
    __device__ static int iq1_excess(int, int, int sum) { return sum; }
};

// The same entries from 4 bits a value, half the bytes to load.
struct RankedGrids {
    __device__ static EightValues iq2_values(uint32_t ranks) {
        return {pick_bytes(0x002B1908u, 0, ranks), pick_bytes(0x002B1908u, 0, ranks >> 16)};
    }
    __device__ static EightValues iq2_xxs(uint32_t entry) { return iq2_values(iq2xxs_nibbles[entry]); }
    __device__ static EightValues iq2_xs(uint32_t entry) { return iq2_values(iq2xs_nibbles[entry]); }
    __device__ static EightValues iq2_s(uint32_t entry) { return iq2_values(iq2s_nibbles[entry]); }
    __device__ static uint32_t iq3_xxs(uint32_t entry) {
        return pick_bytes(0x1C140C04u, 0x3E342C24u, iq3xxs_nibbles[entry]);
    }
    __device__ static uint32_t iq3_s(uint32_t entry) {
        const uint32_t values = iq3s_nibbles[entry];
        return (values | values << 12) & 0x0F0F0F0Fu;
    }
    __device__ static int iq1_dot(uint32_t entry, int low, int high, int sum) {
        const uint32_t ranks = iq1s_nibbles[entry];
        return __dp4a(static_cast<int>(ranks & 0x0F0F0F0Fu), low,
                      __dp4a(static_cast<int>(ranks >> 4 & 0x0F0F0F0Fu), high, sum));
    }
    // A rank is its value plus one.
    __device__ static int iq1_excess(int low, int high, int sum) {
        return __dp4a(0x01010101, low, __dp4a(0x01010101, high, sum));
    }
};

template <typename Grids>
struct Iq2XxsLevelsBy {
    using Block = BlockIQ2_XXS;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int STAGED = 0;
    // Eight rows a block share one staging of the token.
    static constexpr int ROWS = 8;
    // Decodes straight to f16 from the grid as f16 in shared memory, which `fill` writes.
    using Entry = uint4;
    static constexpr int ENTRIES = 256;
    __device__ static void fill(Entry* table) { half_grid<ENTRIES>(iq2xxs_grid, table); }
    // The 32 values of a row's blocks `bytes` from `col` as f16 pairs: d (2s + 1) / 8 times signed grid values.
    __device__ static void decode_halves(const uint8_t* bytes, int col, const Entry* table, uint32_t (&h)[16]) {
        const Block& block = reinterpret_cast<const Block*>(bytes)[col / 256];
        const uint16_t* words = block.qs + 4 * ((col % 256) / 32);
        const uint32_t indices = words[0] | static_cast<uint32_t>(words[1]) << 16;
        const uint32_t signs = words[2] | static_cast<uint32_t>(words[3]) << 16;
        const __half2 k = __float2half2_rn(0.125f * (2 * (signs >> 28) + 1)), scale = __half2half2(block.d);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            signed_halves(table[(indices >> (8 * l)) & 0xFF], k, scale, (signs >> (7 * l)) & 127, h + 4 * l);
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        const Block& block = blocks[col / 256];
        const float scale = __half2float(block.d) * 0.25f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint16_t* words = block.qs + 4 * ((col % 256) / 32 + i);
            const uint32_t indices = words[0] | static_cast<uint32_t>(words[1]) << 16;
            const uint32_t signs = words[2] | static_cast<uint32_t>(words[3]) << 16;
            d[i] = scale * (0.5f + (signs >> 28));
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t grid = iq2xxs_grid[(indices >> (8 * l)) & 0xFF];
                const uint32_t sign = with_parity((signs >> (7 * l)) & 127);
                q[8 * i + 2 * l] = signed_bytes(static_cast<uint32_t>(grid), sign & 0xF);
                q[8 * i + 2 * l + 1] = signed_bytes(static_cast<uint32_t>(grid >> 32), sign >> 4);
            }
        }
    }
    // The dot products of each 32 levels from `col` with the token's levels `x`, and their scales.
    __device__ static void dots(const Block* blocks, int col, const int (&x)[16], int (&dot)[2], float (&d)[2]) {
        const Block& block = blocks[col / 256];
        const float scale = __half2float(block.d) * 0.25f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint16_t* words = block.qs + 4 * ((col % 256) / 32 + i);
            const uint32_t indices = words[0] | static_cast<uint32_t>(words[1]) << 16;
            const uint32_t signs = words[2] | static_cast<uint32_t>(words[3]) << 16;
            d[i] = scale * (0.5f + (signs >> 28));
            int acc = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const EightValues grid = Grids::iq2_xxs((indices >> (8 * l)) & 0xFF);
                const uint32_t sign = with_parity((signs >> (7 * l)) & 127);
                acc = signed_dot(grid.low, sign & 0xF, x[8 * i + 2 * l], acc);
                acc = signed_dot(grid.high, sign >> 4, x[8 * i + 2 * l + 1], acc);
            }
            dot[i] = acc;
        }
    }
};

using Iq2XxsLevels = Iq2XxsLevelsBy<WholeGrids>;

// As S8_K's, for each eight values their magnitudes' place in the grid, then their signs.
struct BlockS2_E8P {
    __half d;
    uint8_t scales[4];
    uint16_t qs[32];
};
static_assert(sizeof(BlockS2_E8P) == 70, "an S2_E8P block is 70 bytes");

// The entries of S2_E8P's grid from global memory.
struct GlobalNibbles {
    __device__ static uint32_t at(uint32_t entry) { return e8p_nibbles[entry]; }
};

// S2_E8P's levels, its grid's entries by `Nibbles`.
template <typename Nibbles>
struct S2E8PLevelsBy {
    using Block = BlockS2_E8P;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 2;
    // Gives `take` each word's magnitudes with its place among the 16 and the masks of their signs, and their scales.
    template <typename Take>
    __device__ __forceinline__ static void each_word(const Block* blocks, int col, float (&d)[2], const Take& take) {
        const Block& block = blocks[col / 256];
        const int quarter = (col % 256) / 64;
        d[0] = d[1] = quarter_scale(block, quarter, 1.0f / 255.0f);
        uint32_t words[4];
        closing_words(reinterpret_cast<const uint8_t*>(block.qs + 8 * quarter), words);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t code = words[e / 2] >> (16 * (e % 2));
            // The first four magnitudes are the low nibbles of the entry's bytes, the last four the high ones.
            const uint32_t eight = Nibbles::at(code & 0xFF);
            take(2 * e, eight & 0x0F0F0F0Fu, sign_masks(code >> 8 & 0xF));
            take(2 * e + 1, eight >> 4 & 0x0F0F0F0Fu, sign_masks(code >> 12 & 0xF));
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        each_word(blocks, col, d, [&](int k, uint32_t four, uint32_t masks) { q[k] = negated_bytes(four, masks); });
    }
    __device__ static void word_dots(const Block* blocks, int col, const int (&x)[16], int (&dots)[2], float (&d)[2]) {
        // A flipped byte is one less than its negative, which the sum of the masks makes up for.
        int flipped[2] = {}, masked[2] = {};
        each_word(blocks, col, d, [&](int k, uint32_t four, uint32_t masks) {
            flipped[k / 8] = __dp4a(static_cast<int>(four ^ masks), x[k], flipped[k / 8]);
            masked[k / 8] = __dp4a(static_cast<int>(masks), x[k], masked[k / 8]);
        });
        dots[0] = flipped[0] - masked[0];
        dots[1] = flipped[1] - masked[1];
    }
};

// TODO: time the whole grid in `int8_experts_few_*` too: by this one 16 tokens of 4096x768 take 3.0% more on an A40.
// TODO: time it in `int8_spread_s2_e8p` too: by this one a token of 4096x768 takes 6.7% more on an A40.
using S2E8PLevels = S2E8PLevelsBy<GlobalNibbles>;

template <typename Grids>
struct Iq2XsLevelsBy {
    using Block = BlockIQ2_XS;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = false;
    static constexpr int STAGED = 0;
    // Eight rows a block share one staging of the token.
    static constexpr int ROWS = 8;
    // Decodes straight to f16 from the grid as f16 in shared memory, which `fill` writes.
    using Entry = uint4;
    static constexpr int ENTRIES = 512;
    __device__ static void fill(Entry* table) { half_grid<ENTRIES>(iq2xs_grid, table); }
    // The 32 values of a row's blocks `bytes` from `col` as f16 pairs: d (2s + 1) / 8 times signed grid values.
    __device__ static void decode_halves(const uint8_t* bytes, int col, const Entry* table, uint32_t (&h)[16]) {
        const Block& block = reinterpret_cast<const Block*>(bytes)[col / 256];
        const int sub = (col % 256) / 32;
        const uint8_t nibbles = block.scales[sub];
        const __half2 scale = __half2half2(block.d);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int nibble = i < 2 ? nibbles & 0xF : nibbles >> 4;
            const __half2 k = __float2half2_rn(0.125f * (2 * nibble + 1));
            const uint16_t word = block.qs[4 * sub + i];
            signed_halves(table[word & 511], k, scale, word >> 9, h + 4 * i);
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        const Block& block = blocks[col / 256];
        const int sub = (col % 256) / 32;
        const float scale = __half2float(block.d) * 0.25f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint8_t nibbles = block.scales[sub + g / 2];
            d[g] = scale * (0.5f + (g % 2 ? nibbles >> 4 : nibbles & 0xF));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t word = block.qs[4 * sub + i];
            const uint64_t grid = iq2xs_grid[word & 511];
            const uint32_t sign = with_parity(word >> 9);
            q[2 * i] = signed_bytes(static_cast<uint32_t>(grid), sign & 0xF);
            q[2 * i + 1] = signed_bytes(static_cast<uint32_t>(grid >> 32), sign >> 4);
        }
    }
    // The dot products of each 16 levels from `col` with the token's levels `x`, and their scales.
    __device__ static void dots(const Block* blocks, int col, const int (&x)[16], int (&dot)[4], float (&d)[4]) {
        const Block& block = blocks[col / 256];
        const int sub = (col % 256) / 32;
        const float scale = __half2float(block.d) * 0.25f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint8_t nibbles = block.scales[sub + g / 2];
            d[g] = scale * (0.5f + (g % 2 ? nibbles >> 4 : nibbles & 0xF));
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int acc = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = 2 * h + j;
                const uint16_t word = block.qs[4 * sub + i];
                const EightValues grid = Grids::iq2_xs(word & 511);
                const uint32_t sign = with_parity(word >> 9);
                acc = signed_dot(grid.low, sign & 0xF, x[2 * i], acc);
                acc = signed_dot(grid.high, sign >> 4, x[2 * i + 1], acc);
            }
            dot[h] = acc;
        }
    }
};

using Iq2XsLevels = Iq2XsLevelsBy<WholeGrids>;

// Four grid values of -1, 0 or 1 times 8, plus `delta`, as bytes.
__device__ __forceinline__ int eightfold(uint32_t grid, int delta) {
    uint32_t bytes = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int level = 8 * static_cast<int8_t>((grid >> (8 * k)) & 0xFF) + delta;
        bytes |= static_cast<uint32_t>(level & 0xFF) << (8 * k);
    }
    return static_cast<int>(bytes);
}

// IQ1_M's levels are eight times the grid value plus its delta's sign, so they stay integers.
template <typename Grids>
struct Iq1MLevelsBy {
    using Block = BlockIQ1_M;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = false;
    // Bytes of a row that a step of 64 columns reads: its whole block.
    static constexpr int STAGED = 56;
    // Eight rows a block share one staging of the token.
    static constexpr int ROWS = 8;
    __device__ static int staged_from(int col, int chunk) { return col / 256 * 56 + 8 * chunk; }
    // Decodes straight to f16 from a grid of two-bit codes in shared memory, which `fill` writes.
    using Entry = uint16_t;
    static constexpr int ENTRIES = 2048;
    __device__ static void fill(Entry* codes) {
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
            const uint64_t grid = iq1s_grid[i];
            uint32_t code = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                code |= ((static_cast<uint32_t>(grid >> (8 * k)) + 1) & 3) << (2 * k);
            }
            codes[i] = static_cast<uint16_t>(code);
        }
    }
    // The 32 values from `col` of a staged block as f16 pairs: its scale times (2s + 1)(grid ± 1/8),
    // the second factor exact in f16 so that the value rounds once.
    __device__ static void decode_halves(const uint8_t* bytes, int col, const uint16_t* codes, uint32_t (&h)[16]) {
        const int sub = (col % 256) / 32;
        const uint32_t indices = *reinterpret_cast<const uint32_t*>(bytes + 4 * sub);
        const uint32_t qh = *reinterpret_cast<const uint16_t*>(bytes + 32 + 2 * sub);
        const uint2 sc = *reinterpret_cast<const uint2*>(bytes + 48);
        const uint32_t bits = (sc.x >> 12 & 0x000F) | (sc.x >> 24 & 0x00F0) | (sc.y >> 4 & 0x0F00) | (sc.y >> 16 & 0xF000);
        const __half2 scale = __half2half2(__ushort_as_half(static_cast<uint16_t>(bits)));
        const int s = ((sub / 2 < 2 ? sc.x : sc.y) >> (16 * ((sub / 2) % 2))) >> (6 * (sub % 2));
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float k = static_cast<float>(2 * ((s >> (3 * (e / 2))) & 7) + 1);
            const uint32_t high = qh >> (8 * (e / 2));
            const int index = (indices >> (8 * e) & 0xFF) | ((high << (e % 2 ? 4 : 8)) & 0x700);
            const float delta = high & (e % 2 ? 0x80 : 0x08) ? -0.125f : 0.125f;
            const __half2 k2 = __float2half2_rn(k), kd2 = __float2half2_rn(k * delta);
            const uint32_t code = codes[index];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = code >> (4 * j);
                // The f16 high bytes of -1, 0 and 1 for codes 0, 1 and 2, under zero low bytes.
                const uint32_t grid = __byte_perm(0x003C00BCu, 0, ((c << 4) & 0x30) | ((c << 10) & 0x3000) | 0x0101);
                const __half2 value = __hmul2(__hfma2(*reinterpret_cast<const __half2*>(&grid), k2, kd2), scale);
                h[4 * e + j] = *reinterpret_cast<const uint32_t*>(&value);
            }
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        // A block's bytes, 8-aligned as rows are whole blocks: this half's qs, its qh and the scales, a load each.
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(blocks + col / 256);
        const int first = (col % 256) / 32;
        const uint2 qs = *reinterpret_cast<const uint2*>(bytes + 4 * first);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(bytes + 32 + 2 * first);
        const uint2 sc = *reinterpret_cast<const uint2*>(bytes + 48);
        const uint32_t bits = (sc.x >> 12 & 0x000F) | (sc.x >> 24 & 0x00F0) | (sc.y >> 4 & 0x0F00) | (sc.y >> 16 & 0xF000);
        const float scale = __half2float(__ushort_as_half(static_cast<uint16_t>(bits))) * 0.125f;
        const uint32_t word = (first / 2 < 2 ? sc.x : sc.y) >> (16 * ((first / 2) % 2));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int s = word >> (6 * i);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                d[2 * i + h] = scale * (2 * ((s >> (3 * h)) & 7) + 1);
            }
            const uint32_t indices = i == 0 ? qs.x : qs.y;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t high = qh >> (8 * (2 * i + e / 2));
                const int index = (indices >> (8 * e) & 0xFF) | ((high << (e % 2 ? 4 : 8)) & 0x700);
                const int delta = high & (e % 2 ? 0x80 : 0x08) ? -1 : 1;
                const uint64_t grid = iq1s_grid[index];
                q[8 * i + 2 * e] = eightfold(static_cast<uint32_t>(grid), delta);
                q[8 * i + 2 * e + 1] = eightfold(static_cast<uint32_t>(grid >> 32), delta);
            }
        }
    }
    // The dot products of each 16 levels from `col` with the token's levels `x`, and their scales: 8 dot(g, x) ± sum(x).
    __device__ static void dots(const Block* blocks, int col, const int (&x)[16], int (&dot)[4], float (&d)[4]) {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(blocks + col / 256);
        const int first = (col % 256) / 32;
        const uint2 qs = *reinterpret_cast<const uint2*>(bytes + 4 * first);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(bytes + 32 + 2 * first);
        const uint2 sc = *reinterpret_cast<const uint2*>(bytes + 48);
        const uint32_t bits = (sc.x >> 12 & 0x000F) | (sc.x >> 24 & 0x00F0) | (sc.y >> 4 & 0x0F00) | (sc.y >> 16 & 0xF000);
        const float scale = __half2float(__ushort_as_half(static_cast<uint16_t>(bits))) * 0.125f;
        const uint32_t word = (first / 2 < 2 ? sc.x : sc.y) >> (16 * ((first / 2) % 2));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int s = word >> (6 * i);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                d[2 * i + h] = scale * (2 * ((s >> (3 * h)) & 7) + 1);
            }
            const uint32_t indices = i == 0 ? qs.x : qs.y;
            int part[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t high = qh >> (8 * (2 * i + e / 2));
                const int index = (indices >> (8 * e) & 0xFF) | ((high << (e % 2 ? 4 : 8)) & 0x700);
                const int low = x[8 * i + 2 * e], upper = x[8 * i + 2 * e + 1];
                const int g = Grids::iq1_dot(index, low, upper, -Grids::iq1_excess(low, upper, 0));
                const int inputs = __dp4a(0x01010101, low, __dp4a(0x01010101, upper, 0));
                part[e] = 8 * g + (high & (e % 2 ? 0x80 : 0x08) ? -inputs : inputs);
            }
            dot[2 * i] = part[0] + part[1];
            dot[2 * i + 1] = part[2] + part[3];
        }
    }
};

using Iq1MLevels = Iq1MLevelsBy<WholeGrids>;

// IQ3_XXS's levels are its grid's magnitudes, up to 62, signed as IQ2_XXS's are.
template <typename Grids>
struct Iq3XxsLevelsBy {
    using Block = BlockIQ3_XXS;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int STAGED = 0;
    // Eight rows a block share one staging of the token.
    static constexpr int ROWS = 8;
    // Decodes straight to f16 from the grid as f16 in shared memory, which `fill` writes.
    using Entry = uint2;
    static constexpr int ENTRIES = 256;
    __device__ static void fill(Entry* table) {
        for (int i = threadIdx.x; i < ENTRIES; i += blockDim.x) {
            const uint32_t entry = iq3xxs_grid[i];
            const __half2 low = __floats2half2_rn(static_cast<float>(entry & 0xFF), static_cast<float>((entry >> 8) & 0xFF));
            const __half2 high = __floats2half2_rn(static_cast<float>((entry >> 16) & 0xFF), static_cast<float>(entry >> 24));
            table[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&low), *reinterpret_cast<const uint32_t*>(&high));
        }
    }
    // The 32 values of a row's blocks `bytes` from `col` as f16 pairs: d (2s + 1) / 4 times signed grid values.
    __device__ static void decode_halves(const uint8_t* bytes, int col, const Entry* table, uint32_t (&h)[16]) {
        const Block& block = reinterpret_cast<const Block*>(bytes)[col / 256];
        const int sub = (col % 256) / 32;
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(block.qs + 8 * sub);
        const uint32_t signs = block.signs[2 * sub] | static_cast<uint32_t>(block.signs[2 * sub + 1]) << 16;
        const __half2 k = __float2half2_rn(0.25f * (2 * (signs >> 28) + 1)), scale = __half2half2(block.d);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 first = table[pairs[l] & 0xFF], second = table[pairs[l] >> 8];
            signed_halves(make_uint4(first.x, first.y, second.x, second.y), k, scale, (signs >> (7 * l)) & 127,
                          h + 4 * l);
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        const Block& block = blocks[col / 256];
        const int first = (col % 256) / 32;
        const float scale = __half2float(block.d) * 0.5f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint16_t* pairs = reinterpret_cast<const uint16_t*>(block.qs + 8 * (first + i));
            const uint16_t* words = block.signs + 2 * (first + i);
            const uint32_t signs = words[0] | static_cast<uint32_t>(words[1]) << 16;
            d[i] = scale * (0.5f + (signs >> 28));
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t sign = with_parity((signs >> (7 * l)) & 127);
                q[8 * i + 2 * l] = signed_bytes(iq3xxs_grid[pairs[l] & 0xFF], sign & 0xF);
                q[8 * i + 2 * l + 1] = signed_bytes(iq3xxs_grid[pairs[l] >> 8], sign >> 4);
            }
        }
    }
    // The dot products of each 32 levels from `col` with the token's levels `x`, and their scales.
    __device__ static void dots(const Block* blocks, int col, const int (&x)[16], int (&dot)[2], float (&d)[2]) {
        const Block& block = blocks[col / 256];
        const int first = (col % 256) / 32;
        const float scale = __half2float(block.d) * 0.5f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint16_t* pairs = reinterpret_cast<const uint16_t*>(block.qs + 8 * (first + i));
            const uint16_t* words = block.signs + 2 * (first + i);
            const uint32_t signs = words[0] | static_cast<uint32_t>(words[1]) << 16;
            d[i] = scale * (0.5f + (signs >> 28));
            int acc = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t sign = with_parity((signs >> (7 * l)) & 127);
                acc = signed_dot(Grids::iq3_xxs(pairs[l] & 0xFF), sign & 0xF, x[8 * i + 2 * l], acc);
                acc = signed_dot(Grids::iq3_xxs(pairs[l] >> 8), sign >> 4, x[8 * i + 2 * l + 1], acc);
            }
            dot[i] = acc;
        }
    }
};

using Iq3XxsLevels = Iq3XxsLevelsBy<WholeGrids>;

// The levels of eight 4-bit codes, a byte of `codes` holding two: its low nibbles' levels to `low`, its high
// nibbles' to `high`, each in the bytes' order. `L0`, `L4`, `L8` and `L12` hold the codes' levels, four each.
template <uint32_t L0, uint32_t L4, uint32_t L8, uint32_t L12>
__device__ __forceinline__ void nibble_levels(uint32_t codes, int& low, int& high) {
    // A selector nibble's bit 3 takes the byte from the levels of the upper eight codes.
    const uint32_t uppers = 0x32103210u | ((codes & 0x88888888u) >> 1);
    uint32_t pairs[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t two = codes >> (16 * i);
        const uint32_t lower = __byte_perm(L0, L4, two);
        const uint32_t upper = __byte_perm(L8, L12, two);
        pairs[i] = __byte_perm(lower, upper, uppers >> (16 * i));
    }
    low = static_cast<int>(__byte_perm(pairs[0], pairs[1], 0x6420));
    high = static_cast<int>(__byte_perm(pairs[0], pairs[1], 0x7531));
}

// The levels of eight MXFP4 codes, as `nibble_levels` gives them.
__device__ __forceinline__ void mxfp4_levels(uint32_t codes, int& low, int& high) {
    nibble_levels<0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu>(codes, low, high);
}

// MXFP4's levels are its codes' doubled E2M1 values, with a power of two to each block of 32.
struct Mxfp4Levels {
    using Block = BlockMXFP4;
    static constexpr int VALUES = 32;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    // A warp a block: single tokens run faster than with eight.
    static constexpr int ROWS = 1;
    // Gives `take` each word of levels with its place among the 16, and their scales.
    template <typename Take>
    __device__ __forceinline__ static void each_word(const Block* blocks, int col, float (&d)[2], const Take& take) {
        // Two blocks are 34 bytes, 2-aligned as rows are whole 68 bytes; the nine aligned words from below them
        // end within the row, whose last pair starts 2 past a word.
        const uint8_t* at = reinterpret_cast<const uint8_t*>(blocks + col / 32);
        const uint32_t misaligned = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at) & 2);
        const uint32_t* words = reinterpret_cast<const uint32_t*>(at - misaligned);
        uint32_t w[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            w[k] = words[k];
        }
        const uint32_t shift = 8 * misaligned;
        d[0] = e8m0_half((w[0] >> shift) & 0xFF);
        d[1] = e8m0_half((w[4] >> (shift + 8)) & 0xFF);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int low, high;
                mxfp4_levels(__funnelshift_rc(w[4 * half + i], w[4 * half + i + 1], shift + 8 + 8 * half), low, high);
                take(8 * half + i, low);
                take(8 * half + 4 + i, high);
            }
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        each_word(blocks, col, d, [&](int k, int levels) { q[k] = levels; });
    }
    __device__ static void word_dots(const Block* blocks, int col, const int (&x)[16], int (&dots)[2], float (&d)[2]) {
        dots[0] = dots[1] = 0;
        each_word(blocks, col, d, [&](int k, int levels) { dots[k / 8] = __dp4a(levels, x[k], dots[k / 8]); });
    }
};

// NVFP4's levels are MXFP4's, with a scale to each 16.
struct Nvfp4Levels {
    using Block = BlockNVFP4;
    static constexpr int VALUES = 128;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = false;
    // A warp a block, as MXFP4.
    static constexpr int ROWS = 1;
    // The block's scale, those of four 16 values, and their codes.
    using Words = uint32_t[10];
    __device__ static void load(const Block* blocks, int col, Words& w) {
        const Block& block = blocks[col / 128];
        const int half = col % 128 / 64;
        w[0] = __float_as_uint(block.d);
        w[1] = reinterpret_cast<const uint32_t*>(block.scales)[half];
        const uint32_t* codes = reinterpret_cast<const uint32_t*>(block.qs) + 8 * half;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[2 + k] = codes[k];
        }
    }
    __device__ static void unpack(const Words& w, int, int (&q)[16], float (&d)[4], float (&)[4]) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            // A UE4M3 number's bits atop a float's are 2^-119 of the half of it that scales doubled levels.
            d[g] = __uint_as_float(((w[1] >> (8 * g)) & 0xFF) << 20) * 0x1p119f * __uint_as_float(w[0]);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int at = k / 4 * 8 + k % 4;
            mxfp4_levels(w[2 + k], q[at], q[at + 4]);
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&m)[4]) {
        Words w;
        load(blocks, col, w);
        unpack(w, col, q, d, m);
    }
};

// IQ4_NL's levels are its codes' entries of ggml's table, with a scale to each block of 32.
struct Iq4NlLevels {
    using Block = BlockIQ4_NL;
    static constexpr int VALUES = 32;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    // A warp a block, as the other types of 32 values.
    static constexpr int ROWS = 1;
    // The 36 bytes of 64 columns.
    using Words = uint32_t[9];
    __device__ static void load(const Block* blocks, int col, Words& w) {
        // Two blocks are 36 bytes and a row holds whole pairs, so the pair is 4-aligned.
        const uint32_t* words = reinterpret_cast<const uint32_t*>(blocks + col / 32);
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            w[k] = words[k];
        }
    }
    __device__ static void unpack(const Words& w, int, int (&q)[16], float (&d)[2], float (&)[2]) {
        d[0] = from_f16(static_cast<uint16_t>(w[0]));
        d[1] = from_f16(static_cast<uint16_t>(w[4] >> 16));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            nibble_levels<IQ4_NL_0, IQ4_NL_4, IQ4_NL_8, IQ4_NL_12>(__funnelshift_rc(w[i], w[i + 1], 16), q[i],
                                                                   q[4 + i]);
            nibble_levels<IQ4_NL_0, IQ4_NL_4, IQ4_NL_8, IQ4_NL_12>(w[5 + i], q[8 + i], q[12 + i]);
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        Words w;
        load(blocks, col, w);
        unpack(w, col, q, d, m);
    }
};

// Ten matrices of 2,560 rows of 640 columns come 0.4 us of 21 sooner on an A40.
template <>
constexpr bool PACKED_AHEAD<Iq4NlLevels> = true;

// IQ4_XS's levels are IQ4_NL's, with a scale to each 32 in units of the block's.
struct Iq4XsLevels {
    using Block = BlockIQ4_XS;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 2;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        // Blocks are 136 bytes, so 8-aligned: the scales and this pair's codes, in loads of 8 bytes.
        const uint2* words = reinterpret_cast<const uint2*>(blocks + col / 256);
        const int pair = (col % 256) / 64;
        const uint2 head = words[0];
        uint2 codes[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            codes[k] = words[1 + 4 * pair + k];
        }
        const float scale = from_f16(static_cast<uint16_t>(head.x));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            d[i] = scale * static_cast<float>(iq4_xs_scale(head.x >> 16, head.y, 2 * pair + i));
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                int* to = q + 8 * i + 2 * k;
                const uint2 eight = codes[2 * i + k];
                nibble_levels<IQ4_NL_0, IQ4_NL_4, IQ4_NL_8, IQ4_NL_12>(eight.x, to[0], to[4]);
                nibble_levels<IQ4_NL_0, IQ4_NL_4, IQ4_NL_8, IQ4_NL_12>(eight.y, to[1], to[5]);
            }
        }
    }
};

// The bytes 0 to 15 of `nibbles`, less 8 each.
__device__ __forceinline__ int less_8(uint32_t nibbles) {
    return static_cast<int>(__vsub4(nibbles, 0x08080808u));
}

// Q4_0's levels are its nibbles less 8, with a scale to each block of 32.
struct Q4_0Levels {
    using Block = BlockQ4_0;
    static constexpr int VALUES = 32;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 2;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        // Two blocks are 36 bytes and a row holds whole pairs, so the pair is 4-aligned.
        const uint32_t* words = reinterpret_cast<const uint32_t*>(blocks + col / 32);
        uint32_t w[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            w[k] = words[k];
        }
        d[0] = from_f16(static_cast<uint16_t>(w[0]));
        d[1] = from_f16(static_cast<uint16_t>(w[4] >> 16));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t first = __funnelshift_rc(w[i], w[i + 1], 16), second = w[5 + i];
            q[i] = less_8(first & 0x0F0F0F0Fu);
            q[4 + i] = less_8(first >> 4 & 0x0F0F0F0Fu);
            q[8 + i] = less_8(second & 0x0F0F0F0Fu);
            q[12 + i] = less_8(second >> 4 & 0x0F0F0F0Fu);
        }
    }
};

// Q4_1's levels are its nibbles, with a scale and a minimum to each block of 32.
struct Q4_1Levels {
    using Block = BlockQ4_1;
    static constexpr int VALUES = 32;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = true;
    static constexpr int ROWS = 2;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        // TODO: time two loads of 16 bytes and one of 8: experts 2 to 4% sooner on an A40, 1 to 11% later on an RTX 2080 Ti.
        // Two blocks are 40 bytes and a row holds whole pairs, so the pair is 8-aligned.
        const uint2* words = reinterpret_cast<const uint2*>(blocks + col / 32);
        uint2 w[5];
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            w[k] = words[k];
        }
        const uint32_t heads[2] = {w[0].x, w[2].y};
        const uint32_t codes[8] = {w[0].y, w[1].x, w[1].y, w[2].x, w[3].x, w[3].y, w[4].x, w[4].y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            d[i] = from_f16(static_cast<uint16_t>(heads[i]));
            m[i] = -from_f16(static_cast<uint16_t>(heads[i] >> 16));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                q[8 * i + k] = static_cast<int>(codes[4 * i + k] & 0x0F0F0F0Fu);
                q[8 * i + 4 + k] = static_cast<int>(codes[4 * i + k] >> 4 & 0x0F0F0F0Fu);
            }
        }
    }
};

// Q5_0's levels of four nibbles under the low four of `fifths`: a nibble where its bit is set, 16 less where clear.
__device__ __forceinline__ int less_16(uint32_t nibbles, uint32_t fifths) {
    // Setting the upper four bits of a byte takes 16 from it.
    return static_cast<int>(nibbles | ((~fifths & 0xF) * 0x02040810u & 0x10101010u) * 15);
}

// Four nibbles topped by the low four of `fifths`.
__device__ __forceinline__ int topped(uint32_t nibbles, uint32_t fifths) {
    return static_cast<int>(nibbles | ((fifths & 0xF) * 0x02040810u & 0x10101010u));
}

// Q5_0's levels are its nibbles under their fifth bits, less 16, with a scale to each block of 32.
struct Q5_0Levels {
    using Block = BlockQ5_0;
    static constexpr int VALUES = 32;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 2;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        // Two blocks are 44 bytes and a row holds whole pairs, so the pair is 4-aligned.
        const uint32_t* words = reinterpret_cast<const uint32_t*>(blocks + col / 32);
        uint32_t w[11];
#pragma unroll
        for (int k = 0; k < 11; ++k) {
            w[k] = words[k];
        }
        d[0] = from_f16(static_cast<uint16_t>(w[0]));
        d[1] = from_f16(static_cast<uint16_t>(w[5] >> 16));
        const uint32_t fifths[2] = {__funnelshift_rc(w[0], w[1], 16), w[6]};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t codes[2] = {__funnelshift_rc(w[1 + k], w[2 + k], 16), w[7 + k]};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                q[8 * i + k] = less_16(codes[i] & 0x0F0F0F0Fu, fifths[i] >> (4 * k));
                q[8 * i + 4 + k] = less_16(codes[i] >> 4 & 0x0F0F0F0Fu, fifths[i] >> (16 + 4 * k));
            }
        }
    }
};

// Q5_1's levels are its nibbles under their fifth bits, with a scale and a minimum to each block of 32.
struct Q5_1Levels {
    using Block = BlockQ5_1;
    static constexpr int VALUES = 32;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = true;
    static constexpr int ROWS = 2;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        // Two blocks are 48 bytes and a row holds whole pairs, so the pair is 16-aligned.
        const uint4* words = reinterpret_cast<const uint4*>(blocks + col / 32);
        const uint4 a = words[0], b = words[1], c = words[2];
        const uint32_t heads[2] = {a.x, b.z}, fifths[2] = {a.y, b.w};
        const uint32_t codes[8] = {a.z, a.w, b.x, b.y, c.x, c.y, c.z, c.w};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            d[i] = from_f16(static_cast<uint16_t>(heads[i]));
            m[i] = -from_f16(static_cast<uint16_t>(heads[i] >> 16));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                q[8 * i + k] = topped(codes[4 * i + k] & 0x0F0F0F0Fu, fifths[i] >> (4 * k));
                q[8 * i + 4 + k] = topped(codes[4 * i + k] >> 4 & 0x0F0F0F0Fu, fifths[i] >> (16 + 4 * k));
            }
        }
    }
};

// The bytes of the four 2-bit codes in the low byte of `codes`, less 1 each.
__device__ __forceinline__ int codes_less_1(uint32_t codes) {
    const uint32_t pairs = (codes & 0xFF) * 0x1001u & 0x000F000Fu;
    return static_cast<int>(__vsub4(pairs * 0x41u & 0x03030303u, 0x01010101u));
}

// Q2_0's levels are its 2-bit codes less 1, with a scale to each block of 64.
struct Q2_0Levels {
    using Block = BlockQ2_0;
    static constexpr int VALUES = 64;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 2;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        // A row holds whole pairs of blocks, 36 bytes, so its odd blocks end on a word and its even ones start on one.
        const int odd = col / 64 % 2;
        const uint32_t* words = reinterpret_cast<const uint32_t*>(blocks + col / 64 - odd) + 4 * odd;
        uint32_t w[5];
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            w[k] = words[k];
        }
        d[0] = d[1] = from_f16(static_cast<uint16_t>(w[0] >> (16 * odd)));
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t codes = __funnelshift_rc(w[k / 4], w[k / 4 + 1], 16 + 16 * odd);
            q[k] = codes_less_1(codes >> (8 * (k % 4)));
        }
    }
};

// IQ1_S's levels are IQ1_M's, eight times the grid value plus its delta's sign; each 32 share one word
// of their indices' top bits, scale and delta.
template <typename Grids>
struct Iq1SLevelsBy {
    using Block = BlockIQ1_S;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    // Blocks of 50 bytes align to 2 bytes, so the f16 kernels read them where they lie.
    static constexpr int STAGED = 0;
    // Eight rows a block share one staging of the token.
    static constexpr int ROWS = 8;
    // Decodes straight to f16 from IQ1_M's grid of two-bit codes in shared memory.
    using Entry = Iq1MLevels::Entry;
    static constexpr int ENTRIES = Iq1MLevels::ENTRIES;
    __device__ static void fill(Entry* codes) { Iq1MLevels::fill(codes); }
    // The 32 values from `col` of a row's blocks `bytes` as f16 pairs: the scale times (2s + 1)(grid ± 1/8),
    // the second factor exact in f16 so that the value rounds once.
    __device__ static void decode_halves(const uint8_t* bytes, int col, const uint16_t* codes, uint32_t (&h)[16]) {
        const Block& block = reinterpret_cast<const Block*>(bytes)[col / 256];
        const int sub = (col % 256) / 32;
        const uint32_t qh = block.qh[sub];
        const uint32_t indices = two_words(reinterpret_cast<const uint16_t*>(block.qs + 4 * sub));
        const __half2 scale = __half2half2(block.d);
        const float k = static_cast<float>(2 * ((qh >> 12) & 7) + 1);
        const __half2 k2 = __float2half2_rn(k), kd2 = __float2half2_rn(qh & 0x8000 ? -0.125f * k : 0.125f * k);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int index = (indices >> (8 * e) & 0xFF) | ((qh >> (3 * e)) & 7) << 8;
            const uint32_t code = codes[index];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = code >> (4 * j);
                // The f16 high bytes of -1, 0 and 1 for codes 0, 1 and 2, under zero low bytes.
                const uint32_t grid = __byte_perm(0x003C00BCu, 0, ((c << 4) & 0x30) | ((c << 10) & 0x3000) | 0x0101);
                const __half2 value = __hmul2(__hfma2(*reinterpret_cast<const __half2*>(&grid), k2, kd2), scale);
                h[4 * e + j] = *reinterpret_cast<const uint32_t*>(&value);
            }
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        const Block& block = blocks[col / 256];
        const int first = (col % 256) / 32;
        const float scale = __half2float(block.d) * 0.125f;
        // The two sub-blocks' index bytes, 2-aligned; the word past them is the block's own.
        uint32_t indices[2];
        aligned_words(block.qs + 4 * first, indices);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t qh = block.qh[first + i];
            d[i] = scale * (2 * ((qh >> 12) & 7) + 1);
            const int delta = qh & 0x8000 ? -1 : 1;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int index = (indices[i] >> (8 * e) & 0xFF) | ((qh >> (3 * e)) & 7) << 8;
                const uint64_t grid = iq1s_grid[index];
                q[8 * i + 2 * e] = eightfold(static_cast<uint32_t>(grid), delta);
                q[8 * i + 2 * e + 1] = eightfold(static_cast<uint32_t>(grid >> 32), delta);
            }
        }
    }
    // The dot products of each 32 levels from `col` with the token's levels `x`, and their scales: 8 dot(g, x) ± sum(x).
    __device__ static void dots(const Block* blocks, int col, const int (&x)[16], int (&dot)[2], float (&d)[2]) {
        const Block& block = blocks[col / 256];
        const int first = (col % 256) / 32;
        const float scale = __half2float(block.d) * 0.125f;
        uint32_t indices[2];
        aligned_words(block.qs + 4 * first, indices);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t qh = block.qh[first + i];
            d[i] = scale * (2 * ((qh >> 12) & 7) + 1);
            int g = 0, excess = 0, inputs = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int index = (indices[i] >> (8 * e) & 0xFF) | ((qh >> (3 * e)) & 7) << 8;
                const int low = x[8 * i + 2 * e], upper = x[8 * i + 2 * e + 1];
                g = Grids::iq1_dot(index, low, upper, g);
                excess = Grids::iq1_excess(low, upper, excess);
                inputs = __dp4a(0x01010101, low, __dp4a(0x01010101, upper, inputs));
            }
            dot[i] = 8 * (g - excess) + (qh & 0x8000 ? -inputs : inputs);
        }
    }
};

using Iq1SLevels = Iq1SLevelsBy<WholeGrids>;

// IQ3_S's levels are its grid's magnitudes, odd from 1 to 15, each signed by a bit of its own.
template <typename Grids>
struct Iq3SLevelsBy {
    using Block = BlockIQ3_S;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int STAGED = 0;
    // Eight rows a block share one staging of the token.
    static constexpr int ROWS = 8;
    // A block's parts for the 64 values from `col`: 16 grid indices less their top bits, those bits, 32 sign bits
    // each in a word per 32 values, and those 32 values' scales.
    struct Part {
        uint32_t qs[4], qh, signs[2];
        float d[2];
    };
    __device__ static Part part(const Block* blocks, int col) {
        const Block& block = blocks[col / 256];
        const int pair = (col % 256) / 64;
        Part p;
        // Blocks are 110 bytes, so 2-aligned; the words past the indices and the signs are the block's own.
        aligned_words(block.qs + 16 * pair, p.qs);
        aligned_words(block.signs + 8 * pair, p.signs);
        p.qh = *reinterpret_cast<const uint16_t*>(block.qh + 2 * pair);
        const int scales = block.scales[pair];
        const float scale = __half2float(block.d);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            p.d[i] = scale * (2 * ((scales >> (4 * i)) & 0xF) + 1);
        }
        return p;
    }
    // Grid index `e` of a part's 16, its top bit from `qh`.
    __device__ static uint32_t index(const Part& p, int e) {
        return ((p.qs[e / 4] >> (8 * (e % 4))) & 0xFF) | ((p.qh >> e) & 1) << 8;
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        const Part p = part(blocks, col);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            d[i] = p.d[i];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t signs = (p.signs[i] >> (4 * e)) & 0xF;
                q[8 * i + e] = signed_bytes(iq3s_grid[index(p, 8 * i + e)], signs);
            }
        }
    }
    // The dot products of each 32 levels from `col` with the token's levels `x`, and their scales.
    __device__ static void dots(const Block* blocks, int col, const int (&x)[16], int (&dot)[2], float (&d)[2]) {
        const Part p = part(blocks, col);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            d[i] = p.d[i];
            int acc = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t signs = (p.signs[i] >> (4 * e)) & 0xF;
                acc = signed_dot(Grids::iq3_s(index(p, 8 * i + e)), signs, x[8 * i + e], acc);
            }
            dot[i] = acc;
        }
    }
};

using Iq3SLevels = Iq3SLevelsBy<WholeGrids>;

// Eight f16 grid values times `k`, exact in f16, negated where their bits of `signs` are set, times `scale`,
// as four pairs.
__device__ __forceinline__ void byte_signed_halves(uint4 grid, __half2 k, __half2 scale, uint32_t signs,
                                                   uint32_t* h) {
    const uint32_t g[4] = {grid.x, grid.y, grid.z, grid.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 product = __hmul2(*reinterpret_cast<const __half2*>(&g[j]), k);
        const uint32_t negated = *reinterpret_cast<const uint32_t*>(&product) ^
                                 (((signs >> (2 * j)) & 1) << 15) ^ (((signs >> (2 * j + 1)) & 1) << 31);
        const __half2 value = __hmul2(*reinterpret_cast<const __half2*>(&negated), scale);
        h[j] = *reinterpret_cast<const uint32_t*>(&value);
    }
}

template <typename Grids>
struct Iq2SLevelsBy {
    using Block = BlockIQ2_S;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = false;
    static constexpr int STAGED = 0;
    // Eight rows a block share one staging of the token.
    static constexpr int ROWS = 8;
    // Decodes straight to f16 from the grid as f16 in shared memory, which `fill` writes: its 16 KB bring the
    // 128-token f16 kernel to the full 48 KB of static shared memory.
    using Entry = uint4;
    static constexpr int ENTRIES = 1024;
    __device__ static void fill(Entry* table) { half_grid<ENTRIES>(iq2s_grid, table); }
    // The 32 values of a row's blocks `bytes` from `col` as f16 pairs: d (2s + 1) / 8 times signed grid values.
    __device__ static void decode_halves(const uint8_t* bytes, int col, const Entry* table, uint32_t (&h)[16]) {
        const Block& block = reinterpret_cast<const Block*>(bytes)[col / 256];
        const int sub = (col % 256) / 32;
        const uint32_t indices = two_words(reinterpret_cast<const uint16_t*>(block.qs + 4 * sub));
        const uint32_t signs = two_words(reinterpret_cast<const uint16_t*>(block.signs + 4 * sub));
        const uint32_t high = block.qh[sub], nibbles = block.scales[sub];
        const __half2 scale = __half2half2(block.d);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 k = __float2half2_rn(0.125f * (2 * ((nibbles >> (4 * (i / 2))) & 0xF) + 1));
            const uint32_t index = ((indices >> (8 * i)) & 0xFF) | ((high >> (2 * i)) & 3) << 8;
            byte_signed_halves(table[index], k, scale, signs >> (8 * i), h + 4 * i);
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        const Block& block = blocks[col / 256];
        const int sub = (col % 256) / 32;
        // The two sub-blocks' bytes in 16-bit words, as blocks are 2-aligned.
        const uint16_t* indices = reinterpret_cast<const uint16_t*>(block.qs + 4 * sub);
        const uint16_t* signs = reinterpret_cast<const uint16_t*>(block.signs + 4 * sub);
        const uint32_t high = *reinterpret_cast<const uint16_t*>(block.qh + sub);
        const uint32_t nibbles = *reinterpret_cast<const uint16_t*>(block.scales + sub);
        const float scale = __half2float(block.d) * 0.25f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            d[g] = scale * (0.5f + ((nibbles >> (4 * g)) & 0xF));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t index = ((indices[i / 2] >> (8 * (i % 2))) & 0xFF) | ((high >> (2 * i)) & 3) << 8;
            const uint64_t grid = iq2s_grid[index];
            const uint32_t sign = (signs[i / 2] >> (8 * (i % 2))) & 0xFF;
            q[2 * i] = signed_bytes(static_cast<uint32_t>(grid), sign & 0xF);
            q[2 * i + 1] = signed_bytes(static_cast<uint32_t>(grid >> 32), sign >> 4);
        }
    }
    // The dot products of each 16 levels from `col` with the token's levels `x`, and their scales.
    __device__ static void dots(const Block* blocks, int col, const int (&x)[16], int (&dot)[4], float (&d)[4]) {
        const Block& block = blocks[col / 256];
        const int sub = (col % 256) / 32;
        const uint16_t* indices = reinterpret_cast<const uint16_t*>(block.qs + 4 * sub);
        const uint16_t* signs = reinterpret_cast<const uint16_t*>(block.signs + 4 * sub);
        const uint32_t high = *reinterpret_cast<const uint16_t*>(block.qh + sub);
        const uint32_t nibbles = *reinterpret_cast<const uint16_t*>(block.scales + sub);
        const float scale = __half2float(block.d) * 0.25f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            d[g] = scale * (0.5f + ((nibbles >> (4 * g)) & 0xF));
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int acc = 0;
#pragma unroll
            for (int i = 2 * h; i < 2 * h + 2; ++i) {
                const uint32_t index = ((indices[i / 2] >> (8 * (i % 2))) & 0xFF) | ((high >> (2 * i)) & 3) << 8;
                const EightValues grid = Grids::iq2_s(index);
                const uint32_t sign = (signs[i / 2] >> (8 * (i % 2))) & 0xFF;
                acc = signed_dot(grid.low, sign & 0xF, x[2 * i], acc);
                acc = signed_dot(grid.high, sign >> 4, x[2 * i + 1], acc);
            }
            dot[h] = acc;
        }
    }
};

using Iq2SLevels = Iq2SLevelsBy<WholeGrids>;

// Block of `Levels::ROWS` warps, a warp per row: as `single_products`, for the `count` int8 rows of `x`, at most
// `FEW_TOKENS`, a token's outputs after another's. Each lane decodes its 64 columns once a step for all the tokens.
template <typename Levels>
__device__ __forceinline__ void few_products(const typename Levels::Block* w, const uint8_t* x, float* out, int rows,
                                             int cols, int count) {
    constexpr int SCALE = Levels::SCALE, SCALES = 64 / SCALE;
    const int row = blockIdx.x * Levels::ROWS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    const typename Levels::Block* blocks = w + static_cast<size_t>(row) * (cols / Levels::VALUES);
    const size_t row_bytes = cols + cols / 32 * 2 * sizeof(float);
    float sums[FEW_TOKENS] = {};
    for (int col = 64 * lane; col < cols; col += 64 * 32) {
        int q[16];
        float d[SCALES], m[SCALES];
        Levels::decode(blocks, col, q, d, m);
#pragma unroll
        for (int t = 0; t < FEW_TOKENS; ++t) {
            if (t < count) {
                const uint8_t* token = x + t * row_bytes;
                const float* x_scales = reinterpret_cast<const float*>(token + cols);
                const float* x_sums = x_scales + cols / 32;
                // The token's 64 levels from `col`, 16-aligned as `col` and a row's bytes are multiples of 16.
                const int4* quads = reinterpret_cast<const int4*>(token + col);
                int levels[16];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int4 quad = quads[i];
                    levels[4 * i] = quad.x;
                    levels[4 * i + 1] = quad.y;
                    levels[4 * i + 2] = quad.z;
                    levels[4 * i + 3] = quad.w;
                }
#pragma unroll
                for (int h = 0; h < SCALES; ++h) {
                    int dot = 0;
#pragma unroll
                    for (int k = 0; k < SCALE / 4; ++k) {
                        dot = __dp4a(q[h * SCALE / 4 + k], levels[h * SCALE / 4 + k], dot);
                    }
                    const int group = (col + h * SCALE) / 32;
                    sums[t] = fmaf(static_cast<float>(dot) * x_scales[group], d[h], sums[t]);
                    if constexpr (SUMMED<Levels>) {
                        sums[t] = fmaf(-x_sums[group], m[h], sums[t]);
                    }
                }
                if constexpr (ADDED<Levels>) {
                    less_minimums(levels, m, x_scales[col / 32], x_scales[col / 32 + 1], sums[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < FEW_TOKENS; ++t) {
        if (t < count) {
            const float sum = warp_sum(sums[t]);
            if (lane == 0) {
                out[static_cast<size_t>(t) * rows + row] = sum;
            }
        }
    }
}

// A block's row tile and token tile in a launch with a row tile in the grid's x and a token tile in its y.
struct BlockTiles {
    int rows, tokens;
};

// This block's tiles: groups of `group` token tiles pass over every row tile one after another, so the blocks that
// run at once share a tile of the matrix and the group's tokens stay in the L2 cache.
__device__ __forceinline__ BlockTiles block_tiles(int group) {
    const int row_tiles = gridDim.x, block = blockIdx.y * row_tiles + blockIdx.x;
    const int index = block / (group * row_tiles), within = block - index * group * row_tiles;
    const int first = index * group, here = min(group, static_cast<int>(gridDim.y) - first);
    return {within / here, first + within % here};
}

// The sums of a block of `int8_products` as they are.
struct FloatSums {
    static constexpr bool ACTIVATED = false;
};

// The sums of a block of `int8_products` of 128 tokens as the int8 rows that `activate_squared` writes: a tile's tokens,
// which go to one matrix, by one rounding.
struct SquaredSums {
    static constexpr bool ACTIVATED = true;
    // The tokens whose sums each of a block's two tiles holds at once, and the bytes between their rows there, which put
    // a warp's stores into every bank as often.
    static constexpr int HELD = 32, STRIDE = 544;

    // A weight for each token, and the rounding of each where `taken` is given.
    const float* weights;
    float limit;
    uint8_t *plain, *rotated;
    const unsigned* taken;

    __device__ __forceinline__ void write(const float (&acc)[4][4][4], int8_t* xq, int8_t* wq, int rows, int first_row,
                                          int first_token, int count) const {
        static_assert(HELD * STRIDE <= 128 * 144, "a tile holds the sums");
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
        // The warps of the tokens from `side` on share a tile.
        const int side = warp / 4 * 64;
        int8_t* tile = side == 0 ? xq : wq;
        const bool rotates = taken != nullptr ? taken[first_token] == ROTATED : rotated != nullptr;
        uint8_t* to = rotates ? rotated : plain;
        const Divisor by(limit);
#pragma unroll
        for (int round = 0; round < 2; ++round) {
            if (round * HELD >= count) {
                break;
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int held = mt * 16 + g + 8 * h, n = warp % 4 * 32 + nt * 8 + 2 * t;
                        const float(&sums)[4] = acc[2 * round + mt][nt];
                        *reinterpret_cast<float2*>(tile + held * STRIDE + n * sizeof(float)) =
                            make_float2(sums[2 * h], sums[2 * h + 1]);
                    }
                }
            }
            __syncthreads();
            // A warp takes four tokens' 128 values at once, eight lanes each.
#pragma unroll 1
            for (int four = 0; four < HELD / 4; four += 4) {
                const int first = side + round * HELD, held = warp % 4 * (HELD / 4) + four;
                if (first + held >= count) {
                    break;
                }
                const int own = held + lane / 8, at = lane % 8 * SIXTEEN;
                const bool written = first + own < count;
                const size_t row = first_token + (written ? first + own : 0);
                float values[SIXTEEN];
#pragma unroll
                for (int k = 0; k < SIXTEEN; k += 4) {
                    const float4 loaded = reinterpret_cast<const float4*>(tile + own * STRIDE)[(at + k) / 4];
                    values[k] = loaded.x;
                    values[k + 1] = loaded.y;
                    values[k + 2] = loaded.z;
                    values[k + 3] = loaded.w;
                }
                square_values(values, weights[row], by);
                if (rotates) {
                    rotate_sixteen(values, lane % 8);
                }
                round_sixteen(values, to + row * int8_row_bytes(rows), rows, first_row + at, written);
            }
            __syncthreads();
        }
    }
};

// Bytes of shared memory the tiles of `int8_products` take for `TOKENS` tokens of `Levels`.
template <typename Levels, int TOKENS>
constexpr int INT8_TILE_BYTES = (TOKENS + 128) * 144 + TOKENS * 16 * (1 + SUMMED<Levels> + ADDED<Levels>) +
                                (128 / Levels::SCALE) * 128 * 4 * (Levels::MINIMUMS ? 2 : 1);

// Block (`Arch::ROWS` rows from `first_row`, `TOKENS` tokens) of 8 warps, 16 for 256 tokens: the products of the
// matrix's rows with the tokens' int8 rows in `x`, the rows `x_rows` names when given, over the steps of 128 columns
// from `first_step` to `last_step`, into `out`, a token's outputs after another's. Each pair of threads decodes a
// row's 128 levels of the step, or its scales alone where the threads copy the matrix's int8 levels in chunks; the
// warps then multiply the levels on the tensor cores, a scale's worth at a time, and add each product times its
// scales. With `summed` parts in `out`, 0 or more, the block adds its sums to theirs as `sum_parts` does. `sums` says
// what becomes of a block's sums, `out` where they are floats.
template <ByFragments Arch, typename Levels, int TOKENS, bool BY_LDMATRIX = false, typename Sums = FloatSums>
__device__ __forceinline__ void int8_products(const typename Levels::Block* w, const uint8_t* x,
                                              const unsigned* x_rows, float* out, int rows, int cols,
                                              int first_row, int first_token, int count, int first_step,
                                              int last_step, int summed = -1, const Sums& sums = {}) {
    constexpr int ROWS = Arch::ROWS, SCALE = Levels::SCALE, SCALES = 128 / SCALE, M_TILES = TOKENS == 32 ? 2 : 4,
                  N_TILES = TOKENS == 32 ? 2 : 4;
    static_assert(ROWS == 128, "the warps' tiles cover 128 rows");
    static_assert(!BY_LDMATRIX || SCALE == 32, "the fragments by `ldmatrix` hold 32 levels");
    // Bytes between rows of 128 levels in shared memory: the padding spreads a warp's reads over the banks.
    // TODO: time rows of 128 bytes whose 16-byte chunks trade places by row, as `swizzled` does: 11% less shared memory.
    constexpr int TILE_STRIDE = 144;
    constexpr bool MINIMUMS = Levels::MINIMUMS;
    // The tiles of the tokens' and the matrix's levels, and their scales.
    int8_t *xq, *wq;
    float (*x_scales)[4], (*x_sums)[4], (*w_scales)[ROWS], (*w_minimums)[ROWS];
    int16_t (*x_totals)[8];
    if constexpr (TOKENS > 128) {
        // Tiles of 256 tokens take more than a kernel declares: `INT8_TILE_BYTES` of the launch's shared memory.
        extern __shared__ __align__(16) uint8_t given_tiles[];
        xq = reinterpret_cast<int8_t*>(given_tiles);
        wq = xq + TOKENS * TILE_STRIDE;
        x_scales = reinterpret_cast<float (*)[4]>(wq + ROWS * TILE_STRIDE);
        x_sums = x_scales + TOKENS;
        x_totals = reinterpret_cast<int16_t (*)[8]>(x_sums + (SUMMED<Levels> ? TOKENS : 0));
        w_scales = reinterpret_cast<float (*)[ROWS]>(x_totals + (ADDED<Levels> ? TOKENS : 0));
        w_minimums = w_scales + SCALES;
    } else {
        __shared__ __align__(16) int8_t own_xq[TOKENS * TILE_STRIDE], own_wq[ROWS * TILE_STRIDE];
        __shared__ __align__(16) float own_x_scales[TOKENS][4], own_x_sums[SUMMED<Levels> ? TOKENS : 1][4];
        __shared__ int16_t own_x_totals[ADDED<Levels> ? TOKENS : 1][8];
        __shared__ float own_w_scales[SCALES][ROWS], own_w_minimums[MINIMUMS ? SCALES : 1][ROWS];
        xq = own_xq, wq = own_wq;
        x_scales = own_x_scales, x_sums = own_x_sums, x_totals = own_x_totals;
        w_scales = own_w_scales, w_minimums = own_w_minimums;
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    // The tokens and rows of this warp's outputs.
    const int wm = TOKENS == 32 ? 0 : (warp / 4) * 64, wn = TOKENS == 32 ? warp * 16 : (warp % 4) * 32;
    const size_t row_bytes = int8_row_bytes(cols);
    // TODO: time rows looked up once a block: 1 to 15% less for a prompt's experts on an A40, of which `copy_16` gives a part.
    auto x_row = [&](int token) { return x + (x_rows ? x_rows[token] : static_cast<size_t>(token)) * row_bytes; };
    const int decoded_row = threadIdx.x / 2, half = threadIdx.x % 2;
    const typename Levels::Block* blocks =
        w + static_cast<size_t>(min(first_row + decoded_row, rows - 1)) * (cols / Levels::VALUES);
    float acc[M_TILES][N_TILES][4] = {};
    // TODO: have yas time a step loaded while the last multiplies: with up to 8 wide tiles 4% less, with more 14% more (A40).
    for (int step = first_step; step < last_step; ++step) {
        for (int i = threadIdx.x; i < TOKENS * 8; i += blockDim.x) {
            const int r = i / 8, chunk = i % 8;
            const uint8_t* from = x_row(first_token + min(r, count - 1)) + step * 128 + chunk * 16;
            int8_t* to = xq + r * TILE_STRIDE + chunk * 16;
            if constexpr (ADDED<Levels>) {
                // TODO: time these tokens by `copy_16` , their totals added up from the tile.
                constexpr int ONES = 0x01010101;
                const int4 values = r < count ? *reinterpret_cast<const int4*>(from) : make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(to) = values;
                x_totals[r][chunk] = static_cast<int16_t>(
                    __dp4a(values.x, ONES, __dp4a(values.y, ONES, __dp4a(values.z, ONES, __dp4a(values.w, ONES, 0)))));
            } else {
                Arch::copy_16(to, from, r < count ? 16 : 0);
            }
        }
        for (int r = threadIdx.x; r < TOKENS; r += blockDim.x) {
            const float* scales = reinterpret_cast<const float*>(x_row(first_token + min(r, count - 1)) + cols);
            Arch::copy_16(x_scales[r], scales + step * 4, 16);
            if (SUMMED<Levels>) {
                Arch::copy_16(x_sums[r], scales + cols / 32 + step * 4, 16);
            }
        }
        int q[16];
        float d[64 / SCALE], m[64 / SCALE];
        // TODO: ask for the weights before the tokens above, and time the experts of a prompt.
        // A row's two threads decode it: of 16 warps, the first 8.
        const bool decodes = TOKENS <= 128 || threadIdx.x < 2 * ROWS;
        if (decodes) {
            Levels::decode(blocks, step * 128 + half * 64, q, d, m);
        }
        // TODO: an entry of 32 tokens through `decode` for launches of a block a multiprocessor: 11 to 16% less on an A40.
        // TODO: time Q8_0's and Q8_F32's levels as chunks.
        if constexpr (Arch::CHUNKED_LEVELS && Int8Levels<Levels>) {
            // The levels are the matrix's bytes: thread `i` copies chunk `i` of the tile, 8 chunks a row.
            for (int i = threadIdx.x; i < ROWS * 8; i += blockDim.x) {
                const int r = i / 8, chunk = i % 8;
                const typename Levels::Block* row =
                    w + static_cast<size_t>(min(first_row + r, rows - 1)) * (cols / Levels::VALUES);
                uint32_t words[4];
                closing_words(Levels::levels(row, step * 128) + chunk * 16, words);
                *reinterpret_cast<int4*>(wq + r * TILE_STRIDE + chunk * 16) =
                    make_int4(words[0], words[1], words[2], words[3]);
            }
        } else if (decodes) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<int4*>(wq + decoded_row * TILE_STRIDE + half * 64 + 16 * i) =
                    make_int4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]);
            }
        }
        if (decodes) {
#pragma unroll
            for (int i = 0; i < 64 / SCALE; ++i) {
                w_scales[half * (64 / SCALE) + i][decoded_row] = d[i];
                if (MINIMUMS) {
                    w_minimums[half * (64 / SCALE) + i][decoded_row] = m[i];
                }
            }
        }
        Arch::copies_landed();
        __syncthreads();
        if (wm < count) {
            // TODO: fragments of 16 levels by `ldmatrix`, for the six types with a scale every 16 columns.
#pragma unroll 1
            for (int h = 0; h < SCALES; ++h) {
                uint32_t b[N_TILES][2];
                float wd[N_TILES][2], wmin[N_TILES][2];
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int n = wn + nt * 8;
                    if constexpr (BY_LDMATRIX) {
                        // One load gives a lane both words of two tiles of rows: a lane names a half row of the pair.
                        if (nt % 2 == 0) {
                            const int row = n + (lane / 16) * 8 + lane % 8;
                            uint32_t pair[4];
                            Arch::ldmatrix_x4(pair, wq + row * TILE_STRIDE + h * SCALE + (lane / 8 % 2) * 16);
                            b[nt][0] = pair[0], b[nt][1] = pair[1];
                            b[nt + 1][0] = pair[2], b[nt + 1][1] = pair[3];
                        }
                    } else {
                        const int8_t* levels = wq + (n + g) * TILE_STRIDE + h * SCALE + 4 * t;
                        b[nt][0] = *reinterpret_cast<const uint32_t*>(levels);
                        b[nt][1] = SCALE == 32 ? *reinterpret_cast<const uint32_t*>(levels + 16) : 0;
                    }
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        wd[nt][e] = w_scales[h][n + 2 * t + e];
                        wmin[nt][e] = MINIMUMS ? w_minimums[h][n + 2 * t + e] : 0.0f;
                    }
                }
                // TODO: stop at the last group with tokens in tiles of 32 and of many matrices: up to 14% less.
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r = wm + mt * 16 + g;
                    uint32_t a[4];
                    if constexpr (BY_LDMATRIX) {
                        // One load gives a lane its four words of the tile's 16 tokens.
                        const int row = wm + mt * 16 + (lane / 8 % 2) * 8 + lane % 8;
                        Arch::ldmatrix_x4(a, xq + row * TILE_STRIDE + h * SCALE + (lane / 16) * 16);
                    } else {
                        const int8_t* levels = xq + r * TILE_STRIDE + h * SCALE + 4 * t;
                        a[0] = *reinterpret_cast<const uint32_t*>(levels);
                        a[1] = *reinterpret_cast<const uint32_t*>(levels + 8 * TILE_STRIDE);
                        a[2] = SCALE == 32 ? *reinterpret_cast<const uint32_t*>(levels + 16) : 0;
                        a[3] = SCALE == 32 ? *reinterpret_cast<const uint32_t*>(levels + 8 * TILE_STRIDE + 16) : 0;
                    }
                    float xd[2], xs[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        xd[i] = x_scales[r + 8 * i][h * SCALE / 32];
                        xs[i] = SUMMED<Levels>  ? x_sums[r + 8 * i][h * SCALE / 32]
                                : ADDED<Levels> ? static_cast<float>(x_totals[r + 8 * i][h]) * xd[i]
                                                : 0.0f;
                    }
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        int c[4];
                        if (SCALE == 32) {
                            Arch::mma_k32(c, a, b[nt]);
                        } else {
                            Arch::mma_k16(c, a, b[nt]);
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float product = static_cast<float>(c[i]) * xd[i / 2];
                            acc[mt][nt][i] = fmaf(product, wd[nt][i % 2], acc[mt][nt][i]);
                            if (MINIMUMS) {
                                acc[mt][nt][i] = fmaf(-xs[i / 2], wmin[nt][i % 2], acc[mt][nt][i]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if constexpr (Sums::ACTIVATED) {
        sums.write(acc, xq, wq, rows, first_row, first_token, count);
    } else {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = wm + mt * 16 + g + 8 * (i / 2), n = first_row + wn + nt * 8 + 2 * t + i % 2;
                    if (r < count && n < rows) {
                        float* to = out + static_cast<size_t>(first_token + r) * rows + n;
                        *to = summed < 0 ? acc[mt][nt][i] : (summed == 0 ? 0.0f : *to) + acc[mt][nt][i];
                    }
                }
            }
        }
    }
}

// Stretches of 128 columns of a row a lane loads from at once in a warp of `N` tokens, so that a row waits for its loads
// once a step; LONG in the kernels of half the blocks.
// TODO: time the steps on Ada and Blackwell cards: timed on an A40 and a 2080 Ti.
template <int N, bool LONG>
constexpr int STRETCHES_A_STEP = LONG ? (N == 1 ? 8 : N <= 4 ? 4 : 2) : N == 1 ? 4 : 2;

// Adds the products of `STEP` stretches of a row from `w` with the inputs at `x` of each token, `stride` apart, to its sum.
template <typename Run, int N, int STEP>
__device__ __forceinline__ void add_stretches(float (&sums)[N], const typename Run::Block* w, const float* x,
                                              int stride) {
    const int lane = threadIdx.x % 32;
    Run its[STEP];
    float4 in[STEP][N];
#pragma unroll
    for (int s = 0; s < STEP; ++s) {
        its[s].load(w + s * (128 / Run::PER), 4 * lane);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            in[s][t] = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * stride + 128 * s)[lane];
        }
    }
#pragma unroll
    for (int s = 0; s < STEP; ++s) {
        float run[4];
        its[s].values(run);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            accumulate<4>(sums[t], run, reinterpret_cast<const float*>(&in[s][t]));
        }
    }
}

// Adds the `left` stretches after a row's whole steps, under twice `STEP`: `STEP` of them where it fits, then half.
template <typename Run, int N, int STEP>
__device__ __forceinline__ void add_last_stretches(float (&sums)[N], const typename Run::Block* w, const float* x,
                                                   int stride, int left) {
    if (left & STEP) {
        add_stretches<Run, N, STEP>(sums, w, x, stride);
        w += STEP * (128 / Run::PER);
        x += 128 * STEP;
    }
    if constexpr (STEP > 1) {
        add_last_stretches<Run, N, STEP / 2>(sums, w, x, stride, left);
    }
}

// Writes the products of `count` tokens, from 1 to `N`, with the row at `w`: their inputs lie `stride` apart from `x` on,
// their outputs `out_stride` apart from `out` on.
template <typename Run, int N, bool LONG>
__device__ __forceinline__ void row_ahead(int count, const typename Run::Block* w, const float* x, float* out, int cols,
                                          int stride, int out_stride) {
    if constexpr (N > 1) {
        if (count < N) {
            row_ahead<Run, N - 1, LONG>(count, w, x, out, cols, stride, out_stride);
            return;
        }
    }
    constexpr int STEP = STRETCHES_A_STEP<N, LONG>, BLOCKS = 128 / Run::PER;
    const int stretches = cols / 128;
    float sums[N] = {};
    int at = 0;
    for (; at + STEP <= stretches; at += STEP) {
        add_stretches<Run, N, STEP>(sums, w + at * BLOCKS, x + 128 * at, stride);
    }
    add_last_stretches<Run, N, STEP / 2>(sums, w + at * BLOCKS, x + 128 * at, stride, stretches - at);
    if constexpr (Run::PER < 128) {
        // A row of smaller blocks may end in half a stretch, of which the first lanes have values.
        if (4 * static_cast<int>(threadIdx.x % 32) < cols % 128) {
            add_stretches<Run, N, 1>(sums, w + stretches * BLOCKS, x + 128 * stretches, stride);
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const float sum = warp_sum(sums[t]);
        if (threadIdx.x % 32 == 0) {
            out[static_cast<size_t>(t) * out_stride] = sum;
        }
    }
}

// Writes the products of up to `N` tokens with `count` matrices, a warp a row: a token's `cols` inputs for each matrix lie
// one after another's in `x`, and its `rows` outputs of each alike in `out`.
template <typename Run, int N, bool LONG>
__device__ __forceinline__ void grouped_products(const Matrices& matrices, const float* x, float* out, int rows,
                                                 int cols, int count, int tokens) {
    const int at = warp_row();
    if (at >= count * rows) {
        return;
    }
    const int m = at / rows, row = at % rows;
    const auto* blocks = static_cast<const typename Run::Block*>(matrices.pick(m));
    const auto* w = blocks + static_cast<size_t>(row) * (cols / Run::PER);
    row_ahead<Run, N, LONG>(tokens, w, x + static_cast<size_t>(m) * cols, out + at, cols, count * cols, count * rows);
}

// Defines `matrix_name_grouped`, `_3` and `_8`, `grouped_products` of up to as many tokens: a launch takes registers for
// the most it serves. Their `_long` forms take longer steps in half the blocks, for rows that do not fill the GPU.
#define GROUPED_KERNEL(name, Run, N, LONG, PER)                                                                  \
    extern "C" __global__ void __launch_bounds__(THREADS, PER)                                                   \
        name(Matrices matrices, const float* x, float* out, int rows, int cols, int count, int tokens) {         \
        grouped_products<Run, N, LONG>(matrices, x, out, rows, cols, count, tokens);                             \
    }
#define GROUPED_KERNELS(name, Run)                                                                               \
    GROUPED_KERNEL(matrix_##name##_grouped, Run, 1, false, 4)                                                    \
    GROUPED_KERNEL(matrix_##name##_grouped_3, Run, 3, false, 4)                                                  \
    GROUPED_KERNEL(matrix_##name##_grouped_8, Run, TOKENS, false, 4)                                             \
    GROUPED_KERNEL(matrix_##name##_grouped_long, Run, 1, true, 2)                                                \
    GROUPED_KERNEL(matrix_##name##_grouped_long_3, Run, 3, true, 2)                                              \
    GROUPED_KERNEL(matrix_##name##_grouped_long_8, Run, TOKENS, true, 2)

GROUPED_KERNELS(mxfp8, Mxfp8Run)
GROUPED_KERNELS(hc8, Hc8Run)

// The matrices of a launch that read the same int8 rows, each into its own floats, taken by value: matrix `m` takes
// the blocks from `first[m]` on, or the rows from it on where they spread; an unused one none.
struct OneRow {
    const void* at[MOST_MATRICES];
    float* out[MOST_MATRICES];
    int rows[MOST_MATRICES];
    int first[MOST_MATRICES];
};

// The grouped single-token kernel multiplies matrix `blockIdx.y` with the int8 row `blockIdx.y * x_stride` bytes
// into `x`, into its `rows` floats of `out`, a matrix's after another's; the picked one goes over its `count` picks
// once a run of `span` matrices of `table`, pick `p` of run `r` taking the matrix `picks[p]` names in its run and the
// int8 row `p / per_row * x_stride` bytes into `x`, and leaving a pick whose address there is 0; the one-row ones
// multiply each matrix of `matrices` with the int8 row `x`, or with each of `tokens` int8 rows from `x` on, a matrix's outputs a token after another's.
#define SINGLE_PRODUCTS(name, Levels)                                                                            \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32)                                              \
        int8_##name##_1(const Levels::Block* w, const uint8_t* x, float* out, int rows, int cols) {              \
        single_products<Levels>(w, x, out, rows, cols, blockIdx.x);                                              \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32)                                              \
        int8_grouped_##name##_1(Matrices matrices, const uint8_t* x, float* out, int rows, int cols,             \
                                int x_stride) {                                                                  \
        const int m = blockIdx.y;                                                                                \
        const auto* w = static_cast<const Levels::Block*>(matrices.pick(m));                                     \
        single_products<Levels>(w, x + static_cast<size_t>(m) * x_stride, out + static_cast<size_t>(m) * rows,   \
                                rows, cols, blockIdx.x);                                                         \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32)                                              \
        int8_picked_##name##_1(const Levels::Block* const* table, const unsigned* picks, const uint8_t* x,       \
                               float* out, int rows, int cols, int x_stride, int per_row, int count, int span) { \
        const int m = blockIdx.y, pick = m % count;                                                              \
        const uint8_t* row = x + static_cast<size_t>(pick / per_row) * x_stride;                                 \
        const Levels::Block* w = table[m / count * span + picks[pick]];                                          \
        if (w != nullptr) {                                                                                      \
            single_products<Levels>(w, row, out + static_cast<size_t>(m) * rows, rows, cols, blockIdx.x);        \
        }                                                                                                        \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32)                                              \
        int8_one_row_##name##_1(OneRow matrices, const uint8_t* x, int cols) {                                   \
        const int block = blockIdx.x;                                                                            \
        const void* w = matrices.at[0];                                                                          \
        float* out = matrices.out[0];                                                                            \
        int rows = matrices.rows[0], first = 0;                                                                  \
        /* Selects keep the struct in the parameter bank. */                                                     \
        _Pragma("unroll") for (int i = 1; i < MOST_MATRICES; ++i) {                                              \
            const bool here = block >= matrices.first[i];                                                        \
            w = here ? matrices.at[i] : w;                                                                       \
            out = here ? matrices.out[i] : out;                                                                  \
            rows = here ? matrices.rows[i] : rows;                                                               \
            first = here ? matrices.first[i] : first;                                                            \
        }                                                                                                        \
        __builtin_assume(__isGlobal(w));                                                                         \
        single_products<Levels>(static_cast<const Levels::Block*>(w), x, out, rows, cols, block - first);        \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32)                                              \
        int8_one_row_##name##_8(OneRow matrices, const uint8_t* x, int cols, int tokens) {                       \
        const int block = blockIdx.x;                                                                            \
        const void* w = matrices.at[0];                                                                          \
        float* out = matrices.out[0];                                                                            \
        int rows = matrices.rows[0], first = 0;                                                                  \
        _Pragma("unroll") for (int i = 1; i < MOST_MATRICES; ++i) {                                              \
            const bool here = block >= matrices.first[i];                                                        \
            w = here ? matrices.at[i] : w;                                                                       \
            out = here ? matrices.out[i] : out;                                                                  \
            rows = here ? matrices.rows[i] : rows;                                                               \
            first = here ? matrices.first[i] : first;                                                            \
        }                                                                                                        \
        __builtin_assume(__isGlobal(w));                                                                         \
        int row;                                                                                                 \
        float sums[FEW_TOKENS];                                                                                  \
        const auto x_row = [&](int t) { return x + t * int8_row_bytes(cols); };                                  \
        few_product<Levels>(static_cast<const Levels::Block*>(w), x_row, rows, cols, block - first, tokens, row, \
                            sums);                                                                               \
        if (threadIdx.x % single_lanes(cols) == 0 && row < rows) {                                               \
            _Pragma("unroll") for (int t = 0; t < FEW_TOKENS; ++t) {                                             \
                if (t < tokens) {                                                                                \
                    out[static_cast<size_t>(t) * rows + row] = sums[t];                                          \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
    }

// Which of the `count` picks name the matrix that pick `pick` does, in order, into `same`, and how many do, at most
// `FEW_TOKENS`; none where one before `pick` does.
// TODO: find them by two votes: 0.09 ms a pass less for 2 tokens of the mixed kernel on an A40.
__device__ __forceinline__ int same_picks(const unsigned* picks, int count, int pick, int (&same)[FEW_TOKENS]) {
    const unsigned named = picks[pick];
    int found = 0;
#pragma unroll
    for (int t = 0; t < FEW_TOKENS; ++t) {
        same[t] = pick;
    }
#pragma unroll 1
    for (int first = 0; first < count; first += 32) {
        const int i = first + threadIdx.x % 32;
        unsigned naming = __ballot_sync(0xffffffffu, i < count && picks[i] == named);
        for (; naming != 0 && found < FEW_TOKENS; naming &= naming - 1) {
            const int at = first + __ffs(naming) - 1;
            if (at < pick) {
                return 0;
            }
#pragma unroll
            for (int t = 0; t < FEW_TOKENS; ++t) {
                same[t] = t == found ? at : same[t];
            }
            ++found;
        }
    }
    return found;
}

// Tokens whose products a packed block adds up at once.
constexpr int PACKED_TOKENS = 4;

// The products of the block's rows of `w` with the int8 rows of the first `count` of `picks`, each into its pick's
// `rows` floats of `out`.
template <typename Levels, int TOKENS>
__device__ __forceinline__ void packed_products(const typename Levels::Block* w, const int (&picks)[PACKED_TOKENS],
                                                int count, const uint8_t* x, float* out, int rows, int cols,
                                                int x_stride, int per_row, int lanes) {
    const uint8_t* tokens[TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        tokens[t] = x + static_cast<size_t>(picks[t] / per_row) * x_stride;
    }
    int row;
    float sums[TOKENS];
    packed_product<Levels>(w, tokens, rows, cols, blockIdx.x, count, lanes, row, sums);
    if (threadIdx.x % lanes == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (t < count) {
                out[static_cast<size_t>(picks[t]) * rows + row] = sums[t];
            }
        }
    }
}

// Threads of a block of the packed picked kernels, timed against 256.
constexpr int PACKED_THREADS = 128;

// Blocks at once that the kernel of several tokens leaves registers for: nvcc's choice, or 1 where sums would spill.
template <typename Levels>
constexpr int PACKED_BLOCKS = 0;
template <>
constexpr int PACKED_BLOCKS<Iq4XsLevels> = 1;
template <>
constexpr int PACKED_BLOCKS<Q4KLevels> = 1;
template <>
constexpr int PACKED_BLOCKS<Q5KLevels> = 1;
template <>
constexpr int PACKED_BLOCKS<Q6KLevels> = 1;

// `packed_products` of `w` for the `naming` picks `same`, at most `FEW_TOKENS`, its rows decoded once for each four.
template <typename Levels>
__device__ __forceinline__ void shared_products(const typename Levels::Block* w, const int (&same)[FEW_TOKENS],
                                                int naming, const uint8_t* x, float* out, int rows, int cols,
                                                int x_stride, int per_row, int lanes) {
#pragma unroll 1
    for (int first = 0; first < naming; first += PACKED_TOKENS) {
        int four[PACKED_TOKENS];
#pragma unroll
        for (int t = 0; t < PACKED_TOKENS; ++t) {
            four[t] = first == 0 ? same[t] : same[PACKED_TOKENS + t];
        }
        const int left = naming - first;
        if (left == 1) {
            packed_products<Levels, 1>(w, four, 1, x, out, rows, cols, x_stride, per_row, lanes);
        } else if (left == 2) {
            packed_products<Levels, 2>(w, four, 2, x, out, rows, cols, x_stride, per_row, lanes);
        } else {
            packed_products<Levels, PACKED_TOKENS>(w, four, min(left, PACKED_TOKENS), x, out, rows, cols, x_stride,
                                                   per_row, lanes);
        }
    }
}

// As the single-token picked kernel, for picks of which at most `FEW_TOKENS` name a matrix, with `lanes` threads to a
// row: the first of the picks that name a matrix takes them all.
template <typename Levels>
__device__ __forceinline__ void picked_products(const typename Levels::Block* const* table, const unsigned* picks,
                                                const uint8_t* x, float* out, int rows, int cols, int x_stride,
                                                int per_row, int count, int span, int lanes) {
    const int m = blockIdx.y, pick = m % count;
    const typename Levels::Block* w = table[m / count * span + picks[pick]];
    if (w == nullptr) {
        return;
    }
    // TODO: fetch whole 128-byte lines for several tokens, up to 4% sooner in IQ3_S and Q3_K on an A40.
    int same[FEW_TOKENS];
    const int naming = same_picks(picks, count, pick, same);
    float* to = out + static_cast<size_t>(m - pick) * rows;
    shared_products<Levels>(w, same, naming, x, to, rows, cols, x_stride, per_row, lanes);
}

// `picked_products` for one token, whose picks each name a matrix: with registers for its products alone.
template <typename Levels>
__device__ __forceinline__ void picked_once(const typename Levels::Block* const* table, const unsigned* picks,
                                            const uint8_t* x, float* out, int rows, int cols, int x_stride,
                                            int per_row, int count, int span, int lanes) {
    const int m = blockIdx.y, pick = m % count;
    const typename Levels::Block* w = table[m / count * span + picks[pick]];
    if (w == nullptr) {
        return;
    }
    __builtin_assume(__isGlobal(w));
    const uint8_t* token[1] = {x + static_cast<size_t>(pick / per_row) * x_stride};
    int row;
    float sums[1];
    if constexpr (PACKED_AHEAD<Levels>) {
        packed_ahead<Levels>(w, token[0], rows, cols, blockIdx.x, lanes, row, sums[0]);
    } else {
        packed_product<Levels>(w, token, rows, cols, blockIdx.x, 1, lanes, row, sums);
    }
    if (threadIdx.x % lanes == 0 && row < rows) {
        out[static_cast<size_t>(m) * rows + row] = sums[0];
    }
}

// Whether packed picks of several tokens read the grid of `Levels` in 4 bits a value, as those of one token do.
template <typename Levels>
constexpr bool SEVERAL_IN_NIBBLES = true;
// TODO: build both forms and let yas time them: 4 bits take 2.4% less for 2 tokens and 2.6% more for 8 on a 2080 Ti.
template <>
constexpr bool SEVERAL_IN_NIBBLES<Iq3XxsLevels> = false;

// The levels that packed picks of `Levels` multiply by, `ONE` for a single token.
// TODO: read whole matrices so too: one token's of IQ2_XXS takes 15 to 24% less on a 2080 Ti, 2 to 5% more on an A40.
template <typename Levels, bool ONE>
struct PackedLevels {
    using Type = Levels;
};
template <template <typename> typename LevelsBy, bool ONE>
struct PackedLevels<LevelsBy<WholeGrids>, ONE> {
    static constexpr bool NIBBLES = ONE || SEVERAL_IN_NIBBLES<LevelsBy<WholeGrids>>;
    using Type = std::conditional_t<NIBBLES, LevelsBy<RankedGrids>, LevelsBy<WholeGrids>>;
};

// The products of the block's rows of `w`, matrix `at` of `all`, with the rows of `x` for it of `TOKENS` tokens from
// `first`: a token's rows for all matrices lie before the next one's, and its outputs too.
template <typename Levels, int TOKENS>
__device__ __forceinline__ void table_products(const typename Levels::Block* w, int at, int all, int first,
                                               const uint8_t* x, float* out, int rows, int cols, int x_stride,
                                               int lanes) {
    const auto place = [&](int t) { return static_cast<size_t>(first + t) * all + at; };
    const uint8_t* tokens[TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        tokens[t] = x + place(t) * x_stride;
    }
    int row;
    float sums[TOKENS];
    step_product<Levels>(w, tokens, rows, cols, blockIdx.x, lanes, row, sums);
    if (threadIdx.x % lanes == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            out[place(t) * rows + row] = sums[t];
        }
    }
}

// As `picked_products` where each of `tokens` tokens picks all of the table's matrices in their order, with a row for
// each, and a row of a matrix has a thread for every 64 columns. Each count of tokens has code of its own.
template <typename Levels>
__device__ __forceinline__ void whole_table(const typename Levels::Block* const* table, const uint8_t* x, float* out,
                                            int rows, int cols, int x_stride, int tokens, int lanes) {
    using Single = typename PackedLevels<Levels, true>::Type;
    using Several = typename PackedLevels<Levels, false>::Type;
    const int at = blockIdx.y, all = gridDim.y;
    const typename Levels::Block* w = table[at];
    if (w == nullptr) {
        return;
    }
    __builtin_assume(__isGlobal(w));
#pragma unroll 1
    for (int first = 0; first < tokens; first += PACKED_TOKENS) {
        switch (min(tokens - first, PACKED_TOKENS)) {
            case 1:
                table_products<Single, 1>(w, at, all, first, x, out, rows, cols, x_stride, lanes);
                break;
            case 2:
                table_products<Several, 2>(w, at, all, first, x, out, rows, cols, x_stride, lanes);
                break;
            case 3:
                table_products<Several, 3>(w, at, all, first, x, out, rows, cols, x_stride, lanes);
                break;
            default:
                table_products<Several, PACKED_TOKENS>(w, at, all, first, x, out, rows, cols, x_stride, lanes);
        }
    }
}

// The few-token kernels: `tokens` rows of `x`, at most `FEW_TOKENS`; the grouped one multiplies matrix `blockIdx.y`
// with each token's int8 row for it, a token's rows, `x_stride` bytes apart, and its outputs after another's.
// The spans one takes tiles as the grouped int8 kernels do, of at most `FEW_TOKENS` tokens. The picked ones are
// `picked_products` and `picked_once`, and the table one is `whole_table` with their arguments.
#define FEW_PRODUCTS(name, Levels)                                                                               \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32)                                              \
        int8_##name##_8(const Levels::Block* w, const uint8_t* x, float* out, int rows, int cols, int tokens) {  \
        few_products<Levels>(w, x, out, rows, cols, tokens);                                                     \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32)                                              \
        int8_grouped_##name##_8(Matrices matrices, const uint8_t* x, float* out, int rows, int cols,             \
                                int x_stride, int tokens) {                                                      \
        const int m = blockIdx.y, count = gridDim.y;                                                             \
        const auto* w = static_cast<const Levels::Block*>(matrices.pick(m));                                     \
        int row;                                                                                                 \
        float sums[FEW_TOKENS];                                                                                  \
        const auto x_row = [&](int t) { return x + static_cast<size_t>(t * count + m) * x_stride; };             \
        few_product<Levels>(w, x_row, rows, cols, blockIdx.x, tokens, row, sums);                                \
        if (threadIdx.x % single_lanes(cols) == 0 && row < rows) {                                               \
            _Pragma("unroll") for (int t = 0; t < FEW_TOKENS; ++t) {                                             \
                if (t < tokens) {                                                                                \
                    out[static_cast<size_t>(t * count + m) * rows + row] = sums[t];                              \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32)                                              \
        int8_spans_##name##_8(const Levels::Block* const* matrices, const int* tiles, const uint8_t* x,          \
                              const unsigned* x_rows, float* out, int rows, int cols) {                          \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        const Levels::Block* w = matrices[tile[0]];                                                              \
        const int first = tile[1], count = tile[2];                                                              \
        float* to = out + static_cast<size_t>(first) * rows;                                                     \
        const uint8_t* tokens[FEW_TOKENS];                                                                       \
        _Pragma("unroll") for (int t = 0; t < FEW_TOKENS; ++t) {                                                 \
            const int token = first + min(t, count - 1);                                                         \
            tokens[t] = x + (x_rows ? x_rows[token] : static_cast<size_t>(token)) * int8_row_bytes(cols);        \
        }                                                                                                        \
        /* One token's products take the single-token kernel's quicker steps. */                                 \
        if (count == 1) {                                                                                        \
            single_products<Levels>(w, tokens[0], to, rows, cols, blockIdx.x);                                   \
            return;                                                                                              \
        }                                                                                                        \
        int row;                                                                                                 \
        float sums[FEW_TOKENS];                                                                                  \
        const auto x_row = [&](int t) { return tokens[t]; };                                                     \
        few_product<Levels>(w, x_row, rows, cols, blockIdx.x, count, row, sums);                                 \
        if (threadIdx.x % single_lanes(cols) == 0 && row < rows) {                                               \
            _Pragma("unroll") for (int t = 0; t < FEW_TOKENS; ++t) {                                             \
                if (t < count) {                                                                                 \
                    to[static_cast<size_t>(t) * rows + row] = sums[t];                                           \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(PACKED_THREADS, PACKED_BLOCKS<Levels>)                          \
        int8_picked_##name##_8(const Levels::Block* const* table, const unsigned* picks, const uint8_t* x,       \
                               float* out, int rows, int cols, int x_stride, int per_row, int count, int span,   \
                               int lanes) {                                                                      \
        picked_products<typename PackedLevels<Levels, false>::Type>(table, picks, x, out, rows, cols, x_stride,  \
                                                                    per_row, count, span, lanes);                \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(PACKED_THREADS, 1)                                              \
        int8_picked_##name##_packed_1(const Levels::Block* const* table, const unsigned* picks,                  \
                                      const uint8_t* x, float* out, int rows, int cols, int x_stride,            \
                                      int per_row, int count, int span, int lanes) {                             \
        picked_once<typename PackedLevels<Levels, true>::Type>(table, picks, x, out, rows, cols, x_stride,       \
                                                               per_row, count, span, lanes);                     \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(PACKED_THREADS, 1)                                              \
        int8_table_##name##_8(const Levels::Block* const* table, const unsigned*, const uint8_t* x, float* out,  \
                              int rows, int cols, int x_stride, int, int count, int, int lanes) {                \
        const int tokens = count / static_cast<int>(gridDim.y);                                                  \
        whole_table<Levels>(table, x, out, rows, cols, x_stride, tokens, lanes);                                 \
    }

FEW_PRODUCTS(iq2_xxs, Iq2XxsLevels)
FEW_PRODUCTS(iq2_xs, Iq2XsLevels)
FEW_PRODUCTS(iq1_m, Iq1MLevels)
FEW_PRODUCTS(q2_k, Q2KLevels)
FEW_PRODUCTS(q3_k, Q3KLevels)
FEW_PRODUCTS(q4_k, Q4KLevels)
FEW_PRODUCTS(q5_k, Q5KLevels)
FEW_PRODUCTS(q6_k, Q6KLevels)
FEW_PRODUCTS(q8_0, Q8_0Levels)
FEW_PRODUCTS(q8_f32, Q8F32Levels)
FEW_PRODUCTS(t4_k, T4KLevels)
FEW_PRODUCTS(t5_k, T5KLevels)
FEW_PRODUCTS(mxfp4, Mxfp4Levels)
FEW_PRODUCTS(nvfp4, Nvfp4Levels)
FEW_PRODUCTS(iq3_xxs, Iq3XxsLevels)
FEW_PRODUCTS(iq1_s, Iq1SLevels)
FEW_PRODUCTS(iq3_s, Iq3SLevels)
FEW_PRODUCTS(iq2_s, Iq2SLevels)
FEW_PRODUCTS(iq4_nl, Iq4NlLevels)
FEW_PRODUCTS(iq4_xs, Iq4XsLevels)
FEW_PRODUCTS(q4_0, Q4_0Levels)
FEW_PRODUCTS(q4_1, Q4_1Levels)
FEW_PRODUCTS(q5_0, Q5_0Levels)
FEW_PRODUCTS(q5_1, Q5_1Levels)
FEW_PRODUCTS(q2_0, Q2_0Levels)
FEW_PRODUCTS(s8_k, S8KLevels)
FEW_PRODUCTS(s6_k, S6KLevels)
FEW_PRODUCTS(s3_k, S3KLevels)
FEW_PRODUCTS(s2_e8p, S2E8PLevels)

SINGLE_PRODUCTS(iq2_xxs, Iq2XxsLevels)
SINGLE_PRODUCTS(iq2_xs, Iq2XsLevels)
SINGLE_PRODUCTS(iq1_m, Iq1MLevels)
SINGLE_PRODUCTS(q2_k, Q2KLevels)
SINGLE_PRODUCTS(q3_k, Q3KLevels)
SINGLE_PRODUCTS(q4_k, Q4KLevels)
SINGLE_PRODUCTS(q5_k, Q5KLevels)
SINGLE_PRODUCTS(q6_k, Q6KLevels)
SINGLE_PRODUCTS(q8_0, Q8_0Levels)
SINGLE_PRODUCTS(q8_f32, Q8F32Levels)
SINGLE_PRODUCTS(t4_k, T4KRowLevels)
SINGLE_PRODUCTS(t5_k, T5KRowLevels)
SINGLE_PRODUCTS(mxfp4, Mxfp4Levels)
SINGLE_PRODUCTS(nvfp4, Nvfp4Levels)
SINGLE_PRODUCTS(iq3_xxs, Iq3XxsLevels)
SINGLE_PRODUCTS(iq1_s, Iq1SLevels)
SINGLE_PRODUCTS(iq3_s, Iq3SLevels)
SINGLE_PRODUCTS(iq2_s, Iq2SLevels)
SINGLE_PRODUCTS(iq4_nl, Iq4NlLevels)
SINGLE_PRODUCTS(iq4_xs, Iq4XsLevels)
SINGLE_PRODUCTS(q4_0, Q4_0Levels)
SINGLE_PRODUCTS(q4_1, Q4_1Levels)
SINGLE_PRODUCTS(q5_0, Q5_0Levels)
SINGLE_PRODUCTS(q5_1, Q5_1Levels)
SINGLE_PRODUCTS(q2_0, Q2_0Levels)
SINGLE_PRODUCTS(s8_k, S8KLevels)
SINGLE_PRODUCTS(s6_k, S6KLevels)
SINGLE_PRODUCTS(s3_k, S3KLevels)
SINGLE_PRODUCTS(s2_e8p, S2E8PLevels)

// Blocks of `picked_rounds` that a multiprocessor has registers for.
constexpr int ROUNDS_AT_ONCE = 4;

// As the single-token picked kernel, a block taking the rows of `rounds` of its blocks in turn, its token staged once.
template <typename Levels>
__device__ __forceinline__ void picked_rounds(const typename Levels::Block* const* table, const unsigned* picks,
                                              const uint8_t* x, float* out, int rows, int cols, int x_stride,
                                              int per_row, int count, int span, int rounds) {
    const int m = blockIdx.y, pick = m % count;
    const typename Levels::Block* w = table[m / count * span + picks[pick]];
    if (w == nullptr) {
        return;
    }
    const uint8_t* token = x + static_cast<size_t>(pick / per_row) * x_stride;
    __shared__ int4 staged[STAGED_COLS / 16];
    const bool staging = cols <= STAGED_COLS;
    if (staging) {
        stage_levels(token, cols, staged);
    }
#pragma unroll 1
    for (int round = 0; round < rounds; ++round) {
        int row;
        const float sum =
            staged_product<Levels>(w, token, staged, staging, rows, cols, blockIdx.x * rounds + round, row);
        if (threadIdx.x % single_lanes(cols) == 0 && row < rows) {
            out[static_cast<size_t>(m) * rows + row] = sum;
        }
    }
}

#define PICKED_ROUNDS(name, Levels)                                                                              \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32, ROUNDS_AT_ONCE)                              \
        int8_picked_##name##_rounds(const Levels::Block* const* table, const unsigned* picks, const uint8_t* x,  \
                                    float* out, int rows, int cols, int x_stride, int per_row, int count,        \
                                    int span, int rounds) {                                                      \
        picked_rounds<Levels>(table, picks, x, out, rows, cols, x_stride, per_row, count, span, rounds);         \
    }

PICKED_ROUNDS(iq2_xxs, Iq2XxsLevels)
PICKED_ROUNDS(iq2_xs, Iq2XsLevels)
PICKED_ROUNDS(iq1_m, Iq1MLevels)
PICKED_ROUNDS(iq3_xxs, Iq3XxsLevels)
PICKED_ROUNDS(iq1_s, Iq1SLevels)
PICKED_ROUNDS(iq3_s, Iq3SLevels)
PICKED_ROUNDS(iq2_s, Iq2SLevels)

// The levels that the tiles of 32 tokens of many matrices decode by on `Arch`: `Levels`, or what `Arch` names for them.
template <typename Arch, typename Levels>
struct ManyLevels {
    using Type = Levels;
};

// The int8 kernels of several tokens on the tensor cores of `Arch`. Each tile of the grouped kernels is three ints:
// the matrix of `matrices`, its first token and its count; token `i` reads int8 row `x_rows[i]` of `x`, or row `i`
// without a list. The others take a part of `steps` steps of 128 columns a block, part `blockIdx.z + part`, into
// their part of `out`, `tokens` outputs of the rows each; with `sum`, added to the parts before it there. Their
// blocks take the tiles that `block_tiles` gives for `group`.
// TODO: time the grouped kernels, `half_grouped_*` and `int8_whole_*` too, by an expert's tiles of one row tile.
// TODO: a form by `ldmatrix` of the tiles of 32 tokens, for yas to time: 8% less to 9% more on an A40, by type and shape.
#define INT8_PRODUCTS(Arch, name, Levels)                                                                        \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_##name(const Levels::Block* w, const uint8_t* x, float* out, int rows, int cols, int tokens,        \
                    int steps, int part, int sum, int group) {                                                   \
        const BlockTiles at = block_tiles(group);                                                                \
        const int first = at.tokens * 128, step = (blockIdx.z + part) * steps;                                   \
        int8_products<Arch, Levels, 128>(w, x, nullptr, out + blockIdx.z * static_cast<size_t>(tokens) * rows,   \
                                         rows, cols, at.rows * Arch::ROWS, first, min(128, tokens - first),      \
                                         step, min(step + steps, cols / 128), sum ? part : -1);                  \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_##name##_32(const Levels::Block* w, const uint8_t* x, float* out, int rows, int cols, int tokens,   \
                         int steps, int part, int sum, int group) {                                              \
        const BlockTiles at = block_tiles(group);                                                                \
        const int first = at.tokens * 32, step = (blockIdx.z + part) * steps;                                    \
        int8_products<Arch, Levels, 32>(w, x, nullptr, out + blockIdx.z * static_cast<size_t>(tokens) * rows,    \
                                        rows, cols, at.rows * Arch::ROWS, first, min(32, tokens - first), step,  \
                                        min(step + steps, cols / 128), sum ? part : -1);                         \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_grouped_##name(const Levels::Block* const* matrices, const int* tiles, const uint8_t* x,            \
                            const unsigned* x_rows, float* out, int rows, int cols) {                            \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        int8_products<Arch, ManyLevels<Arch, Levels>::Type, 32>(matrices[tile[0]], x, x_rows, out, rows, cols,   \
                                                                blockIdx.x * Arch::ROWS, tile[1], tile[2], 0,    \
                                                                cols / 128);                                     \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_grouped_##name##_128(const Levels::Block* const* matrices, const int* tiles, const uint8_t* x,      \
                                  const unsigned* x_rows, float* out, int rows, int cols) {                      \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        int8_products<Arch, Levels, 128>(matrices[tile[0]], x, x_rows, out, rows, cols, blockIdx.x * Arch::ROWS, \
                                         tile[1], tile[2], 0, cols / 128);                                       \
    }

// `int8_<name>` and `int8_grouped_<name>_128` with their fragments loaded by `ldmatrix`: the same bits, sooner or later
// by type, shape and card.
#define INT8_LDMATRIX_PRODUCTS(Arch, name, Levels)                                                               \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_##name##_ldmatrix(const Levels::Block* w, const uint8_t* x, float* out, int rows, int cols,         \
                               int tokens, int steps, int part, int sum, int group) {                            \
        const BlockTiles at = block_tiles(group);                                                                \
        const int first = at.tokens * 128, step = (blockIdx.z + part) * steps;                                   \
        int8_products<Arch, Levels, 128, true>(                                                                  \
            w, x, nullptr, out + blockIdx.z * static_cast<size_t>(tokens) * rows, rows, cols,                    \
            at.rows * Arch::ROWS, first, min(128, tokens - first), step, min(step + steps, cols / 128),          \
            sum ? part : -1);                                                                                    \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_grouped_##name##_128_ldmatrix(const Levels::Block* const* matrices, const int* tiles,               \
                                           const uint8_t* x, const unsigned* x_rows, float* out, int rows,       \
                                           int cols) {                                                           \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        int8_products<Arch, Levels, 128, true>(matrices[tile[0]], x, x_rows, out, rows, cols,                    \
                                               blockIdx.x * Arch::ROWS, tile[1], tile[2], 0, cols / 128);        \
    }

// `int8_grouped_<name>_128` and `int8_grouped_<name>_128_ldmatrix` for experts whose activation is the squared ReLU: the
// products, a whole number of 128 rows, go on as the int8 rows that `activate_squared` makes of them.
// TODO: the same for tiles of 32 tokens, `int8_experts_few_*`, `int8_whole_*`, `half_grouped_*` and shared experts.
// TODO: a block of 64 rows of a gate and 64 of its up for SwiGLU: 13% under both and `activate`, 512 x 2,048 on an A40.
#define INT8_SQUARED_KERNEL(Arch, kernel, Levels, BY_LDMATRIX)                                                   \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        kernel(const Levels::Block* const* matrices, const int* tiles, const uint8_t* x, const unsigned* x_rows, \
               int rows, int cols, const float* weights, float limit, uint8_t* plain, uint8_t* rotated,          \
               const unsigned* taken) {                                                                          \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        int8_products<Arch, Levels, 128, BY_LDMATRIX>(matrices[tile[0]], x, x_rows, nullptr, rows, cols,         \
                                                      blockIdx.x * Arch::ROWS, tile[1], tile[2], 0, cols / 128,  \
                                                      -1, SquaredSums{weights, limit, plain, rotated, taken});   \
    }
#define INT8_SQUARED_PRODUCTS(Arch, name, Levels)                               \
    INT8_SQUARED_KERNEL(Arch, int8_grouped_##name##_128_squared, Levels, false) \
    INT8_SQUARED_KERNEL(Arch, int8_grouped_##name##_128_ldmatrix_squared, Levels, true)

// The kernels above for every type that experts multiply in tiles on each architecture; Q2_K, Q3_K, Q6_K and NVFP4 have
// a scale for 16 levels, half of what a fragment by `ldmatrix` holds.
// TODO: T4_K and T5_K, once a file has experts of them.
#define INT8_SQUARED_TYPES(Arch)                                               \
    INT8_SQUARED_KERNEL(Arch, int8_grouped_q2_k_128_squared, Q2KLevels, false) \
    INT8_SQUARED_KERNEL(Arch, int8_grouped_q3_k_128_squared, Q3KLevels, false) \
    INT8_SQUARED_KERNEL(Arch, int8_grouped_q6_k_128_squared, Q6KLevels, false) \
    INT8_SQUARED_KERNEL(Arch, int8_grouped_nvfp4_128_squared, Nvfp4Levels, false) \
    INT8_SQUARED_PRODUCTS(Arch, q4_k, Q4KLevels)                               \
    INT8_SQUARED_PRODUCTS(Arch, q5_k, Q5KLevels)                               \
    INT8_SQUARED_PRODUCTS(Arch, q8_0, Q8_0Levels)                              \
    INT8_SQUARED_PRODUCTS(Arch, q8_f32, Q8F32Levels)                           \
    INT8_SQUARED_PRODUCTS(Arch, mxfp4, Mxfp4Levels)                            \
    INT8_SQUARED_PRODUCTS(Arch, iq3_s, Iq3SLevels)                             \
    INT8_SQUARED_PRODUCTS(Arch, iq4_nl, Iq4NlLevels)                           \
    INT8_SQUARED_PRODUCTS(Arch, iq4_xs, Iq4XsLevels)                           \
    INT8_SQUARED_PRODUCTS(Arch, q4_0, Q4_0Levels)                              \
    INT8_SQUARED_PRODUCTS(Arch, q4_1, Q4_1Levels)                              \
    INT8_SQUARED_PRODUCTS(Arch, q5_0, Q5_0Levels)                              \
    INT8_SQUARED_PRODUCTS(Arch, q5_1, Q5_1Levels)                              \
    INT8_SQUARED_PRODUCTS(Arch, q2_0, Q2_0Levels)                              \
    INT8_SQUARED_PRODUCTS(Arch, s8_k, S8KLevels)                               \
    INT8_SQUARED_PRODUCTS(Arch, s6_k, S6KLevels)                               \
    INT8_SQUARED_PRODUCTS(Arch, s3_k, S3KLevels)                               \
    INT8_SQUARED_PRODUCTS(Arch, s2_e8p, S2E8PLevels)

// `INT8_LDMATRIX_PRODUCTS` for every type with a scale for 32 levels, as many as a fragment by `ldmatrix` holds.
#define INT8_LDMATRIX_TYPES(Arch)                       \
    INT8_LDMATRIX_PRODUCTS(Arch, iq2_xxs, Iq2XxsLevels) \
    INT8_LDMATRIX_PRODUCTS(Arch, q4_k, Q4KLevels)       \
    INT8_LDMATRIX_PRODUCTS(Arch, q5_k, Q5KLevels)       \
    INT8_LDMATRIX_PRODUCTS(Arch, q8_0, Q8_0Levels)      \
    INT8_LDMATRIX_PRODUCTS(Arch, q8_f32, Q8F32Levels)   \
    INT8_LDMATRIX_PRODUCTS(Arch, t4_k, T4KLevels)       \
    INT8_LDMATRIX_PRODUCTS(Arch, t5_k, T5KLevels)       \
    INT8_LDMATRIX_PRODUCTS(Arch, mxfp4, Mxfp4Levels)    \
    INT8_LDMATRIX_PRODUCTS(Arch, iq3_xxs, Iq3XxsLevels) \
    INT8_LDMATRIX_PRODUCTS(Arch, iq1_s, Iq1SLevels)     \
    INT8_LDMATRIX_PRODUCTS(Arch, iq3_s, Iq3SLevels)     \
    INT8_LDMATRIX_PRODUCTS(Arch, iq4_nl, Iq4NlLevels)   \
    INT8_LDMATRIX_PRODUCTS(Arch, iq4_xs, Iq4XsLevels)   \
    INT8_LDMATRIX_PRODUCTS(Arch, q4_0, Q4_0Levels)      \
    INT8_LDMATRIX_PRODUCTS(Arch, q4_1, Q4_1Levels)      \
    INT8_LDMATRIX_PRODUCTS(Arch, q5_0, Q5_0Levels)      \
    INT8_LDMATRIX_PRODUCTS(Arch, q5_1, Q5_1Levels)      \
    INT8_LDMATRIX_PRODUCTS(Arch, q2_0, Q2_0Levels)      \
    INT8_LDMATRIX_PRODUCTS(Arch, s8_k, S8KLevels)       \
    INT8_LDMATRIX_PRODUCTS(Arch, s6_k, S6KLevels)       \
    INT8_LDMATRIX_PRODUCTS(Arch, s3_k, S3KLevels)       \
    INT8_LDMATRIX_PRODUCTS(Arch, s2_e8p, S2E8PLevels)

// Bytes of shared memory a launch gives a block of `int8_<name>_256`: the tiles of a type with a scale every 16
// columns.
constexpr int INT8_WIDER_SHARED = 63488;

// `int8_<name>` in tiles of 256 tokens: a block of 16 warps that has its multiprocessor alone and reads a step of the
// matrix once for twice the tokens.
#define INT8_WIDER_PRODUCTS(Arch, name, Levels)                                                                  \
    static_assert(INT8_TILE_BYTES<Levels, 256> <= INT8_WIDER_SHARED, "the tiles fit the launch's shared memory");  \
    extern "C" __global__ void __launch_bounds__(512, 1)                                                         \
        int8_##name##_256(const Levels::Block* w, const uint8_t* x, float* out, int rows, int cols, int tokens,  \
                          int steps, int part, int sum, int group) {                                             \
        const BlockTiles at = block_tiles(group);                                                                \
        const int first = at.tokens * 256, step = (blockIdx.z + part) * steps;                                   \
        int8_products<Arch, Levels, 256>(w, x, nullptr, out + blockIdx.z * static_cast<size_t>(tokens) * rows,   \
                                         rows, cols, at.rows * Arch::ROWS, first, min(256, tokens - first),      \
                                         step, min(step + steps, cols / 128), sum ? part : -1);                  \
    }

// `INT8_WIDER_PRODUCTS` for every type that launches of many tokens multiply in tiles rather than decoded to f16.
// TODO: a form by `ldmatrix` of these tiles, for yas to time.
// TODO: the tiles of many matrices in 256 tokens too: S8_K's took 14 to 17% less on a 2080 Ti, Q4_K's in 192 8 to 9%.
#define INT8_WIDER_TYPES(Arch)                       \
    INT8_WIDER_PRODUCTS(Arch, iq2_xxs, Iq2XxsLevels) \
    INT8_WIDER_PRODUCTS(Arch, iq2_xs, Iq2XsLevels)   \
    INT8_WIDER_PRODUCTS(Arch, iq1_m, Iq1MLevels)     \
    INT8_WIDER_PRODUCTS(Arch, mxfp4, Mxfp4Levels)    \
    INT8_WIDER_PRODUCTS(Arch, iq3_xxs, Iq3XxsLevels) \
    INT8_WIDER_PRODUCTS(Arch, iq1_s, Iq1SLevels)     \
    INT8_WIDER_PRODUCTS(Arch, iq3_s, Iq3SLevels)     \
    INT8_WIDER_PRODUCTS(Arch, iq2_s, Iq2SLevels)     \
    INT8_WIDER_PRODUCTS(Arch, iq4_nl, Iq4NlLevels)   \
    INT8_WIDER_PRODUCTS(Arch, s8_k, S8KLevels)       \
    INT8_WIDER_PRODUCTS(Arch, s6_k, S6KLevels)       \
    INT8_WIDER_PRODUCTS(Arch, s3_k, S3KLevels)       \
    INT8_WIDER_PRODUCTS(Arch, s2_e8p, S2E8PLevels)

// Copies the `count` rows of `from` that `rows` names, `width` bytes each, into `to` in the list's order. A thread
// a byte.
extern "C" __global__ void gather_row_bytes(const uint8_t* from, const unsigned* rows, uint8_t* to, int count,
                                            int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(count) * width) {
        to[i] = from[static_cast<size_t>(rows[i / width]) * width + i % width];
    }
}

// f16 products of a chunk's tokens on the tensor cores, with each weight's scales folded in.

// Block of 256 threads: each thread converts eight floats of `x` to f16, `n` of them in all.
extern "C" __global__ void __launch_bounds__(256) to_half(__half* out, const float* x, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n) {
        const float4 a = *reinterpret_cast<const float4*>(x + i), b = *reinterpret_cast<const float4*>(x + i + 4);
        const __half2 h[4] = {__floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w), __floats2half2_rn(b.x, b.y),
                              __floats2half2_rn(b.z, b.w)};
        *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<const uint4*>(h);
    } else {
        for (size_t k = i; k < n; ++k) {
            out[k] = __float2half_rn(x[k]);
        }
    }
}

// Two floats as the f16 pair of a 32-bit register, the first in the low half.
__device__ __forceinline__ uint32_t half_pair(float low, float high) {
    const __half2 pair = __floats2half2_rn(low, high);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

// Offset in halves of chunk `c` of row `r` in a 64-column tile, swapped by row to spread banks.
__device__ __forceinline__ int swizzled(int r, int c) {
    return r * 64 + ((c ^ (r % 8)) * 8);
}

// Block (`Arch::ROWS` rows, `TOKENS` tokens) of 8 warps: products of the rows with the tokens' f16 rows in `x`,
// rows `x_rows` names when given, 64 columns a step, decoded to f16 in shared memory and multiplied in f32.
template <ByFragments Arch, typename Levels, int TOKENS>
__device__ __forceinline__ void half_products(const typename Levels::Block* w, const __half* x,
                                              const unsigned* x_rows, float* out, int rows, int cols,
                                              int first_token, int count) {
    constexpr int ROWS = Arch::ROWS, M_TILES = TOKENS == 32 ? 2 : 4, N_TILES = TOKENS == 32 ? 2 : 4;
    static_assert(ROWS == 128, "the warps' tiles cover 128 rows");
    constexpr int STAGED = Levels::STAGED, CHUNKS = STAGED / 8;
    __shared__ __align__(16) __half xs[TOKENS * 64], ws[ROWS * 64];
    __shared__ __align__(16) uint8_t staged[STAGED > 0 ? ROWS * STAGED : 16];
    __shared__ __align__(16) typename Levels::Entry table[Levels::ENTRIES];
    const int first_row = blockIdx.x * ROWS, steps = cols / 64;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = TOKENS == 32 ? 0 : (warp / 4) * 64, wn = TOKENS == 32 ? warp * 16 : (warp % 4) * 32;
    const size_t row_blocks = cols / Levels::VALUES;
    // TODO: time other rows of the matrix past its end: 0.6 to 4.7% slower in `int8_products` .
    const auto row_bytes = [&](int r) {
        return reinterpret_cast<const uint8_t*>(w + static_cast<size_t>(min(first_row + r, rows - 1)) * row_blocks);
    };
    const auto stage_x = [&](int step) {
        for (int i = threadIdx.x; i < TOKENS * 8; i += blockDim.x) {
            const int r = i / 8, c = i % 8;
            const int token = first_token + min(r, count - 1);
            const __half* from = x + (x_rows ? x_rows[token] : static_cast<size_t>(token)) * cols + step * 64 + c * 8;
            Arch::copy_16(xs + swizzled(r, c), from, r < count ? 16 : 0);
        }
    };
    // Copies a step's bytes of `STAGED` types to shared memory, while the warps multiply the last.
    const auto stage_w = [&](int step) {
        if constexpr (STAGED > 0) {
            for (int i = threadIdx.x; i < ROWS * CHUNKS; i += blockDim.x) {
                const int r = i / CHUNKS, c = i % CHUNKS;
                Arch::copy_8(staged + r * STAGED + 8 * c, row_bytes(r) + Levels::staged_from(step * 64, c));
            }
        }
    };
    // Each lane's row of the ldmatrix tiles, tokens for A and matrix rows for B, and its chunks' swaps.
    const __half* a_at = xs + (wm + lane % 16) * 64;
    const __half* b_at = ws + (wn + (lane / 16) * 8 + lane % 8) * 64;
    const int a_chunk = lane / 16, b_chunk = (lane / 8) % 2, swap = lane % 8;
    float acc[M_TILES][N_TILES][4] = {};
    Levels::fill(table);
    stage_w(0);
    for (int step = 0; step < steps; ++step) {
        Arch::copies_landed();
        __syncthreads();
        // The tokens' copies land while the rows decode.
        stage_x(step);
        // Two threads to a row, each decoding half the step's values.
        const int row = threadIdx.x / 2, part = threadIdx.x % 2;
        uint32_t h[16];
        const uint8_t* bytes = STAGED > 0 ? staged + row * STAGED : row_bytes(row);
        Levels::decode_halves(bytes, step * 64 + 32 * part, table, h);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            *reinterpret_cast<uint4*>(ws + swizzled(row, 4 * part + c)) =
                make_uint4(h[4 * c], h[4 * c + 1], h[4 * c + 2], h[4 * c + 3]);
        }
        Arch::copies_landed();
        __syncthreads();
        if (step + 1 < steps) {
            stage_w(step + 1);
        }
        if (wm < count) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b[N_TILES / 2][4];
#pragma unroll
                for (int p = 0; p < N_TILES / 2; ++p) {
                    Arch::ldmatrix_x4(b[p], b_at + p * 16 * 64 + (((2 * kk + b_chunk) ^ swap) * 8));
                }
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint32_t a[4];
                    Arch::ldmatrix_x4(a, a_at + mt * 16 * 64 + (((2 * kk + a_chunk) ^ swap) * 8));
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        Arch::mma_f16(acc[mt][nt], a, b[nt / 2][2 * (nt % 2)], b[nt / 2][2 * (nt % 2) + 1]);
                    }
                }
            }
        }
    }
    const int g = lane / 4, t = lane % 4;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = wm + mt * 16 + g + 8 * (i / 2), n = first_row + wn + nt * 8 + 2 * t + i % 2;
                if (r < count && n < rows) {
                    out[static_cast<size_t>(first_token + r) * rows + n] = acc[mt][nt][i];
                }
            }
        }
    }
}

// Grouped as the int8 kernels are, token `i` of a tile reading f16 row `x_rows[i]` of `x`, or row `i`.
#define HALF_PRODUCTS(Arch, name, Levels)                                                                        \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        half_grouped_##name(const Levels::Block* const* matrices, const int* tiles, const __half* x,              \
                            const unsigned* x_rows, float* out, int rows, int cols) {                            \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        half_products<Arch, Levels, 32>(matrices[tile[0]], x, x_rows, out, rows, cols, tile[1], tile[2]);        \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        half_grouped_##name##_128(const Levels::Block* const* matrices, const int* tiles, const __half* x,        \
                                  const unsigned* x_rows, float* out, int rows, int cols) {                      \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        half_products<Arch, Levels, 128>(matrices[tile[0]], x, x_rows, out, rows, cols, tile[1], tile[2]);       \
    }

// Dense f16 products: each matrix decoded to f16 once, then multiplied with all the tokens.

// A matrix's rows as f16 with their scales applied, a thread to 64 values: row `i / (cols / 64)`.
template <typename Levels>
__device__ __forceinline__ void decode_to_half(const typename Levels::Block* w, __half* out, int rows, int cols) {
    const int per_row = cols / 64;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * per_row) {
        return;
    }
    const int row = static_cast<int>(i / per_row), col = static_cast<int>(i % per_row) * 64;
    int q[16];
    float d[64 / Levels::SCALE], m[64 / Levels::SCALE];
    Levels::decode(w + static_cast<size_t>(row) * (cols / Levels::VALUES), col, q, d, m);
    uint4* to = reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * cols + col);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t h[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = 2 * c + j, g = 4 * i / Levels::SCALE;
            float v[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float level = static_cast<float>(static_cast<int8_t>(q[i] >> (8 * k)));
                v[k] = Levels::MINIMUMS ? fmaf(d[g], level, -m[g]) : d[g] * level;
            }
            h[2 * j] = half_pair(v[0], v[1]);
            h[2 * j + 1] = half_pair(v[2], v[3]);
        }
        to[c] = make_uint4(h[0], h[1], h[2], h[3]);
    }
}

// A stored value as a float, from an f32, an f16 or a bf16 one.
__device__ __forceinline__ float stored_float(float value) { return value; }
__device__ __forceinline__ float stored_float(__half value) { return __half2float(value); }
__device__ __forceinline__ float stored_float(uint16_t value) { return from_bf16(value); }

// Writes the floats of the matrix `w` as f16 rows to `out`, 64 values a thread, two at a time beside its neighbours'.
template <typename Value>
__device__ __forceinline__ void floats_to_half(const Value* w, __half* out, int rows, int cols) {
    const size_t pairs = static_cast<size_t>(rows) * cols / 2;
    for (int c = 0; c < 32; ++c) {
        const size_t pair = (static_cast<size_t>(blockIdx.x) * 32 + c) * blockDim.x + threadIdx.x;
        if (pair < pairs) {
            reinterpret_cast<uint32_t*>(out)[pair] =
                half_pair(stored_float(w[2 * pair]), stored_float(w[2 * pair + 1]));
        }
    }
}

#define FLOATS_TO_HALF(name, Value)                                                                              \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        decode_half_##name(const Value* w, __half* out, int rows, int cols) {                                    \
        floats_to_half<Value>(w, out, rows, cols);                                                               \
    }

// Writes a matrix of 8-bit values as f16 rows to `out`, 64 values a thread, four at a time beside its neighbours';
// `decode(four, v)` gives those four.
__device__ __forceinline__ void bytes_to_half(const auto& decode, __half* out, int rows, int cols) {
    const size_t fours = static_cast<size_t>(rows) * cols / 4;
    for (int c = 0; c < 16; ++c) {
        const size_t four = (static_cast<size_t>(blockIdx.x) * 16 + c) * blockDim.x + threadIdx.x;
        if (four < fours) {
            float v[4];
            decode(four, v);
            reinterpret_cast<uint2*>(out)[four] = make_uint2(half_pair(v[0], v[1]), half_pair(v[2], v[3]));
        }
    }
}

// `decode_half_name` of BYTES_KERNEL's types.
#define BYTES_TO_HALF(name, Block, PER)                                                                          \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        decode_half_##name(const Block* w, __half* out, int rows, int cols) {                                    \
        const auto decode = [=](size_t four, float (&v)[4]) {                                                    \
            name(w + four / (PER / 4), static_cast<int>(four % (PER / 4)) * 4, v);                               \
        };                                                                                                       \
        bytes_to_half(decode, out, rows, cols);                                                                  \
    }

#define DECODE_TO_HALF(name, Levels)                                                                             \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        decode_half_##name(const Levels::Block* w, __half* out, int rows, int cols) {                            \
        decode_to_half<Levels>(w, out, rows, cols);                                                              \
    }

#define HALF_GEMM(Arch)                                                                                          \
    extern "C" __global__ void __launch_bounds__(128, 2)                                                         \
        half_gemm(const __half* w, const __half* x, HalfOuts of, int all, int cols, int tokens) {                \
        half_gemm_block<Arch>(w, x, of, all, cols, tokens);                                                      \
    }

// Int8 products of whole IQ blocks on the tensor cores. A row's sums of 32 columns stay in int32 with the sub-blocks'
// scales and take the block's once a stage, or with `TILE_SUMS` join in float a scale at a time, as in the int8 tiles.

// Rows and tokens of a block of the whole-block kernels, and the columns of a stage.
constexpr int WHOLE_ROWS = 128, WHOLE_TOKENS = 64, WHOLE_COLS = 128;

// Bytes of shared memory a block of the whole-block kernels takes, half of what a multiprocessor of `Arch` gives.
template <Architecture Arch>
constexpr int WHOLE_SHARED = Arch::STAGES * 16 * 1024;

// The magnitudes 8, 25 and 43 of the IQ2 grids as bytes 0 to 2, negated as bytes 4 to 6, for `__byte_perm`.
constexpr uint32_t IQ2_POSITIVE = 0x002B1908u, IQ2_NEGATIVE = 0x00D5E7F8u;

// IQ1_M's levels 8 g + 1 and 8 g - 1 for grid values g of -1, 0 and 1, as bytes 0 to 2 and 4 to 6.
constexpr uint32_t IQ1_POSITIVE = 0x000901F9u, IQ1_NEGATIVE = 0x0007FFF7u;

// The 32 bits from `at`, which is 2-byte aligned.
__device__ __forceinline__ uint32_t word_at(const uint8_t* at) {
    const uint16_t* halves = reinterpret_cast<const uint16_t*>(at);
    return halves[0] | static_cast<uint32_t>(halves[1]) << 16;
}

// An IQ2 grid as codes, a nibble to each value: the index of its magnitude among 8, 25 and 43.
template <int ENTRIES>
__device__ void iq2_codes(const uint64_t* grid, uint32_t* codes) {
    for (int i = threadIdx.x; i < ENTRIES; i += blockDim.x) {
        const uint64_t entry = grid[i];
        uint32_t code = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t magnitude = (entry >> (8 * k)) & 0xFF;
            code |= ((magnitude > 8) + (magnitude > 25)) << (4 * k);
        }
        codes[i] = code;
    }
}

// Each seven IQ2 sign bits with their parity, a bit to each value's nibble at bit 2, which picks the negated byte.
__device__ void iq2_signs(uint32_t* signs) {
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const uint32_t bits = with_parity(i);
        uint32_t spread = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            spread |= ((bits >> k) & 1) << (4 * k + 2);
        }
        signs[i] = spread;
    }
}

// Four levels of an IQ2 grid entry: `codes` and `signs` point at the halves of their tables' words this thread reads.
__device__ __forceinline__ uint32_t iq2_levels(const uint16_t* codes, const uint16_t* signs, uint32_t index,
                                               uint32_t sign_bits) {
    return __byte_perm(IQ2_POSITIVE, IQ2_NEGATIVE, codes[2 * index] | signs[2 * sign_bits]);
}

// Each whole-block decoder gives, for a block of a row in shared memory and the four groups of 32 columns of half `h`
// of it, the row's levels at the columns of thread `t`'s fragments, the integer scales of each group's halves, and
// the block's scale over 8: value = scale * s * level.

// The levels of an IQ2 group of 32 columns from its 2-byte aligned bytes `q`: four grid indices, then a word of signs.
__device__ __forceinline__ void iq2_xxs_group(const uint8_t* q, int t, const uint16_t* codes, const uint16_t* signs,
                                              uint32_t& low, uint32_t& high, int& s) {
    const uint16_t* words = reinterpret_cast<const uint16_t*>(q);
    const uint32_t bits = words[2] | static_cast<uint32_t>(words[3]) << 16;
    const int shift = 7 * (t / 2);
    low = iq2_levels(codes, signs, (words[0] >> (8 * (t / 2))) & 0xFF, (bits >> shift) & 127);
    high = iq2_levels(codes, signs, (words[1] >> (8 * (t / 2))) & 0xFF, (bits >> (14 + shift)) & 127);
    s = 2 * static_cast<int>(bits >> 28) + 1;
}

struct Iq2XxsWhole {
    static constexpr int BYTES = 66, SEGMENTS = 5, ENTRIES = 256, SIGNS = 128;
    // One scale to 32 columns.
    static constexpr bool HALVES = false, TILE_SUMS = false;
    __device__ static void fill(uint32_t* codes, uint32_t* signs) {
        iq2_codes<ENTRIES>(iq2xxs_grid, codes);
        iq2_signs(signs);
    }
    __device__ static float stage(const uint8_t* block, int h, int t, const uint16_t* codes, const uint16_t* signs,
                                  uint32_t (&low)[4], uint32_t (&high)[4], int (&s_low)[4], int (&s_high)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            iq2_xxs_group(block + 2 + 32 * h + 8 * j, t, codes, signs, low[j], high[j], s_low[j]);
            s_high[j] = s_low[j];
        }
        return __half2float(*reinterpret_cast<const __half*>(block)) * 0.125f;
    }
};

struct Iq2XsWhole {
    static constexpr int BYTES = 74, SEGMENTS = 6, ENTRIES = 512, SIGNS = 128;
    // A scale to each 16 columns.
    static constexpr bool HALVES = true, TILE_SUMS = false;
    __device__ static void fill(uint32_t* codes, uint32_t* signs) {
        iq2_codes<ENTRIES>(iq2xs_grid, codes);
        iq2_signs(signs);
    }
    __device__ static float stage(const uint8_t* block, int h, int t, const uint16_t* codes, const uint16_t* signs,
                                  uint32_t (&low)[4], uint32_t (&high)[4], int (&s_low)[4], int (&s_high)[4]) {
        const uint16_t* q = reinterpret_cast<const uint16_t*>(block + 2 + 32 * h);
        const uint32_t scales = word_at(block + 66 + 4 * h);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t first = q[4 * j + t / 2], second = q[4 * j + 2 + t / 2];
            low[j] = iq2_levels(codes, signs, first & 511, first >> 9);
            high[j] = iq2_levels(codes, signs, second & 511, second >> 9);
            s_low[j] = 2 * static_cast<int>((scales >> (8 * j)) & 15) + 1;
            s_high[j] = 2 * static_cast<int>((scales >> (8 * j + 4)) & 15) + 1;
        }
        return __half2float(*reinterpret_cast<const __half*>(block)) * 0.125f;
    }
};

struct Iq1MWhole {
    static constexpr int BYTES = 56, SEGMENTS = 4, ENTRIES = 2048, SIGNS = 0;
    // A scale to each 16 columns.
    static constexpr bool HALVES = true, TILE_SUMS = false;
    // Codes of the grid's values -1, 0 and 1 as 0, 1 and 2.
    __device__ static void fill(uint32_t* codes, uint32_t*) {
        for (int i = threadIdx.x; i < ENTRIES; i += blockDim.x) {
            const uint64_t entry = iq1s_grid[i];
            uint32_t code = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                code |= ((static_cast<uint32_t>(entry >> (8 * k)) + 1) & 3) << (4 * k);
            }
            codes[i] = code;
        }
    }
    // Levels 8 g ± 1, the sign of each entry's delta beside its index's top bits in `qh`. Blocks are 8-aligned.
    __device__ static float stage(const uint8_t* block, int h, int t, const uint16_t* codes, const uint16_t*,
                                  uint32_t (&low)[4], uint32_t (&high)[4], int (&s_low)[4], int (&s_high)[4]) {
        const uint2 qs[2] = {*reinterpret_cast<const uint2*>(block + 16 * h),
                             *reinterpret_cast<const uint2*>(block + 16 * h + 8)};
        const uint2 qh = *reinterpret_cast<const uint2*>(block + 32 + 8 * h);
        const uint2 sc = *reinterpret_cast<const uint2*>(block + 48);
        const uint32_t subs = h ? sc.y : sc.x;
        const int odd = t / 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t indices = j % 2 ? qs[j / 2].y : qs[j / 2].x;
            // This thread's entries' nibbles of qh at bits 0 to 3 and 8 to 11.
            const uint32_t high_bits = ((j / 2 ? qh.y : qh.x) >> (16 * (j % 2) + 4 * odd));
            const uint32_t i_low = __byte_perm(indices, 0, 0x4440 | odd) | ((high_bits << 8) & 0x700);
            const uint32_t i_high = __byte_perm(indices, 0, 0x4442 | odd) | (high_bits & 0x700);
            low[j] = __byte_perm(high_bits & 0x08 ? IQ1_NEGATIVE : IQ1_POSITIVE, 0, codes[2 * i_low]);
            high[j] = __byte_perm(high_bits & 0x800 ? IQ1_NEGATIVE : IQ1_POSITIVE, 0, codes[2 * i_high]);
            const uint32_t s = subs >> (16 * (j / 2) + 6 * (j % 2));
            s_low[j] = 2 * static_cast<int>(s & 7) + 1;
            s_high[j] = 2 * static_cast<int>((s >> 3) & 7) + 1;
        }
        const uint32_t bits = (sc.x >> 12 & 0x000F) | (sc.x >> 24 & 0x00F0) | (sc.y >> 4 & 0x0F00) | (sc.y >> 16 & 0xF000);
        return __half2float(__ushort_as_half(static_cast<uint16_t>(bits))) * 0.125f;
    }
};

struct Iq1SWhole {
    static constexpr int BYTES = 50, SEGMENTS = 4, ENTRIES = Iq1MWhole::ENTRIES, SIGNS = 0;
    static constexpr bool HALVES = false, TILE_SUMS = true;
    __device__ static void fill(uint32_t* codes, uint32_t* signs) { Iq1MWhole::fill(codes, signs); }
    // Levels 8 g ± 1, each group's sign, scale and its indices' top bits in its word of `qh`.
    __device__ static float stage(const uint8_t* block, int h, int t, const uint16_t* codes, const uint16_t*,
                                  uint32_t (&low)[4], uint32_t (&high)[4], int (&s_low)[4], int (&s_high)[4]) {
        const uint16_t* words = reinterpret_cast<const uint16_t*>(block);
        const int odd = t / 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t first = words[1 + 8 * h + 2 * j], second = words[2 + 8 * h + 2 * j];
            const uint32_t qh = words[17 + 4 * h + j], high_bits = qh >> (3 * odd);
            const uint32_t i_low = ((first >> (8 * odd)) & 0xFF) | ((high_bits & 7) << 8);
            const uint32_t i_high = ((second >> (8 * odd)) & 0xFF) | (((high_bits >> 6) & 7) << 8);
            const uint32_t levels = qh & 0x8000 ? IQ1_NEGATIVE : IQ1_POSITIVE;
            low[j] = __byte_perm(levels, 0, codes[2 * i_low]);
            high[j] = __byte_perm(levels, 0, codes[2 * i_high]);
            s_low[j] = s_high[j] = 2 * static_cast<int>((qh >> 12) & 7) + 1;
        }
        return __half2float(__ushort_as_half(words[0])) * 0.125f;
    }
};

struct Iq2SWhole {
    static constexpr int BYTES = 82, SEGMENTS = 6, ENTRIES = 1024, SIGNS = 0;
    static constexpr bool HALVES = true, TILE_SUMS = true;
    __device__ static void fill(uint32_t* codes, uint32_t*) { iq2_codes<ENTRIES>(iq2s_grid, codes); }
    // Four levels of the entry `index`, whose values' signs lie from bit `at` of `signs` on.
    __device__ __forceinline__ static uint32_t levels(const uint16_t* codes, uint32_t index, uint32_t signs, int at) {
        const uint32_t four = (signs >> at) & 0xF, pairs = (four | four << 6) & 0x0303;
        // A bit to each value's nibble at bit 2, as `iq2_signs` has them.
        const uint32_t negated = ((pairs | pairs << 3) & 0x1111) << 2;
        return __byte_perm(IQ2_POSITIVE, IQ2_NEGATIVE, codes[2 * index] | negated);
    }
    __device__ static float stage(const uint8_t* block, int h, int t, const uint16_t* codes, const uint16_t*,
                                  uint32_t (&low)[4], uint32_t (&high)[4], int (&s_low)[4], int (&s_high)[4]) {
        const uint16_t* words = reinterpret_cast<const uint16_t*>(block);
        const uint16_t *indices = words + 1 + 8 * h, *signs = words + 17 + 8 * h;
        const uint32_t tops = word_at(block + 66 + 4 * h), scales = word_at(block + 74 + 4 * h);
        const int odd = t / 2, at = 8 * odd + 4 * (t % 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t top = tops >> (8 * j + 2 * odd);
            const uint32_t i_low = ((indices[2 * j] >> (8 * odd)) & 0xFF) | (top & 3) << 8;
            const uint32_t i_high = ((indices[2 * j + 1] >> (8 * odd)) & 0xFF) | ((top >> 4) & 3) << 8;
            low[j] = levels(codes, i_low, signs[2 * j], at);
            high[j] = levels(codes, i_high, signs[2 * j + 1], at);
            s_low[j] = 2 * static_cast<int>((scales >> (8 * j)) & 15) + 1;
            s_high[j] = 2 * static_cast<int>((scales >> (8 * j + 4)) & 15) + 1;
        }
        return __half2float(__ushort_as_half(words[0])) * 0.125f;
    }
};

struct Iq3XxsWhole {
    // An entry holds four magnitudes as they are.
    static constexpr int BYTES = 98, SEGMENTS = 7, ENTRIES = 256, SIGNS = 0;
    static constexpr bool HALVES = false, TILE_SUMS = true;
    __device__ static void fill(uint32_t* grid, uint32_t*) {
        for (int i = threadIdx.x; i < ENTRIES; i += blockDim.x) {
            grid[i] = iq3xxs_grid[i];
        }
    }
    __device__ static float stage(const uint8_t* block, int h, int t, const uint16_t* codes, const uint16_t*,
                                  uint32_t (&low)[4], uint32_t (&high)[4], int (&s_low)[4], int (&s_high)[4]) {
        const uint32_t* grid = reinterpret_cast<const uint32_t*>(codes - t % 2);
        const uint16_t* words = reinterpret_cast<const uint16_t*>(block);
        const int odd = t / 2, byte = 8 * (t % 2), nibble = 4 * (t % 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t first = words[1 + 16 * h + 4 * j + odd], second = words[3 + 16 * h + 4 * j + odd];
            const uint32_t bits = word_at(block + 66 + 16 * h + 4 * j), signs = bits >> (7 * odd);
            low[j] = signed_bytes(grid[(first >> byte) & 0xFF], (with_parity(signs & 127) >> nibble) & 0xF);
            high[j] = signed_bytes(grid[(second >> byte) & 0xFF], (with_parity((signs >> 14) & 127) >> nibble) & 0xF);
            s_low[j] = s_high[j] = 2 * static_cast<int>(bits >> 28) + 1;
        }
        return __half2float(__ushort_as_half(words[0])) * 0.25f;
    }
};

// Adds the products of fragments `a` of two rows and `b` of 8 tokens in group `j` of 32 columns as the int8 tiles do: a
// scale's at a time, `HALVES` of the group or all of it, the rows' scales in `low` and `high` and the tokens' in `dx`.
template <Architecture Arch, bool HALVES>
__device__ __forceinline__ void add_as_tiles(float (&acc)[4], const uint32_t (&a)[4], const uint32_t* b,
                                             const float4 (&dx)[2], int j, const float (&low)[2],
                                             const float (&high)[2]) {
    int c[4], c_high[4];
    if constexpr (HALVES) {
        const uint32_t a_low[4] = {a[0], a[1], 0, 0}, a_high[4] = {a[2], a[3], 0, 0};
        const uint32_t b_low[2] = {b[0], 0}, b_high[2] = {b[1], 0};
        Arch::mma_k16(c, a_low, b_low);
        Arch::mma_k16(c_high, a_high, b_high);
    } else {
        const uint32_t b_both[2] = {b[0], b[1]};
        Arch::mma_k32(c, a, b_both);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float4 d4 = dx[e % 2];
        const float d = j == 0 ? d4.x : j == 1 ? d4.y : j == 2 ? d4.z : d4.w;
        acc[e] = fmaf(static_cast<float>(c[e]) * d, low[e / 2], acc[e]);
        if constexpr (HALVES) {
            acc[e] = fmaf(static_cast<float>(c_high[e]) * d, high[e / 2], acc[e]);
        }
    }
}

// Block (`WHOLE_ROWS` rows, `WHOLE_TOKENS` tokens) of 8 warps, a warp to 16 rows and every token, two blocks to a
// multiprocessor: the products of the rows with the tokens' int8 rows in `x`, rows `x_rows` names when given. Each
// stage copies 128 columns of the tokens, their scales and the rows' blocks into shared memory while the warps
// multiply the stage before, or the other block where copies wait: each thread decodes its rows straight into fragments.
template <Architecture Arch, typename Whole>
__device__ __forceinline__ void whole_products(const uint8_t* w, const uint8_t* x, const unsigned* x_rows, float* out,
                                               int rows, int cols, int first_token, int count) {
    // Bytes of a row's block in shared memory: whole 16-byte segments from the one it starts in.
    constexpr int SLOT = 16 * Whole::SEGMENTS;
    constexpr int TOKEN_BYTES = WHOLE_TOKENS * WHOLE_COLS, SCALE_BYTES = WHOLE_TOKENS * 16;
    constexpr int STAGE = TOKEN_BYTES + SCALE_BYTES + WHOLE_ROWS * SLOT;
    // The stages in shared memory: the one the warps multiply, and the next where its copies run beside them.
    constexpr int RING = Arch::STAGES - 1;
    static_assert(RING * STAGE + 4 * (Whole::ENTRIES + Whole::SIGNS) <= WHOLE_SHARED<Arch>, "the stages and tables fit");
    extern __shared__ __align__(16) uint8_t shared[];
    uint32_t* codes = reinterpret_cast<uint32_t*>(shared + RING * STAGE);
    uint32_t* signs = codes + Whole::ENTRIES;
    const int first_row = blockIdx.x * WHOLE_ROWS, steps = cols / WHOLE_COLS;
    const size_t token_bytes = int8_row_bytes(cols), row_bytes = static_cast<size_t>(cols / 256) * Whole::BYTES;
    // Tokens a stage copies: whole pairs of 8, the warps' tiles of tokens.
    const int live = min(WHOLE_TOKENS, (count + 15) / 16 * 16);
    const auto x_row = [&](int r) {
        const int token = first_token + min(r, count - 1);
        return x + (x_rows ? x_rows[token] : static_cast<size_t>(token)) * token_bytes;
    };
    // TODO: time other rows of the matrix past its end: 0.6 to 4.7% slower in `int8_products` .
    const auto row_at = [&](int r) { return w + static_cast<size_t>(min(first_row + r, rows - 1)) * row_bytes; };
    // This thread's copies, the same each stage: chunk `c` of tokens r0 + 32 k, a token's scales, rows' segments.
    constexpr int TOKEN_COPIES = WHOLE_TOKENS * 8 / 256, WEIGHT_COPIES = (WHOLE_ROWS * Whole::SEGMENTS + 255) / 256;
    const int c = threadIdx.x % 8, r0 = threadIdx.x / 8;
    const uint8_t* token_from[TOKEN_COPIES];
#pragma unroll
    for (int k = 0; k < TOKEN_COPIES; ++k) {
        token_from[k] = x_row(r0 + 32 * k) + c * 16;
    }
    const int token_to = r0 * 128 + ((c ^ (r0 & 7)) * 16);
    const uint8_t* scales_from = x_row(threadIdx.x) + cols;
    const uint8_t* row_from[WEIGHT_COPIES];
    int segment[WEIGHT_COPIES];
#pragma unroll
    for (int k = 0; k < WEIGHT_COPIES; ++k) {
        const int i = threadIdx.x + 256 * k;
        row_from[k] = row_at(i / Whole::SEGMENTS);
        segment[k] = i % Whole::SEGMENTS;
    }
    const auto stage = [&](int step) {
        uint8_t* at = shared + (step % RING) * STAGE;
#pragma unroll
        for (int k = 0; k < TOKEN_COPIES; ++k) {
            const int r = r0 + 32 * k;
            if (r < live) {
                Arch::copy_16(at + token_to + 4096 * k, token_from[k] + step * WHOLE_COLS, r < count ? 16 : 0);
            }
        }
        if (static_cast<int>(threadIdx.x) < live) {
            Arch::copy_16(at + TOKEN_BYTES + threadIdx.x * 16, scales_from + step * 16,
                          static_cast<int>(threadIdx.x) < count ? 16 : 0);
        }
#pragma unroll
        for (int k = 0; k < WEIGHT_COPIES; ++k) {
            const int i = threadIdx.x + 256 * k;
            if (i < WHOLE_ROWS * Whole::SEGMENTS) {
                const uint8_t* block = row_from[k] + (step / 2) * Whole::BYTES;
                const int misaligned = static_cast<int>(reinterpret_cast<uintptr_t>(block) & 15);
                Arch::copy_16(at + TOKEN_BYTES + SCALE_BYTES + (i / Whole::SEGMENTS) * SLOT + 16 * segment[k],
                              block - misaligned + 16 * segment[k],
                              16 * segment[k] < misaligned + Whole::BYTES ? 16 : 0);
            }
        }
        Arch::copies_grouped();
    };
    Whole::fill(codes, signs);
    stage(0);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    // This thread's halves of the tables' words, and its lane's row of the ldmatrix tiles of tokens.
    const uint16_t* my_codes = reinterpret_cast<const uint16_t*>(codes) + t % 2;
    const uint16_t* my_signs = reinterpret_cast<const uint16_t*>(signs) + t % 2;
    // Each group's ldmatrix offset of this lane: a tile's tokens share their swizzle, as 16 tokens are 2048 bytes.
    int b_at[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int token = 8 * (lane / 16) + lane % 8, chunk = 2 * j + (lane / 8) % 2;
        b_at[j] = token * 128 + ((chunk ^ (lane % 8)) * 16);
    }
    float acc[WHOLE_TOKENS / 8][4] = {};
    for (int step = 0; step < steps; ++step) {
        Arch::copies_landed();
        __syncthreads();
        if (RING > 1 && step + 1 < steps) {
            stage(step + 1);
        }
        const uint8_t* tokens = shared + (step % RING) * STAGE;
        const float* scales = reinterpret_cast<const float*>(tokens + TOKEN_BYTES);
        const uint8_t* weights = tokens + TOKEN_BYTES + SCALE_BYTES;
        // Fragments of rows g and g + 8 of the warp's: a[j] = {low g, low g + 8, high g, high g + 8} of group j.
        uint32_t a[4][4];
        int s_low[4][2], s_high[4][2];
        // The same times the block's, for `TILE_SUMS`.
        float d_low[4][2], d_high[4][2];
        float scale[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = 16 * warp + g + 8 * r;
            const uint8_t* block = row_at(row) + (step / 2) * Whole::BYTES;
            const uint8_t* staged = weights + row * SLOT + (reinterpret_cast<uintptr_t>(block) & 15);
            uint32_t low[4], high[4];
            int s_l[4], s_h[4];
            scale[r] = Whole::stage(staged, step % 2, t, my_codes, my_signs, low, high, s_l, s_h);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j][r] = low[j];
                a[j][2 + r] = high[j];
                if constexpr (Whole::TILE_SUMS) {
                    d_low[j][r] = scale[r] * static_cast<float>(s_l[j]);
                    d_high[j][r] = scale[r] * static_cast<float>(s_h[j]);
                } else {
                    s_low[j][r] = s_l[j];
                    s_high[j][r] = s_h[j];
                    // Held in registers: recomputing them for each tile of tokens costs more than they take.
#ifdef __HIP__
                    hip_hold(s_low[j][r]), hip_hold(s_high[j][r]);
#else
                    asm("" : "+r"(s_low[j][r]), "+r"(s_high[j][r]));
#endif
                }
            }
        }
#pragma unroll
        for (int p = 0; p < WHOLE_TOKENS / 16; ++p) {
            if (16 * p >= count) {
                continue;
            }
            // The scales of tokens 2t and 2t + 1 of each tile of 8, a group to each float.
            float4 dx[2][2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    dx[q][u] = *reinterpret_cast<const float4*>(scales + 4 * (16 * p + 8 * q + 2 * t + u));
                }
            }
            float sums[2][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b[4];
                Arch::ldmatrix_x4(b, tokens + 16 * p * 128 + b_at[j]);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    if constexpr (Whole::TILE_SUMS) {
                        add_as_tiles<Arch, Whole::HALVES>(acc[2 * p + q], a[j], b + 2 * q, dx[q], j, d_low[j], d_high[j]);
                    } else {
                        int levels[4];
                        if constexpr (Whole::HALVES) {
                            const uint32_t low[4] = {a[j][0], a[j][1], 0, 0}, high[4] = {a[j][2], a[j][3], 0, 0};
                            const uint32_t b_low[2] = {b[2 * q], 0}, b_high[2] = {b[2 * q + 1], 0};
                            int c[4], d[4];
                            Arch::mma_k16(c, low, b_low);
                            Arch::mma_k16(d, high, b_high);
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                levels[e] = c[e] * s_low[j][e / 2] + d[e] * s_high[j][e / 2];
                            }
                        } else {
                            const uint32_t b_both[2] = {b[2 * q], b[2 * q + 1]};
                            int c[4];
                            Arch::mma_k32(c, a[j], b_both);
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                levels[e] = c[e] * s_low[j][e / 2];
                            }
                        }
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float4 d4 = dx[q][e % 2];
                            const float d = j == 0 ? d4.x : j == 1 ? d4.y : j == 2 ? d4.z : d4.w;
                            const float sum = static_cast<float>(levels[e]);
                            sums[q][e] = j == 0 ? sum * d : fmaf(sum, d, sums[q][e]);
                        }
                    }
                }
            }
            if constexpr (!Whole::TILE_SUMS) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc[2 * p + q][e] = fmaf(sums[q][e], scale[e / 2], acc[2 * p + q][e]);
                    }
                }
            }
        }
        // TODO: stage a block's weights once for both its halves: 4 to 25% less for DeepSeek's experts (RTX 2080 Ti).
        if (RING == 1 && step + 1 < steps) {
            __syncthreads();
            stage(step + 1);
        }
    }
#pragma unroll
    for (int n = 0; n < WHOLE_TOKENS / 8; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int token = 8 * n + 2 * t + e % 2, row = first_row + 16 * warp + g + 8 * (e / 2);
            if (token < count && row < rows) {
                out[static_cast<size_t>(first_token + token) * rows + row] = acc[n][e];
            }
        }
    }
}

// Grouped as the int8 kernels are, each tile's matrix decoded once for up to `WHOLE_TOKENS` tokens.
#define INT8_WHOLE(Arch, name, Whole)                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_whole_##name(const uint8_t* const* matrices, const int* tiles, const uint8_t* x,                    \
                          const unsigned* x_rows, float* out, int rows, int cols) {                              \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        whole_products<Arch, Whole>(matrices[tile[0]], x, x_rows, out, rows, cols, tile[1], tile[2]);            \
    }
