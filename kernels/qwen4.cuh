// Qwen4's own kernels: the reads and writes of its hyper-connected streams, the shared expert's gate and its per-layer
// embedding of hashed n-grams.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "grid.cuh"
#include "half_gemm.cuh"
#include "halves.cuh"
#include "int8.cuh"
#include "levels.cuh"
#include "reduce.cuh"
#include "route.cuh"

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// The bottleneck of a hyper-connection read: for each of `tokens` rows of `projected`, `stride` floats each, silu of
// its first `rank` values over `copies`, into a row of `rank` in `low`, and unless `rows` is null its int8 row there,
// `rank` a multiple of 32. A thread a value.
extern "C" __global__ void hyper_low(const float* __restrict__ projected, float* __restrict__ low, int rank,
                                     int stride, int copies, int tokens, uint8_t* rows) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(tokens) * rank) {
        const float value = silu(projected[i / rank * stride + i % rank] / copies);
        low[i] = value;
        if (rows != nullptr) {
            const int col = static_cast<int>(i % rank);
            round_group(value, rows + i / rank * int8_row_bytes(rank), rank, col / 32, threadIdx.x % 32);
        }
    }
}

// hyper_low of many tokens in f16 alone, `rank` even. A thread two neighbouring values.
extern "C" __global__ void hyper_low_half(const float* __restrict__ projected, __half* __restrict__ low, int rank,
                                          int stride, int copies, int tokens) {
    const size_t i = 2 * (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x);
    if (i < static_cast<size_t>(tokens) * rank) {
        const float* from = projected + i / rank * stride + i % rank;
        *reinterpret_cast<uint32_t*>(low + i) = pack_halves(silu(from[0] / copies), silu(from[1] / copies));
    }
}

// The sum over a value's `copies` streams, the first at `at` of `normed` and each `dim` further, of the value gated by the
// sigmoid of its place in `gates`.
__device__ __forceinline__ float mix_in_turn(const float* __restrict__ normed, const float* __restrict__ gates,
                                             size_t at, int dim, int copies) {
    float sum = 0.0f;
    for (int c = 0; c < copies; ++c) {
        const size_t copy = at + static_cast<size_t>(c) * dim;
        sum += normed[copy] * sigmoid(gates[copy]);
    }
    return sum;
}

// Copies that mix_ahead loads before it sums them.
constexpr int COPIES_AHEAD = 4;

// mix_in_turn with COPIES_AHEAD copies on their way at once: a load under a condition of its own stays where it stands,
// ptxas moves others down to their use.
__device__ __forceinline__ float mix_ahead(const float* __restrict__ normed, const float* __restrict__ gates, size_t at,
                                           int dim, int copies) {
    float sum = 0.0f;
    for (int first = 0; first < copies; first += COPIES_AHEAD) {
        float values[COPIES_AHEAD], its_gates[COPIES_AHEAD];
#pragma unroll
        for (int k = 0; k < COPIES_AHEAD; ++k) {
            const bool here = first + k < copies;
            const size_t copy = at + static_cast<size_t>(first + k) * dim;
            values[k] = here ? normed[copy] : 0.0f;
            its_gates[k] = here ? gates[copy] : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < COPIES_AHEAD; ++k) {
            if (first + k < copies) {
                sum += values[k] * sigmoid(its_gates[k]);
            }
        }
    }
    return sum;
}

// The read of a hyper-connection: each of a token's `dim` values is the mean over its `copies` streams of the normed
// stream `normed` gated by the sigmoid of `gates`, whose sum is `sum_of` a value's; unless `rows` is null, the token's
// int8 row goes there, `dim` a multiple of 32. A thread a value.
__device__ __forceinline__ void mix_streams(float* __restrict__ mixed, int dim, int copies, int tokens, uint8_t* rows,
                                            const auto& sum_of) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(tokens) * dim) {
        const size_t token = i / dim, j = i % dim;
        const float value = sum_of(token * copies * dim + j) / copies;
        mixed[i] = value;
        if (rows != nullptr) {
            round_group(value, rows + token * int8_row_bytes(dim), dim, static_cast<int>(j) / 32, threadIdx.x % 32);
        }
    }
}

// mix_streams by mix_in_turn, with a body of its own for the 4 copies that the models have.
extern "C" __global__ void hyper_mix(const float* __restrict__ normed, const float* __restrict__ gates,
                                     float* __restrict__ mixed, int dim, int copies, int tokens, uint8_t* rows) {
    mix_streams(mixed, dim, copies, tokens, rows, [&](size_t at) {
        return copies == 4 ? mix_in_turn(normed, gates, at, dim, 4) : mix_in_turn(normed, gates, at, dim, copies);
    });
}

// mix_streams by mix_ahead.
extern "C" __global__ void hyper_mix_ahead(const float* __restrict__ normed, const float* __restrict__ gates,
                                           float* __restrict__ mixed, int dim, int copies, int tokens, uint8_t* rows) {
    mix_streams(mixed, dim, copies, tokens, rows, [&](size_t at) { return mix_ahead(normed, gates, at, dim, copies); });
}

// A stream's value as norm_rows leaves it, by the `factor` of its norm and its weight `scale`.
__device__ __forceinline__ float renormed(float value, float factor, float scale) {
    return __fmul_rn(scale, __fmul_rn(value, factor));
}

// Pairs of values that a thread of a block holds the weights of: all of a stream of up to 2,560 values.
constexpr int NORM_PAIRS = 5;

// The weights `by` that a block norms a stream of `dim` values by, of which a thread loads its first HELD pairs here.
template <int HELD>
struct NormWeights {
    const float* by;
    float2 held[HELD > 0 ? HELD : 1];

    __device__ __forceinline__ NormWeights(const float* by, int dim) : by(by) {
#pragma unroll
        for (int k = 0; k < HELD; ++k) {
            const int j = 2 * (threadIdx.x + k * blockDim.x);
            held[k] = j < dim ? pair(j) : float2{};
        }
    }

    // Those of values j and j + 1.
    __device__ __forceinline__ float2 pair(int j) const { return *reinterpret_cast<const float2*>(by + j); }
};

// The block's stream `from`, whose values' `squares` sum to its norm, in f16 as norm_rows leaves it by its `weights`,
// into `normed`, and the factor of its norm. The values of the weights that a thread holds load together.
template <int HELD>
__device__ __forceinline__ void norm_stream_half(const float* from, const NormWeights<HELD>& weights, float squares,
                                                 __half* normed, float* factors, int dim, float eps) {
    const size_t row = blockIdx.x;
    const float factor = rsqrtf(squares / dim + eps);
    if (threadIdx.x == 0) {
        factors[row] = factor;
    }
    const auto pair = [&](int j) { return *reinterpret_cast<const float2*>(from + j); };
    const auto put = [&](int j, float2 value, float2 scale) {
        *reinterpret_cast<uint32_t*>(normed + row * dim + j) =
            pack_halves(renormed(value.x, factor, scale.x), renormed(value.y, factor, scale.y));
    };
    float2 values[HELD > 0 ? HELD : 1];
#pragma unroll
    for (int k = 0; k < HELD; ++k) {
        const int j = 2 * (threadIdx.x + k * blockDim.x);
        values[k] = j < dim ? pair(j) : float2{};
    }
#pragma unroll
    for (int k = 0; k < HELD; ++k) {
        const int j = 2 * (threadIdx.x + k * blockDim.x);
        if (j < dim) {
            put(j, values[k], weights.held[k]);
        }
    }
    for (int j = 2 * (threadIdx.x + HELD * blockDim.x); j < dim; j += 2 * blockDim.x) {
        put(j, pair(j), weights.pair(j));
    }
}

// Block (stream of a token): the stream normed with the bits of norm_rows, in f16, and the factor of its norm.
template <int HELD>
__device__ __forceinline__ void norm_half(const float* streams, const float* weight, __half* normed, float* factors,
                                          int dim, int copies, float eps) {
    const size_t row = blockIdx.x;
    const float* from = streams + row * dim;
    const NormWeights<HELD> weights(weight + (row % copies) * dim, dim);
    // TODO: sum without tests for the row's end on Ampere: 4,096 rows in 127 us for 129 (A40), 130 for 128 (2080 Ti).
    norm_stream_half(from, weights, norm_squares<float>(from, dim), normed, factors, dim, eps);
}

// Block (stream of a token): hyper_write's addition to the stream, then norm_half's norm of it.
template <int HELD>
__device__ __forceinline__ void write_norm_half(float* __restrict__ streams, const float* __restrict__ out,
                                                const float* __restrict__ projected, const float* __restrict__ weight,
                                                __half* __restrict__ normed, float* __restrict__ factors, int dim,
                                                int copies, int stride, int rank, float eps) {
    const size_t row = blockIdx.x, token = row / copies;
    const int copy = static_cast<int>(row % copies);
    float* to = streams + row * dim;
    const float* from = out + token * dim;
    const NormWeights<HELD> weights(weight + copy * dim, dim);
    const float by = write_weight(projected[token * stride + rank + copy], copies);
    const auto written = [&](int j) {
        const float value = to[j] + from[j] * by;
        to[j] = value;
        return value;
    };
    // Tests for the rows' end pay off from more than 4 MB of them.
    const bool many = static_cast<size_t>(gridDim.x) * dim > 1 << 20;
    const float own = many ? own_squares_together<float>(dim, written) : own_squares_of<float>(dim, written, false);
    norm_stream_half(to, weights, last_sum(own), normed, factors, dim, eps);
}

// The kernels of norm_half and write_norm_half, whose threads hold the weights of HELD pairs before they sum.
#define HYPER_NORM_HALF(HELD, suffix)                                                                                  \
    extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)                                                      \
        hyper_norm_half##suffix(const float* streams, const float* weight, __half* normed, float* factors, int dim,    \
                                int copies, float eps) {                                                               \
        norm_half<HELD>(streams, weight, normed, factors, dim, copies, eps);                                           \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)                                                      \
        hyper_write_norm_half##suffix(float* __restrict__ streams, const float* __restrict__ out,                      \
                                      const float* __restrict__ projected, const float* __restrict__ weight,           \
                                      __half* __restrict__ normed, float* __restrict__ factors, int dim, int copies,   \
                                      int stride, int rank, float eps) {                                               \
        write_norm_half<HELD>(streams, out, projected, weight, normed, factors, dim, copies, stride, rank, eps);       \
    }

HYPER_NORM_HALF(0, )
HYPER_NORM_HALF(NORM_PAIRS, _ahead)

// The 32 dims of a block's 128 tokens in the shared memory of a product's tiles, four dims of each token together.
struct TokenDims {
    float4* held;

    // Keeps `pair`, dims `dim` and `dim + 1` of token `token`.
    __device__ __forceinline__ void keep(int token, int dim, float2 pair) const {
        reinterpret_cast<float2*>(held + dim / 4 * 128 + token)[dim / 2 % 2] = pair;
    }

    // Rounds the dims of the thread's own token to int8 as round_group does, group `group` of its `row` of `cols`.
    __device__ __forceinline__ void round(uint8_t* row, int cols, int group) const {
        float4 values[8];
        float largest = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 four = held[c * 128 + threadIdx.x];
            largest = fmaxf(largest, fmaxf(fmaxf(fabsf(four.x), fabsf(four.y)), fmaxf(fabsf(four.z), fabsf(four.w))));
            values[c] = four;
        }
        const float scale = largest / 127.0f;
        const auto level = [&](float value) { return largest == 0.0f ? 0 : __float2int_rn(value / scale); };
        int sum = 0;
        uint32_t words[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int x = level(values[c].x), y = level(values[c].y), z = level(values[c].z), w = level(values[c].w);
            sum += x + y + z + w;
            words[c] = (x & 0xFF) | (y & 0xFF) << 8 | (z & 0xFF) << 16 | static_cast<uint32_t>(w) << 24;
        }
        uint4* levels = reinterpret_cast<uint4*>(row + group * 32);
        levels[0] = make_uint4(words[0], words[1], words[2], words[3]);
        levels[1] = make_uint4(words[4], words[5], words[6], words[7]);
        float* scales = reinterpret_cast<float*>(row + cols);
        scales[group] = scale;
        scales[cols / 32 + group] = static_cast<float>(sum) * scale;
    }
};

// Block (128 / COPIES dims of every copy, 128 tokens): the gates `up` times `low`, and with them hyper_mix's bits of the
// streams, normed again by `factors` to need no buffer: in f16, with FLOATS in f32 and with ROWS in int8 rows too.
template <Architecture Arch, int COPIES, bool FLOATS, bool ROWS>
__device__ __forceinline__ void hyper_up_mix(const __half* up, const __half* low, const float* streams,
                                             const float* factors, const float* weight, float* floats, __half* halves,
                                             uint8_t* rows, int dim, int rank, int tokens) {
    // Dims of each copy in a warp's 64 rows, and their groups of 8.
    constexpr int DIMS = 64 / COPIES, GROUPS = DIMS / 8;
    static_assert(64 % COPIES == 0 && DIMS % 8 == 0, "whole groups of sums a copy");
    static_assert(2 * DIMS == 32, "an int8 group a block");
    const auto row_at = [&](int first_row, int r) {
        return r % 64 / DIMS * dim + first_row / COPIES + r / 64 * DIMS + r % DIMS;
    };
    const auto put = [&](const float (&gates)[4][8][4], int first_row, int first_token, int count) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int first_dim = first_row / COPIES + warp % 2 * DIMS + lane % 4 * 2;
        extern __shared__ __align__(16) float4 tiles_of_dims[];
        const TokenDims dims{tiles_of_dims};
        if constexpr (ROWS) {
            // Every warp has read the product's last tiles.
            __syncthreads();
        }
        float2 scales[COPIES][GROUPS];
#pragma unroll
        for (int i = 0; i < COPIES * GROUPS; ++i) {
            const int c = i / GROUPS, g = i % GROUPS;
            scales[c][g] = *reinterpret_cast<const float2*>(weight + c * dim + first_dim + 8 * g);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int mt = i / 2, h = i % 2, t = warp / 2 * 64 + mt * 16 + h * 8 + lane / 4;
            if (t >= count) {
                continue;
            }
            const size_t token = first_token + t;
            float factor[COPIES];
            float2 values[COPIES][GROUPS];
#pragma unroll
            for (int c = 0; c < COPIES; ++c) {
                const size_t stream = token * COPIES + c;
                factor[c] = factors[stream];
#pragma unroll
                for (int g = 0; g < GROUPS; ++g) {
                    values[c][g] = *reinterpret_cast<const float2*>(streams + stream * dim + first_dim + 8 * g);
                }
            }
#pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int c = 0; c < COPIES; ++c) {
                    const float* gate = gates[mt][c * GROUPS + g] + 2 * h;
                    const float2 value = values[c][g], scale = scales[c][g];
                    sum.x = fmaf(renormed(value.x, factor[c], scale.x), sigmoid(gate[0]), sum.x);
                    sum.y = fmaf(renormed(value.y, factor[c], scale.y), sigmoid(gate[1]), sum.y);
                }
                const float2 mean = make_float2(sum.x / COPIES, sum.y / COPIES);
                const size_t at = token * dim + first_dim + 8 * g;
                if constexpr (FLOATS) {
                    *reinterpret_cast<float2*>(floats + at) = mean;
                }
                *reinterpret_cast<uint32_t*>(halves + at) = pack_halves(mean.x, mean.y);
                if constexpr (ROWS) {
                    dims.keep(t, first_dim % 32 + 8 * g, mean);
                }
            }
        }
        if constexpr (ROWS) {
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < count) {
                const size_t token = first_token + threadIdx.x;
                dims.round(rows + token * int8_row_bytes(dim), dim, first_row / COPIES / 32);
            }
        }
    };
    half_gemm_sums<Arch>(up, low, COPIES * dim, rank, tokens, row_at, put);
}

// hyper_up_mix for `copies` streams a token in f16, and in f32 too.
#define HYPER_READ_MANY(Arch, copies)                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 2) hyper_up_mix_half_##copies(                                   \
        const __half* up, const __half* low, const float* streams, const float* factors, const float* weight,          \
        __half* halves, int dim, int rank, int tokens) {                                                               \
        hyper_up_mix<Arch, copies, false, false>(up, low, streams, factors, weight, nullptr, halves, nullptr, dim,     \
                                                 rank, tokens);                                                        \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 2) hyper_up_mix_##copies(                                        \
        const __half* up, const __half* low, const float* streams, const float* factors, const float* weight,          \
        float* floats, __half* halves, int dim, int rank, int tokens) {                                                \
        hyper_up_mix<Arch, copies, true, false>(up, low, streams, factors, weight, floats, halves, nullptr, dim,       \
                                                rank, tokens);                                                         \
    }

// The same in f32, f16 and int8 rows.
#define HYPER_READ_MANY_ROUNDED(Arch, copies)                                                                          \
    extern "C" __global__ void __launch_bounds__(128, 2) hyper_up_mix_rounded_##copies(                                \
        const __half* up, const __half* low, const float* streams, const float* factors, const float* weight,          \
        float* floats, __half* halves, uint8_t* rows, int dim, int rank, int tokens) {                                 \
        hyper_up_mix<Arch, copies, true, true>(up, low, streams, factors, weight, floats, halves, rows, dim,           \
                                               rank, tokens);                                                          \
    }

// The most copies of the streams a single token's read or write in one launch takes, and threads a block of
// `hyper_read_up` takes.
constexpr int MOST_COPIES = 8;
constexpr int READ_UP_THREADS = 512;

// Block (32 columns) of `copies * lanes` warps, `lanes = rank / 64` lanes a row of `up`: a single token's hyper read
// after its down projection. hyper_low's int8 row of `projected` goes to shared memory, the block's columns' gates of
// each copy come from `up`, a step of 64 columns a lane, and hyper_mix writes each column's value to `mixed` and,
// unless `rows` is null, its int8 row: the bits of hyper_low, the single-token product and hyper_mix.
template <typename Levels>
__device__ __forceinline__ void hyper_read_up(const float* __restrict__ projected, const typename Levels::Block* up,
                                              const float* __restrict__ normed, float* __restrict__ mixed,
                                              uint8_t* rows, int dim, int copies, int rank) {
    constexpr int SCALES = 64 / Levels::SCALE;
    extern __shared__ __align__(16) uint8_t low[];
    float* gates = reinterpret_cast<float*>(low + int8_row_bytes(rank));
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    const int lanes = rank / 64, first = blockIdx.x * 32;
    // The block's rows are each copy's 32 columns in turn, `32 / lanes` a warp.
    const int at = warp * (32 / lanes) + lane / lanes, copy = at / 32, col = 64 * (lane % lanes);
    const typename Levels::Block* blocks =
        up + static_cast<size_t>(copy * dim + first + at % 32) * (rank / Levels::VALUES);
    // The row's weights and warp 0's normed values load while the bottleneck's row is made.
    int q[16];
    float d[SCALES], m[SCALES];
    if constexpr (!HasDots<Levels>::value) {
        Levels::decode(blocks, col, q, d, m);
    }
    float own[MOST_COPIES];
    if (warp == 0) {
#pragma unroll
        for (int c = 0; c < MOST_COPIES; ++c) {
            own[c] = c < copies ? normed[static_cast<size_t>(c) * dim + first + lane] : 0.0f;
        }
    }
    for (int g = warp; g < rank / 32; g += warps) {
        round_group(silu(projected[32 * g + lane] / copies), low, rank, g, lane);
    }
    __syncthreads();
    int levels[16];
    token_levels(low, nullptr, false, col, levels);
    const float* x_scales = reinterpret_cast<const float*>(low + rank);
    float sum = 0.0f;
    if constexpr (HasDots<Levels>::value) {
        add_step<Levels>(blocks, col, levels, x_scales, x_scales + rank / 32, sum);
    } else {
        add_decoded<Levels>(q, d, m, levels, col, x_scales, x_scales + rank / 32, sum);
    }
    sum = row_sum(sum, lanes);
    if (lane % lanes == 0) {
        gates[at] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        float total = 0.0f;
#pragma unroll
        for (int c = 0; c < MOST_COPIES; ++c) {
            if (c < copies) {
                total += own[c] * sigmoid(gates[32 * c + lane]);
            }
        }
        const float value = total / copies;
        mixed[first + lane] = value;
        if (rows != nullptr) {
            round_group(value, rows, dim, first / 32, lane);
        }
    }
}

#define HYPER_READ_UP(name, Levels)                                                                                    \
    extern "C" __global__ void __launch_bounds__(READ_UP_THREADS)                                                      \
        hyper_read_up_##name(const float* projected, const Levels::Block* up, const float* normed, float* mixed,        \
                             uint8_t* rows, int dim, int copies, int rank) {                                           \
        hyper_read_up<Levels>(projected, up, normed, mixed, rows, dim, copies, rank);                                  \
    }

HYPER_READ_UP(q4_k, Q4KLevels)
HYPER_READ_UP(q5_k, Q5KLevels)
HYPER_READ_UP(q6_k, Q6KLevels)
HYPER_READ_UP(q8_0, Q8_0Levels)

// Warps of a block of `hyper_read_persistent` that work, each copy's rows of 32 columns at 64 columns of the bottleneck
// a lane, and its threads with the warp that waits at the grid's barriers.
__host__ __device__ constexpr int persist_warps(int copies, int rank) { return copies * (rank / 64); }
__host__ __device__ constexpr int persist_threads(int copies, int rank) {
    return 32 * persist_warps(copies, rank) + 32;
}
// Columns of the streams a warp's step of the down projection takes, 64 a lane, as `single_product` steps.
constexpr int DOWN_STEP = 2048;
// Most tokens a launch of the persistent read's few-token kernels takes.
constexpr int PERSIST_TOKENS = 8;

// How a read hands values from one step to the next.
struct Handing {
    // Copies that the blocks write of the projections and of the streams' int8 rows and share out: a load that all
    // blocks make at once takes an A40 over 2000 cycles.
    int projected, rows;
    // Whether the weights of the up projection load before the blocks wait for the projections.
    bool early;
};

// The host makes room for these copies in every int8 read.
constexpr int PROJECTED_COPIES = 8, ROW_COPIES = 2;

// The handing of a read of streams of `dim` for at most `most` tokens through `Up`, `joined` to the write before it, by
// an A40's timings and a 2080 Ti's for two tokens and a few of 2048. The rows of more tokens than two leave no registers
// for copies at 2560.
template <typename Up>
__host__ __device__ constexpr Handing handing(int dim, bool apart, bool joined, int most) {
    const bool bytes = std::is_same_v<Up, Q8_0Levels>;
    if (most > 2 && (dim > 2048 || (joined && bytes))) {
        return {1, 1, false};
    }
    return {PROJECTED_COPIES, ROW_COPIES, most > 1 || !bytes || (dim > 2048 && !apart)};
}

// Warp t of block 8c + w, for each stream c of each token t: the sum of squares warp w of `norm_rows` adds, into
// `sums[8 (copies t + c) + w]`; every thread runs `meanwhile` once its loads are out.
template <int DIM>
__device__ __forceinline__ void persist_norm_sums(const float* __restrict__ streams, float* sums, int copies,
                                                  int tokens, const auto& meanwhile) {
    constexpr int LOADS = (DIM + 32 * NORM_WARPS - 1) / (32 * NORM_WARPS);
    const int b = blockIdx.x, t = threadIdx.x / 32, lane = threadIdx.x % 32, at = 32 * (b % NORM_WARPS) + lane;
    if (t >= tokens || b >= NORM_WARPS * copies) {
        meanwhile();
        return;
    }
    const float* from = streams + static_cast<size_t>(t * copies + b / NORM_WARPS) * DIM;
    float values[LOADS];
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        const int j = at + k * 32 * NORM_WARPS;
        values[k] = j < DIM ? from[j] : 0.0f;
    }
    meanwhile();
    float squares = 0.0f;
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        if (at + k * 32 * NORM_WARPS < DIM) {
            squares += values[k] * values[k];
        }
    }
    squares = warp_sum(squares);
    if (lane == 0) {
        sums[NORM_WARPS * copies * t + b] = squares;
    }
}

// Pairs of scales that a row of `Levels` has for a step's 64 columns.
template <typename Levels>
constexpr int PAIRS = 32 / Levels::SCALE;

// The groups of 16 bytes of a token's int8 row that a product with a matrix of `Levels` reads: the levels, the scales
// and, for its minimums, the sums.
template <typename Levels>
__host__ __device__ constexpr int read_chunks(int cols) {
    return cols / 16 + (SUMMED<Levels> ? 2 : 1) * (cols / 128);
}

// A step's dots of the row's levels `q` with the token's `levels`, one to each of the row's scales, by the token's
// `scales` at the step's columns.
template <typename Levels>
__device__ __forceinline__ void scaled_dots(const int (&q)[16], const int (&levels)[16], const float* scales,
                                            float2 (&x)[PAIRS<Levels>]) {
    static_assert(!ADDED<Levels>, "a sum to each minimum's columns");
    constexpr int SCALES = 64 / Levels::SCALE;
    int dots[SCALES] = {};
#pragma unroll
    for (int h = 0; h < SCALES; ++h) {
#pragma unroll
        for (int k = 0; k < 16 / SCALES; ++k) {
            dots[h] = __dp4a(q[16 / SCALES * h + k], levels[16 / SCALES * h + k], dots[h]);
        }
    }
#pragma unroll
    for (int k = 0; k < PAIRS<Levels>; ++k) {
        x[k] = make_float2(static_cast<float>(dots[2 * k]) * scales[2 * k / PAIRS<Levels>],
                           static_cast<float>(dots[2 * k + 1]) * scales[(2 * k + 1) / PAIRS<Levels>]);
    }
}

// Adds a pair of a step's scaled dots `x` times the row's scales `d` to its `sum`, each followed by the token's sum of
// `sums` that the row's minimum of `m` takes off, in the order of `add_dots`.
template <typename Levels>
__device__ __forceinline__ void add_scaled(float2 x, float2 d, float2 m, const float* sums, float& sum) {
    sum = fmaf(x.x, d.x, sum);
    if constexpr (SUMMED<Levels>) {
        sum = fmaf(-sums[0], m.x, sum);
    }
    sum = fmaf(x.y, d.y, sum);
    if constexpr (SUMMED<Levels>) {
        sum = fmaf(-sums[1], m.y, sum);
    }
}

// The block's rows of the down projection, a warp's step of DOWN_STEP columns each, as `single_product` sums them: the
// int8 row `x_row` staged in shared memory, the rows' weights loading behind it, and each row's steps summed in order,
// into `projected` and, where the read has more than one, the `PROJECTED` `copies` of it.
template <typename Down, int WARPS, int WIDTH, int PROJECTED>
__device__ __forceinline__ void persist_down(const typename Down::Block* __restrict__ down, const uint8_t* x_row,
                                             float* projected, float* copies, int down_rows) {
    constexpr int steps = WIDTH / DOWN_STEP, chunks = read_chunks<Down>(WIDTH), GROUPS = WIDTH / 32;
    __shared__ int4 staged[WIDTH / 16];
    // The row's scales, and the sums behind them.
    __shared__ __align__(16) float x_scales[4 * (chunks - WIDTH / 16)];
    __shared__ float4 steps_of[WARPS][32];
    [[maybe_unused]] __shared__ float2 minimums[SUMMED<Down> ? WARPS : 1][32];
    static_assert(PAIRS<Down> <= 2 && sizeof(staged) >= sizeof(steps_of), "the second pairs in the levels' place");
    // Pair `k` of a step's scaled dots and scales: the second takes the place of the levels, once all have read them.
    const auto pair_of = [&](int k, int warp) -> float4& {
        return k == 0 ? steps_of[warp][threadIdx.x % 32]
                      : reinterpret_cast<float4*>(staged)[32 * warp + threadIdx.x % 32];
    };
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = WARPS / steps * b + warp / steps, step = warp % steps;
    const int col = 64 * lane + DOWN_STEP * step;
    const bool works = warp < WARPS && row < down_rows;
    // Each block starts at its own chunk of the row, spreading the blocks' first reads over the L2.
    int4 got[2];
    int at[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int slot = threadIdx.x + i * 32 * WARPS;
        at[i] = slot < chunks ? (slot + 37 * b) % chunks : -1;
        if (at[i] >= 0) {
            got[i] = __ldcg(reinterpret_cast<const int4*>(x_row) + at[i]);
        }
    }
    typename Down::Words w;
    if (works) {
        Down::load(down + static_cast<size_t>(row) * (WIDTH / Down::VALUES), col, w);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (at[i] >= WIDTH / 16) {
            reinterpret_cast<int4*>(x_scales)[at[i] - WIDTH / 16] = got[i];
        } else if (at[i] >= 0) {
            staged[at[i] ^ ((at[i] >> 3) & 3)] = got[i];
        }
    }
    __syncthreads();
    float2 x[PAIRS<Down>];
    float d[64 / Down::SCALE], m[64 / Down::SCALE];
    if (works) {
        int levels[16], q[16];
        token_levels(nullptr, staged, true, col, levels);
        Down::unpack(w, col, q, d, m);
        scaled_dots<Down>(q, levels, x_scales + col / 32, x);
    }
    if constexpr (PAIRS<Down> > 1) {
        __syncthreads();
    }
    if (works) {
#pragma unroll
        for (int k = 0; k < PAIRS<Down>; ++k) {
            pair_of(k, warp) = make_float4(x[k].x, d[2 * k], x[k].y, d[2 * k + 1]);
        }
        if constexpr (SUMMED<Down>) {
            minimums[warp][lane] = make_float2(m[0], m[1]);
        }
    }
    __syncthreads();
    if (works && step == 0) {
        float sum = 0.0f;
        for (int s = 0; s < steps; ++s) {
#pragma unroll
            for (int k = 0; k < PAIRS<Down>; ++k) {
                const float4 p = pair_of(k, warp + s);
                float2 less = {};
                if constexpr (SUMMED<Down>) {
                    less = minimums[warp + s][lane];
                }
                add_scaled<Down>(make_float2(p.x, p.z), make_float2(p.y, p.w), less,
                                 x_scales + GROUPS + (64 * lane + DOWN_STEP * s) / 32, sum);
            }
        }
        sum = row_sum(sum, 32);
        if (lane == 0) {
            projected[row] = sum;
        }
        if (PROJECTED > 1 && lane < PROJECTED) {
            copies[lane * down_rows + row] = sum;
        }
    }
}

// How a block's warps share the rows of `up` for 32 columns of each of `COPIES` copies, 64 columns of `RANK` a lane: a
// row's steps in neighbouring lanes where a warp holds whole rows, else a step a warp with a row a lane.
template <int COPIES, int RANK>
struct UpRows {
    static constexpr int STEPS = RANK / 64, WARPS = persist_warps(COPIES, RANK);
    static constexpr bool WHOLE = (STEPS & (STEPS - 1)) == 0;
    // Sums a block keeps for its gates, 32 of each: a gate's whole, or each of its steps.
    static constexpr int SUMS = WHOLE ? COPIES : WARPS;

    // The row of its copies' columns, 32 a copy, that the thread works on, and its first column.
    __device__ static int row(int warp, int lane) {
        return WHOLE ? warp * (32 / STEPS) + lane / STEPS : warp / STEPS * 32 + lane;
    }
    __device__ static int col(int warp, int lane) { return 64 * (WHOLE ? lane % STEPS : warp % STEPS); }

    // Keeps `sum`, the thread's step of its row, for `gate`.
    __device__ static void keep(float (&sums)[SUMS][32], int warp, int lane, float sum) {
        if constexpr (WHOLE) {
            sum = row_sum(sum, STEPS);
            if (lane % STEPS == 0) {
                const int at = row(warp, lane);
                sums[at / 32][at % 32] = sum;
            }
        } else {
            sums[warp][lane] = sum;
        }
    }

    // The gate of column `lane` of `copy`, before its sigmoid.
    __device__ static float gate(const float (&sums)[SUMS][32], int copy, int lane) {
        if constexpr (WHOLE) {
            return sums[copy][lane];
        } else {
            float sum = 0.0f;
#pragma unroll
            for (int step = 0; step < STEPS; ++step) {
                sum += sums[copy * STEPS + step][lane];
            }
            return sum;
        }
    }
};

// The `words` of `up` that the thread multiplies in the mix of columns 32 * blockIdx.x on.
template <typename Up, int COPIES, int DIM, int RANK>
__device__ __forceinline__ void load_up(const typename Up::Block* __restrict__ up, typename Up::Words& words) {
    using Rows = UpRows<COPIES, RANK>;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, first = 32 * blockIdx.x;
    const int at = Rows::row(warp, lane), copy = at / 32;
    if (warp < Rows::WARPS) {
        const auto* row = up + static_cast<size_t>(copy * DIM + first + at % 32) * (RANK / Up::VALUES);
        Up::load(row, Rows::col(warp, lane), words);
    }
}

// The mix of columns 32 * blockIdx.x on, as `hyper_read_up` gives it: hyper_low's int8 row of `projected`, each copy's
// gates of the columns through `up`, whose words `early` holds with EARLY, and the mean of the gated `normed` streams.
template <bool EARLY, typename Up, int COPIES, int DIM, int RANK>
__device__ __forceinline__ void persist_mix(const float* projected, const typename Up::Block* __restrict__ up,
                                            typename Up::Words& early, const float (&normed)[COPIES][32],
                                            float* __restrict__ mixed, uint8_t* __restrict__ rows) {
    using Rows = UpRows<COPIES, RANK>;
    __shared__ __align__(16) uint8_t low[int8_row_bytes(RANK)];
    __shared__ float sums[Rows::SUMS][32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, first = 32 * blockIdx.x, col = Rows::col(warp, lane);
    const bool works = warp < Rows::WARPS;
    typename Up::Words own;
    typename Up::Words& w = EARLY ? early : own;
    if constexpr (!EARLY) {
        load_up<Up, COPIES, DIM, RANK>(up, own);
    }
    if (warp < RANK / 32) {
        round_group(silu(__ldcg(projected + 32 * warp + lane) / COPIES), low, RANK, warp, lane);
    }
    __syncthreads();
    if (works) {
        int levels[16], q[16];
        float d[64 / Up::SCALE], m[64 / Up::SCALE];
        token_levels(low, nullptr, false, col, levels);
        Up::unpack(w, col, q, d, m);
        const float* scales = reinterpret_cast<const float*>(low + RANK);
        float sum = 0.0f;
        add_decoded<Up>(q, d, m, levels, col, scales, scales + RANK / 32, sum);
        Rows::keep(sums, warp, lane, sum);
    }
    __syncthreads();
    if (warp == 0) {
        float total = 0.0f;
#pragma unroll
        for (int c = 0; c < COPIES; ++c) {
            total += normed[c][lane] * sigmoid(Rows::gate(sums, c, lane));
        }
        const float value = total / COPIES;
        mixed[first + lane] = value;
        if (rows != nullptr) {
            round_group(value, rows, DIM, blockIdx.x, lane);
        }
    }
}

// Most tokens the persistent read's few-token steps take at once: as many of the widest streams' int8 rows as the 48 KB
// of shared memory a kernel may declare hold.
constexpr int PERSIST_ROUND = 4;

// The shared memory of a read of up to MOST tokens, whose steps take it in turn: a write's columns, the normed streams,
// a round's int8 rows, the steps of the sums of `Down`'s rows, and what the mix reads.
template <typename Down, int COPIES, int DIM, int RANK, int MOST>
struct FewShared {
    static constexpr int TOKENS = MOST;
    // The pieces of 16 bytes of a token's levels and scales, and those of its sums where `Down` has minimums.
    static constexpr int LEVELS = COPIES * DIM / 16, HELD = LEVELS + COPIES * DIM / 128;
    static constexpr int SUMS = read_chunks<Down>(COPIES * DIM) - HELD, WARPS = persist_warps(COPIES, RANK);
    // The pairs of each token's scaled dots, those of the rows' scales last, and the rows' minimums.
    struct Steps {
        float2 pairs[PERSIST_ROUND + 1][PAIRS<Down>][WARPS][32];
        float2 minimums[SUMMED<Down> ? WARPS : 1][32];
    };
    static_assert(SUMS == 0 || sizeof(Steps) <= PERSIST_ROUND * HELD * sizeof(int4),
                  "the tokens' sums left in place by the steps");
    struct Low {
        float sums[UpRows<COPIES, RANK>::SUMS][32];
        __align__(16) uint8_t row[int8_row_bytes(RANK)];
    };
    union {
        float fresh[COPIES][DIM / (32 * NORM_WARPS)][32];
        float normed[MOST][COPIES][32];
        // Each token's levels and scales, then each token's sums.
        int4 staged[PERSIST_ROUND + (SUMS > 0 ? 1 : 0)][HELD];
        Steps steps;
        struct {
            float mixing[MOST][COPIES][32];
            Low low[PERSIST_ROUND];
        };
    };
};

// The block's rows of the down projection, as `persist_down` gives them, for each of `tokens` int8 rows of `x_row`,
// ROUND at a time, into its row of `projected` and of each copy: the rows' weights load once and stay in registers.
template <typename Down, int ROUND, int WARPS, int WIDTH, int PROJECTED, typename Shared>
__device__ __forceinline__ void persist_down_few(const typename Down::Block* __restrict__ down, const uint8_t* x_row,
                                                 float* projected, float* copies, int down_rows, int tokens,
                                                 Shared& shared) {
    constexpr int STEPS = WIDTH / DOWN_STEP, LEVELS = Shared::LEVELS, HELD = Shared::HELD, SUMS = Shared::SUMS;
    constexpr int CHUNKS = HELD + SUMS, THREADS = 32 * WARPS, LOADS = (ROUND * CHUNKS + THREADS - 1) / THREADS;
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = WARPS / STEPS * b + warp / STEPS, step = warp % STEPS;
    const int col = 64 * lane + DOWN_STEP * step;
    const bool works = warp < WARPS && row < down_rows;
    typename Down::Words w;
    int q[16];
    float d[64 / Down::SCALE], m[64 / Down::SCALE];
    // Unrolled, so that no state of a loop takes registers from the decoded row, which all rounds use.
#pragma unroll
    for (int first = 0; first < Shared::TOKENS && first < tokens; first += ROUND) {
        const int count = min(ROUND, tokens - first), chunks = count * CHUNKS;
        // Each block starts at its own chunk of the rows, spreading the blocks' first reads over the L2.
        const int start = count * (37 * b % CHUNKS);
        int4 got[LOADS];
        int to[LOADS];
#pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            const int slot = threadIdx.x + k * THREADS;
            to[k] = -1;
            if (warp < WARPS && slot < chunks) {
                const int at = slot + start < chunks ? slot + start : slot + start - chunks;
                const int p = at / CHUNKS, chunk = at % CHUNKS;
                const uint8_t* token_row = x_row + static_cast<size_t>(first + p) * int8_row_bytes(WIDTH);
                to[k] = p * HELD + (chunk < LEVELS ? chunk ^ ((chunk >> 3) & 3) : chunk);
                if (SUMS > 0 && chunk >= HELD) {
                    to[k] = PERSIST_ROUND * HELD + p * SUMS + chunk - HELD;
                }
                got[k] = __ldcg(reinterpret_cast<const int4*>(token_row) + chunk);
            }
        }
        if (works && first == 0) {
            Down::load(down + static_cast<size_t>(row) * (WIDTH / Down::VALUES), col, w);
        }
        // The tokens before's steps are summed before these tokens' rows take their memory.
        if (first > 0) {
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            if (to[k] >= 0) {
                shared.staged[0][to[k]] = got[k];
            }
        }
        __syncthreads();
        float2 x[ROUND][PAIRS<Down>];
        if (works) {
            if (first == 0) {
                Down::unpack(w, col, q, d, m);
            }
#pragma unroll
            for (int p = 0; p < ROUND; ++p) {
                if (p < count) {
                    int levels[16];
                    token_levels(nullptr, shared.staged[p], true, col, levels);
                    const float* scales = reinterpret_cast<const float*>(shared.staged[p] + LEVELS) + col / 32;
                    scaled_dots<Down>(q, levels, scales, x[p]);
                }
            }
        }
        __syncthreads();
        if (works) {
#pragma unroll
            for (int k = 0; k < PAIRS<Down>; ++k) {
#pragma unroll
                for (int p = 0; p < ROUND; ++p) {
                    if (p < count) {
                        shared.steps.pairs[p][k][warp][lane] = x[p][k];
                    }
                }
                shared.steps.pairs[ROUND][k][warp][lane] = make_float2(d[2 * k], d[2 * k + 1]);
            }
            if constexpr (SUMMED<Down>) {
                shared.steps.minimums[warp][lane] = make_float2(m[0], m[1]);
            }
        }
        __syncthreads();
        // A row's warp of step p sums token p, its steps in order.
        for (int p = step; works && p < count; p += STEPS) {
            const float* sums = reinterpret_cast<const float*>(shared.staged) + 4 * (PERSIST_ROUND * HELD + p * SUMS);
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                const int of = warp - step + s;
                float2 less = {};
                if constexpr (SUMMED<Down>) {
                    less = shared.steps.minimums[of][lane];
                }
#pragma unroll
                for (int k = 0; k < PAIRS<Down>; ++k) {
                    add_scaled<Down>(shared.steps.pairs[p][k][of][lane], shared.steps.pairs[ROUND][k][of][lane], less,
                                     sums + (64 * lane + DOWN_STEP * s) / 32, sum);
                }
            }
            sum = row_sum(sum, 32);
            if (lane == 0) {
                projected[static_cast<size_t>(first + p) * down_rows + row] = sum;
            }
            if (PROJECTED > 1 && lane < PROJECTED) {
                copies[static_cast<size_t>(lane * tokens + first + p) * down_rows + row] = sum;
            }
        }
    }
}

// The mixes of `tokens` tokens in columns 32 * blockIdx.x on, as `persist_mix` gives each, ROUND at a time; `held` puts
// their normed streams in shared memory, a token's row of `projected` is `stride` floats, and `up` loads once.
template <int ROUND, bool EARLY, typename Up, int COPIES, int DIM, int RANK, typename Shared>
__device__ __forceinline__ void persist_mix_few(const float* projected, const typename Up::Block* __restrict__ up,
                                                typename Up::Words& early, const auto& held,
                                                float* __restrict__ mixed, uint8_t* __restrict__ rows, int stride,
                                                int tokens, Shared& shared) {
    using Rows = UpRows<COPIES, RANK>;
    constexpr int GROUPS = RANK / 32, TURNS = (ROUND * GROUPS + Rows::WARPS - 1) / Rows::WARPS;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, first_col = 32 * blockIdx.x;
    const int col = Rows::col(warp, lane);
    const bool works = warp < Rows::WARPS;
    typename Up::Words own;
    typename Up::Words& w = EARLY ? early : own;
    if constexpr (!EARLY) {
        load_up<Up, COPIES, DIM, RANK>(up, own);
    }
    held(shared.mixing);
    for (int first = 0; first < tokens; first += ROUND) {
        const int count = min(ROUND, tokens - first);
        // Warp g rounds group g % GROUPS of token g / GROUPS; its loads all go out before it waits for one.
        float values[TURNS];
#pragma unroll
        for (int k = 0; k < TURNS; ++k) {
            const int g = warp + k * Rows::WARPS;
            if (works && g < count * GROUPS) {
                const float* row = projected + static_cast<size_t>(first + g / GROUPS) * stride;
                values[k] = __ldcg(row + 32 * (g % GROUPS) + lane);
            }
        }
#pragma unroll
        for (int k = 0; k < TURNS; ++k) {
            const int g = warp + k * Rows::WARPS;
            if (works && g < count * GROUPS) {
                round_group(silu(values[k] / COPIES), shared.low[g / GROUPS].row, RANK, g % GROUPS, lane);
            }
        }
        __syncthreads();
        if (works) {
            int q[16];
            float d[64 / Up::SCALE], m[64 / Up::SCALE];
            Up::unpack(w, col, q, d, m);
#pragma unroll
            for (int p = 0; p < ROUND; ++p) {
                if (p < count) {
                    int levels[16];
                    token_levels(shared.low[p].row, nullptr, false, col, levels);
                    const float* scales = reinterpret_cast<const float*>(shared.low[p].row + RANK);
                    float sum = 0.0f;
                    add_decoded<Up>(q, d, m, levels, col, scales, scales + RANK / 32, sum);
                    Rows::keep(shared.low[p].sums, warp, lane, sum);
                }
            }
        }
        __syncthreads();
        if (warp < count) {
            const int t = first + warp;
            float total = 0.0f;
#pragma unroll
            for (int c = 0; c < COPIES; ++c) {
                total += shared.mixing[t][c][lane] * sigmoid(Rows::gate(shared.low[warp].sums, c, lane));
            }
            const float value = total / COPIES;
            mixed[static_cast<size_t>(t) * DIM + first_col + lane] = value;
            if (rows != nullptr) {
                round_group(value, rows + t * int8_row_bytes(DIM), DIM, blockIdx.x, lane);
            }
        }
        // The tokens' sums and rows are read before the next tokens' take their memory.
        if (first + ROUND < tokens) {
            __syncthreads();
        }
    }
}

// Quads of 16 bytes that `rows` rows of `COLS` values of `Levels` take, for warm_l2.
template <typename Levels, int COLS>
__device__ __forceinline__ constexpr size_t quads_of(int rows) {
    return static_cast<size_t>(rows) * (COLS / Levels::VALUES) * sizeof(typename Levels::Block) / 16;
}

// A read whose streams stand as they are.
struct NoWrite {
    static constexpr bool ADDS = false;
};

// The write a read adds to the `streams` first: `out`, or with `picked` rows, PICKS a token, the parts of
// hyper_write_parts; value `from + c` of a token's row of `injections`, `stride` floats, weighs stream c.
template <int PICKS>
struct WaitingWrite {
    static constexpr bool ADDS = true;
    float* streams;
    const float *out, *gates, *picked, *injections;
    int stride, from;

    // Column `j` of token `t`'s output, `dim` wide.
    __device__ __forceinline__ float column(int dim, int t, int j) const {
        const float own = out[static_cast<size_t>(t) * dim + j];
        if (picked == nullptr) {
            return own;
        }
        const float gate = gates[t];
        float picks[PICKS];
#pragma unroll
        for (int k = 0; k < PICKS; ++k) {
            picks[k] = picked[(static_cast<size_t>(t) * PICKS + k) * dim + j];
        }
        float sum = 0.0f;
        sum += gate * own;
#pragma unroll
        for (int k = 0; k < PICKS; ++k) {
            sum = __fadd_rn(sum, picks[k]);
        }
        return sum;
    }
};

// Adds `write` to the `values` of an `own` thread, a column of each of its token's streams, and sums their squares as
// persist_norm_sums does: the last warps write a run of 32 columns each to `fresh`, of which warp c sums stream c's.
template <int COPIES, int DIM, int RUNS>
__device__ __forceinline__ void persist_write_sums(const auto& write, float* sums, int tokens, bool own,
                                                   float (&values)[COPIES], float (&fresh)[COPIES][RUNS][32]) {
    constexpr int APART = 32 * NORM_WARPS;
    static_assert(RUNS * APART == DIM, "whole runs of a warp's columns");
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int run = warp - (blockDim.x / 32 - 1 - RUNS), t = own ? warp : b / NORM_WARPS;
    const bool sums_here = b < NORM_WARPS * tokens, runs = sums_here && run >= 0 && run < RUNS;
    const int j = own ? 32 * b + lane : 32 * (b % NORM_WARPS) + lane + APART * run;
    if (own || runs) {
        const float out = write.column(DIM, t, j);
        float shares[COPIES];
#pragma unroll
        for (int c = 0; c < COPIES; ++c) {
            shares[c] = write.injections[static_cast<size_t>(t) * write.stride + write.from + c];
            if (runs) {
                values[c] = write.streams[(static_cast<size_t>(t) * COPIES + c) * DIM + j];
            }
        }
#pragma unroll
        for (int c = 0; c < COPIES; ++c) {
            values[c] = values[c] + out * write_weight(shares[c], COPIES);
            if (runs) {
                fresh[c][run][lane] = values[c];
            }
        }
    }
    if (!sums_here) {
        return;
    }
    __syncthreads();
    if (warp < COPIES) {
        float squares = 0.0f;
#pragma unroll
        for (int k = 0; k < RUNS; ++k) {
            const float value = fresh[warp][k][lane];
            squares += value * value;
        }
        squares = warp_sum(squares);
        if (lane == 0) {
            sums[NORM_WARPS * (COPIES * (b / NORM_WARPS) + warp) + b % NORM_WARPS] = squares;
        }
    }
}

// The shared memory of a single token's read: a write's columns, then the normed streams.
template <int COPIES, int DIM>
union OneShared {
    float fresh[COPIES][DIM / (32 * NORM_WARPS)][32];
    float normed[1][COPIES][32];
};

// The shared memory that a kernel gives its read of up to MOST tokens.
template <typename Down, int COPIES, int DIM, int RANK, int MOST>
using ReadShared = std::conditional_t<MOST == 1, OneShared<COPIES, DIM>, FewShared<Down, COPIES, DIM, RANK, MOST>>;

// `tokens` tokens' hyper reads after the `write` that waits, the bits of norm_rows, single_product and hyper_read_up;
// with APART their products with `inject` go to `injected`, summed behind the norms' `sums`, and the copies of the
// projections lie last there. The steps share `shared`. Returns the sense.
template <typename Down, typename Up, int COPIES, int DIM, int RANK, bool APART, int MOST, typename Write = NoWrite>
__device__ __forceinline__ unsigned hyper_read_persistent(const float* streams,
                                                          const float* __restrict__ weight,
                                                          const typename Down::Block* __restrict__ down,
                                                          const typename Up::Block* __restrict__ up,
                                                          const uint16_t* __restrict__ inject, float* projected,
                                                          float* __restrict__ mixed, uint8_t* __restrict__ rows,
                                                          float* __restrict__ injected, uint8_t* x_row, float* sums,
                                                          unsigned* arrived, int down_rows, int blocks, float eps,
                                                          ReadShared<Down, COPIES, DIM, RANK, MOST>& shared,
                                                          int tokens, int round = 1, const Write& write = {}) {
    constexpr int WIDTH = COPIES * DIM, WARPS = persist_warps(COPIES, RANK), WAITER = 32 * WARPS, PARTS = DIM / 32;
    constexpr Handing HANDING = handing<Up>(DIM, APART, Write::ADDS, MOST);
    static_assert(WIDTH % DOWN_STEP == 0 && WARPS % (WIDTH / DOWN_STEP) == 0,
                  "streams whole steps of a warp wide, a row's steps in a block");
    static_assert(read_chunks<Down>(WIDTH) <= 2 * WAITER, "a token's int8 row staged in two loads a thread");
    static_assert(DIM % 32 == 0 && COPIES <= MOST_COPIES && COPIES <= WARPS, "a warp a copy's 32 columns");
    static_assert(RANK % 64 == 0 && RANK / 32 <= WARPS, "a warp a group of the bottleneck, 64 of it a lane");
    static_assert(!std::is_same_v<Up, Q6KPairedLevels> || UpRows<COPIES, RANK>::WHOLE, "a row's steps in a warp");
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= blocks) {
        const uint4* weights[2] = {reinterpret_cast<const uint4*>(down), reinterpret_cast<const uint4*>(up)};
        const size_t quads[2] = {quads_of<Down, WIDTH>(down_rows), quads_of<Up, RANK>(WIDTH)};
        // More loads than 12 a thread would end after a single token's read.
        // TODO: find out why 12 loads are slower than 14 that load the same, with 3 to 6 spare blocks.
        warm_l2<MOST == 1 ? 12 : WARM_LOADS>(weights, quads, blocks, arrived + 1);
        return 0;
    }
    static_assert(MOST <= PERSIST_TOKENS && MOST <= WARPS, "tokens whose sums a block's warps add");
    constexpr int RUNS = DIM / (32 * NORM_WARPS);
    static_assert(!Write::ADDS || MOST <= WARPS - RUNS, "warps for the tokens beside those for a write's runs");
    unsigned sense = threadIdx.x == WAITER ? barrier_sense(arrived) : 0u;
    tokens = MOST <= 2 ? MOST : tokens;
    round = MOST == 2 ? 2 : round;
    // Warp `copy + COPIES turn` holds a column of stream `copy` of every TURNS-th token from `turn` on; before a write,
    // whose column of the output all streams take, warp t holds one of each of token t's streams.
    constexpr int TURNS = WARPS / COPIES < MOST ? WARPS / COPIES : MOST, EACH = (MOST + TURNS - 1) / TURNS;
    constexpr int HELD = Write::ADDS ? COPIES : EACH;
    const int copy = warp % COPIES, turn = warp / COPIES, first_col = 32 * b + lane;
    const bool deals = turn < TURNS && b < PARTS, holds = Write::ADDS ? warp < tokens && b < PARTS : deals;
    const auto token_of = [&](int k) { return Write::ADDS ? warp : turn + k * TURNS; };
    const auto copy_of = [&](int k) { return Write::ADDS ? k : copy; };
    float values[HELD] = {}, scales[HELD] = {}, into[COPIES] = {};
#pragma unroll
    for (int k = 0; k < HELD; ++k) {
        if (holds && token_of(k) < tokens) {
            values[k] = streams[static_cast<size_t>(token_of(k)) * WIDTH + copy_of(k) * DIM + first_col];
        }
        if (holds) {
            scales[k] = weight[copy_of(k) * DIM + first_col];
        }
    }
    // The weights of the warp's injection.
#pragma unroll
    for (int c = 0; c < COPIES; ++c) {
        if (APART && deals) {
            into[c] = from_bf16(inject[copy * WIDTH + c * DIM + first_col]);
        }
    }
    if constexpr (Write::ADDS) {
        persist_write_sums<COPIES, DIM>(write, sums, tokens, holds, values, shared.fresh);
    } else {
        persist_norm_sums<DIM>(streams, sums, COPIES, tokens, [] {});
    }
    float* parts = sums + NORM_WARPS * COPIES * tokens;
    float* copies = parts + (APART ? COPIES * PARTS * tokens : 0);
    const size_t row_bytes = int8_row_bytes(WIDTH);
    grid_barrier(arrived, sense, blocks, WAITER);
    if (holds) {
        float part[HELD];
#pragma unroll
        for (int k = 0; k < HELD; ++k) {
            const float* own_sums = sums + NORM_WARPS * (COPIES * token_of(k) + copy_of(k));
            part[k] = token_of(k) < tokens && lane < NORM_WARPS ? __ldcg(own_sums + lane) : 0.0f;
            if constexpr (Write::ADDS) {
                write.streams[static_cast<size_t>(warp) * WIDTH + k * DIM + first_col] = values[k];
            }
        }
#pragma unroll
        for (int k = 0; k < HELD; ++k) {
            const int t = token_of(k), c = copy_of(k);
            if (t < tokens) {
                values[k] = values[k] * rsqrtf(warp_sum(part[k]) / DIM + eps) * scales[k];
                round_group<HANDING.rows>(values[k], x_row + t * row_bytes, WIDTH, c * PARTS + b, lane,
                                          tokens * row_bytes);
            }
        }
    }
    // Puts the held values among the block's normed streams.
    const auto held = [&](float (&normed)[MOST][COPIES][32]) {
#pragma unroll
        for (int k = 0; k < HELD; ++k) {
            if (holds && token_of(k) < tokens) {
                normed[token_of(k)][copy_of(k)][lane] = values[k];
            }
        }
    };
    if constexpr (APART || MOST == 1) {
        held(shared.normed);
    }
    if constexpr (APART) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            const int t = turn + k * TURNS;
            if (deals && t < tokens) {
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < COPIES; ++c) {
                    sum = fmaf(into[c], shared.normed[t][c][lane], sum);
                }
                sum = warp_sum(sum);
                if (lane == 0) {
                    parts[(t * COPIES + copy) * PARTS + b] = sum;
                }
            }
        }
    }
    grid_barrier(arrived, sense, blocks, WAITER);
    constexpr int PROJECTED = HANDING.projected;
    const uint8_t* own_rows = x_row + b % HANDING.rows * tokens * row_bytes;
    if constexpr (MOST == 1) {
        persist_down<Down, WARPS, WIDTH, PROJECTED>(down, own_rows, projected, copies, down_rows);
    } else {
        if (round == 2) {
            persist_down_few<Down, 2, WARPS, WIDTH, PROJECTED>(down, own_rows, projected, copies, down_rows, tokens,
                                                               shared);
        } else {
            persist_down_few<Down, PERSIST_ROUND, WARPS, WIDTH, PROJECTED>(down, own_rows, projected, copies,
                                                                           down_rows, tokens, shared);
        }
    }
    // The waiting warp of a block an injection joins its parts.
    if (APART && warp == WARPS && b < tokens * COPIES) {
        float sum = 0.0f;
#pragma unroll
        for (int part = lane; part < PARTS; part += 32) {
            sum += __ldcg(parts + b * PARTS + part);
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            injected[b] = sum;
        }
    }
    constexpr bool EARLY = HANDING.early;
    typename Up::Words early;
    if (EARLY && b < PARTS) {
        load_up<Up, COPIES, DIM, RANK>(up, early);
    }
    grid_barrier(arrived, sense, blocks, WAITER);
    if (b < PARTS) {
        const float* own = projected;
        if constexpr (PROJECTED > 1) {
            own = copies + static_cast<size_t>(b % PROJECTED * tokens) * down_rows;
        }
        if constexpr (MOST == 1) {
            persist_mix<EARLY, Up, COPIES, DIM, RANK>(own, up, early, shared.normed[0], mixed, rows);
        } else {
            if (round == 2) {
                persist_mix_few<2, EARLY, Up, COPIES, DIM, RANK>(own, up, early, held, mixed, rows, down_rows, tokens,
                                                                 shared);
            } else {
                persist_mix_few<PERSIST_ROUND, EARLY, Up, COPIES, DIM, RANK>(own, up, early, held, mixed, rows,
                                                                             down_rows, tokens, shared);
            }
        }
    }
    return sense;
}

// The read through a down projection of `Down` and an up projection of `Up`, in this order in the kernel's name.
#define HYPER_READ_PERSISTENT(down_name, Down, up_name, Up, copies, dim, rank, apart, most, suffix)                    \
    extern "C" __global__ void __launch_bounds__(persist_threads(copies, rank), 1)                                     \
        hyper_read_persistent_##down_name##_##up_name##_##copies##_##dim##_##rank##suffix(                             \
            const float* __restrict__ streams, const float* __restrict__ weight, const Down::Block* __restrict__ down, \
            const Up::Block* __restrict__ up, const uint16_t* __restrict__ inject, float* projected,                   \
            float* __restrict__ mixed, uint8_t* __restrict__ rows, float* __restrict__ injected, uint8_t* x_row,       \
            float* sums, unsigned* arrived, int down_rows, int blocks, float eps, int tokens, int round) {             \
        __shared__ __align__(16) ReadShared<Down, copies, dim, rank, most> shared;                                     \
        hyper_read_persistent<Down, Up, copies, dim, rank, apart, most>(streams, weight, down, up, inject, projected,  \
                                                                        mixed, rows, injected, x_row, sums, arrived,   \
                                                                        down_rows, blocks, eps, shared, tokens, round);\
    }

// The read of HYPER_READ_PERSISTENT that adds the write that waits for it first: `out`, or its parts with `picks`
// picked experts a token.
#define HYPER_WRITE_READ(down_name, Down, up_name, Up, copies, dim, rank, apart, most, picks, suffix)                  \
    extern "C" __global__ void __launch_bounds__(persist_threads(copies, rank), 1)                                     \
        hyper_write_read_##down_name##_##up_name##_##copies##_##dim##_##rank##suffix(                                  \
            float* streams, const float* __restrict__ weight, const Down::Block* __restrict__ down,                    \
            const Up::Block* __restrict__ up, const uint16_t* __restrict__ inject, float* projected,                   \
            float* __restrict__ mixed, uint8_t* __restrict__ rows, float* __restrict__ injected, uint8_t* x_row,       \
            float* sums, unsigned* arrived, int down_rows, int blocks, float eps, int tokens, int round,               \
            const float* __restrict__ out, const float* __restrict__ gates, const float* __restrict__ picked,          \
            const float* __restrict__ injections, int stride, int from) {                                              \
        __shared__ __align__(16) ReadShared<Down, copies, dim, rank, most> shared;                                     \
        hyper_read_persistent<Down, Up, copies, dim, rank, apart, most>(                                               \
            streams, weight, down, up, inject, projected, mixed, rows, injected, x_row, sums, arrived, down_rows,      \
            blocks, eps, shared, tokens, round,                                                                        \
            WaitingWrite<picks>{streams, out, gates, picked, injections, stride, from});                               \
    }

// Qwen4-35B-A3B's streams: 4 copies of 2048, through a bottleneck of 256, for two tokens and for a few.
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, 2, _two)
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, PERSIST_TOKENS, _few)
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, 2, _two)
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, PERSIST_TOKENS, _few)
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 2, _two)
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, PERSIST_TOKENS, _few)
HYPER_READ_PERSISTENT(q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 2, _two)
HYPER_READ_PERSISTENT(q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, PERSIST_TOKENS, _few)
HYPER_READ_PERSISTENT(q6_k, Q6KPairedLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 2, _two)
HYPER_READ_PERSISTENT(q6_k, Q6KPairedLevels, q4_k, Q4KLevels, 4, 2048, 256, false, PERSIST_TOKENS, _few)
HYPER_READ_PERSISTENT(q6_k, Q6KPairedLevels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 2, _two)
HYPER_READ_PERSISTENT(q6_k, Q6KPairedLevels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, PERSIST_TOKENS, _few)

// Qwen3.8-Flash-Next's: 4 copies of 2560, through a bottleneck of 320, their injections in `down` or apart.
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, PERSIST_TOKENS, _few)
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, PERSIST_TOKENS, _apart_few)

// The reads of one token, of two and of a few that add a write first: Qwen4-35B-A3B's, 8 experts a token.
HYPER_WRITE_READ(q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, 1, 8, )
HYPER_WRITE_READ(q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, 2, 8, _two)
HYPER_WRITE_READ(q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, PERSIST_TOKENS, 8, _few)
HYPER_WRITE_READ(q8_0, Q8_0Levels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 1, 8, )
HYPER_WRITE_READ(q8_0, Q8_0Levels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 2, 8, _two)
HYPER_WRITE_READ(q8_0, Q8_0Levels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, PERSIST_TOKENS, 8, _few)
HYPER_WRITE_READ(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, 1, 8, )
HYPER_WRITE_READ(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, 2, 8, _two)
HYPER_WRITE_READ(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, PERSIST_TOKENS, 8, _few)
HYPER_WRITE_READ(q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 1, 8, )
HYPER_WRITE_READ(q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 2, 8, _two)
HYPER_WRITE_READ(q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, PERSIST_TOKENS, 8, _few)
HYPER_WRITE_READ(q6_k, Q6KPairedLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 1, 8, )
HYPER_WRITE_READ(q6_k, Q6KPairedLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 2, 8, _two)
HYPER_WRITE_READ(q6_k, Q6KPairedLevels, q4_k, Q4KLevels, 4, 2048, 256, false, PERSIST_TOKENS, 8, _few)
HYPER_WRITE_READ(q6_k, Q6KPairedLevels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 1, 8, )
HYPER_WRITE_READ(q6_k, Q6KPairedLevels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 2, 8, _two)
HYPER_WRITE_READ(q6_k, Q6KPairedLevels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, PERSIST_TOKENS, 8, _few)

// The most shared memory a block of a token's read in floats takes, in bytes, and what one of a few tokens' takes, with
// that for each token.
constexpr size_t FLOAT_SHARED = 73856, FLOATS_SHARED = 12416, FLOATS_SHARED_EACH = 4096;

// Adds the products of `N` values of 8-bit levels under `scale` with four floats each to `sums`, four after another.
template <int N>
__device__ __forceinline__ void add_hc8(const uint32_t (&levels)[N], float scale, const float4* x, float (&sums)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float4 four = x[i];
        sums[i] = fmaf(hc8_value(levels[i], 0, scale), four.x, sums[i]);
        sums[i] = fmaf(hc8_value(levels[i], 1, scale), four.y, sums[i]);
        sums[i] = fmaf(hc8_value(levels[i], 2, scale), four.z, sums[i]);
        sums[i] = fmaf(hc8_value(levels[i], 3, scale), four.w, sums[i]);
    }
}

// The rows of a read's matrices in bf16. A lane of matrix_bf16 multiplies every 32nd column, one after another: a
// thread here stands for 1, 2 or 8 neighbouring lanes of a row's warp and adds each one's products in that order.
struct Bf16Rows {
    using Value = uint16_t;
    __host__ __device__ static constexpr size_t bytes(int cols) { return sizeof(uint16_t) * cols; }

    // Adds the lane's products of a row's `COLS` columns with `x` to `sum`.
    template <int COLS>
    __device__ __forceinline__ static void add_lane(const uint4* row, const float* x, float& sum) {
        const int lane = threadIdx.x % 32;
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row) + lane;
#pragma unroll
        for (int k = 0; k < COLS / 32; ++k) {
            sum = fmaf(from_bf16(w[32 * k]), x[32 * k + lane], sum);
        }
    }

    // Adds the products of lanes 2 `pair` and the next of `ROWS` rows' `COLS` columns with `x` to `sums`.
    template <int COLS, int ROWS>
    __device__ __forceinline__ static void add_pairs(const uint4* rows, const float* x, int pair,
                                                     float (&sums)[ROWS][2]) {
        const float2* from = reinterpret_cast<const float2*>(x) + pair;
        const uint32_t* w = reinterpret_cast<const uint32_t*>(rows) + pair;
#pragma unroll
        for (int k = 0; k < COLS / 32; ++k) {
            const float2 v = from[16 * k];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint32_t two = w[r * (COLS / 2) + 16 * k];
                sums[r][0] = fmaf(__uint_as_float(two << 16), v.x, sums[r][0]);
                sums[r][1] = fmaf(__uint_as_float(two & 0xFFFF0000u), v.y, sums[r][1]);
            }
        }
    }

    // The values of a row of `RANK` that lanes 8 `eighth` to the seventh after it multiply, loaded in `LOADS` parts.
    template <int RANK>
    struct Eighth {
        static constexpr int LOADS = RANK / 32;
        uint4 values[LOADS];

        __device__ __forceinline__ void load(const uint16_t* row, int eighth, int k, bool here) {
            const uint4* from = reinterpret_cast<const uint4*>(row) + eighth;
            values[k] = here ? __ldcg(from + 4 * k) : make_uint4(0, 0, 0, 0);
        }
        __device__ __forceinline__ void add(const float* x, int eighth, float (&sums)[8]) const {
            const float4* from = reinterpret_cast<const float4*>(x) + eighth * 2;
#pragma unroll
            for (int k = 0; k < LOADS; ++k) {
                const float4 a = from[8 * k], b = from[8 * k + 1];
                const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                const uint32_t pairs[4] = {values[k].x, values[k].y, values[k].z, values[k].w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t two = pairs[i / 2];
                    sums[i] = fmaf(__uint_as_float(i % 2 == 0 ? two << 16 : two & 0xFFFF0000u), v[i], sums[i]);
                }
            }
        }
    };

    // The values of such a row that lanes 2 `pair` and the next multiply.
    template <int RANK>
    struct Pair {
        uint32_t values[RANK / 32];

        __device__ __forceinline__ void load(const uint16_t* row, int pair, bool here) {
            const uint32_t* from = reinterpret_cast<const uint32_t*>(row) + pair;
#pragma unroll
            for (int k = 0; k < RANK / 32; ++k) {
                values[k] = here ? __ldcg(from + 16 * k) : 0u;
            }
        }
        __device__ __forceinline__ void add(const float* x, int pair, float (&sums)[2]) const {
            const float2* from = reinterpret_cast<const float2*>(x) + pair;
#pragma unroll
            for (int k = 0; k < RANK / 32; ++k) {
                const float2 v = from[16 * k];
                sums[0] = fmaf(__uint_as_float(values[k] << 16), v.x, sums[0]);
                sums[1] = fmaf(__uint_as_float(values[k] & 0xFFFF0000u), v.y, sums[1]);
            }
        }
    };
};

// The same in HC8, where a lane of matrix_hc8 multiplies 4 neighbouring columns of every 128.
struct Hc8Rows {
    using Value = BlockHc8;
    __host__ __device__ static constexpr size_t bytes(int cols) { return cols / 64 * sizeof(BlockHc8); }

    template <int COLS>
    __device__ __forceinline__ static void add_lane(const uint4* row, const float* x, float& sum) {
        const BlockHc8* blocks = reinterpret_cast<const BlockHc8*>(row);
        float sums[1] = {sum};
#pragma unroll
        for (int k = 0; k < COLS / 128; ++k) {
            const int col = 128 * k + 4 * (threadIdx.x % 32);
            const uint32_t levels[1] = {hc8_levels(blocks, col)};
            add_hc8(levels, hc8_scale(blocks, col), reinterpret_cast<const float4*>(x + col), sums);
        }
        sum = sums[0];
    }

    template <int COLS, int ROWS>
    __device__ __forceinline__ static void add_pairs(const uint4* rows, const float* x, int pair,
                                                     float (&sums)[ROWS][2]) {
        const BlockHc8* blocks = reinterpret_cast<const BlockHc8*>(rows);
#pragma unroll
        for (int k = 0; k < COLS / 128; ++k) {
            const int col = 128 * k + 8 * pair;
            const float4* from = reinterpret_cast<const float4*>(x + col);
            const float4 v[2] = {from[0], from[1]};
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const BlockHc8* row = blocks + r * (COLS / 64);
                const uint32_t levels[2] = {hc8_levels(row, col), hc8_levels(row, col + 4)};
                add_hc8(levels, hc8_scale(row, col), v, sums[r]);
            }
        }
    }

    template <int RANK>
    struct Eighth {
        // Columns of a load, and loads of a thread's 32 of every 128 columns.
        static constexpr int EACH = 8, TURN = 4, LOADS = (RANK + 127) / 128 * TURN;
        uint32_t levels[LOADS][2];
        float scales[LOADS / TURN];

        // The first column of load `k`, past the row's last for a thread with none.
        __device__ __forceinline__ static int col(int eighth, int k) {
            return 128 * (k / TURN) + 32 * eighth + EACH * (k % TURN);
        }
        __device__ __forceinline__ static bool has(int eighth, int k) {
            return RANK % 128 == 0 || col(eighth, k) < RANK;
        }
        __device__ __forceinline__ void load(const BlockHc8* row, int eighth, int k, bool here) {
            const bool loads = here && has(eighth, k);
            const int at = col(eighth, k);
            const uint32_t* from = reinterpret_cast<const uint32_t*>(row[at / 64].levels + at % 64);
            levels[k][0] = loads ? __ldcg(from) : 0u;
            levels[k][1] = loads ? __ldcg(from + 1) : 0u;
            if (k % TURN == 0) {
                scales[k / TURN] = loads ? hc8_scale(row, at) : 0.0f;
            }
        }
        __device__ __forceinline__ void add(const float* x, int eighth, float (&sums)[8]) const {
#pragma unroll
            for (int k = 0; k < LOADS; ++k) {
                if (has(eighth, k)) {
                    float two[2] = {sums[2 * (k % TURN)], sums[2 * (k % TURN) + 1]};
                    add_hc8(levels[k], scales[k / TURN], reinterpret_cast<const float4*>(x + col(eighth, k)), two);
                    sums[2 * (k % TURN)] = two[0];
                    sums[2 * (k % TURN) + 1] = two[1];
                }
            }
        }
    };

    template <int RANK>
    struct Pair {
        static constexpr int LOADS = (RANK + 127) / 128;
        uint32_t levels[LOADS][2];
        float scales[LOADS];

        __device__ __forceinline__ static bool has(int pair, int k) {
            return RANK % 128 == 0 || 128 * k + 8 * pair < RANK;
        }
        __device__ __forceinline__ void load(const BlockHc8* row, int pair, bool here) {
#pragma unroll
            for (int k = 0; k < LOADS; ++k) {
                const bool loads = here && has(pair, k);
                const int at = 128 * k + 8 * pair;
                const uint32_t* from = reinterpret_cast<const uint32_t*>(row[at / 64].levels + at % 64);
                levels[k][0] = loads ? __ldcg(from) : 0u;
                levels[k][1] = loads ? __ldcg(from + 1) : 0u;
                scales[k] = loads ? hc8_scale(row, at) : 0.0f;
            }
        }
        __device__ __forceinline__ void add(const float* x, int pair, float (&sums)[2]) const {
#pragma unroll
            for (int k = 0; k < LOADS; ++k) {
                if (has(pair, k)) {
                    add_hc8(levels[k], scales[k], reinterpret_cast<const float4*>(x + 128 * k + 8 * pair), sums);
                }
            }
        }
    };
};

// Reads through matrices of `Rows` in floats: `down` by steps of STEP columns from a ring in shared memory, `up` from
// registers.
template <typename Arch, typename Rows, int COPIES, int DIM, int RANK>
struct FloatRead {
    // Steps of `down` in flight or in use, for a token and for a few.
    static constexpr int RING = 8, FEW_RING = 2;
    static constexpr int WARPS = 4 * COPIES, THREADS = 32 * WARPS, WIDTH = COPIES * DIM, PARTS = DIM / 32;
    static constexpr int STEP = 512, STEPS = WIDTH / STEP;
    // Quads of 16 bytes of a step's weights, in a row and in all.
    static constexpr int ROW_QUADS = Rows::bytes(STEP) / 16, WEIGHTS = COPIES * ROW_QUADS;
    static_assert(COPIES % 2 == 0 && DIM % STEP == 0 && RANK % 32 == 0 && WEIGHTS <= THREADS, "whole steps and rows");
    static_assert(Rows::bytes(STEP) % 16 == 0, "whole quads");
    using Value = typename Rows::Value;
    using Up = typename Rows::template Eighth<RANK>;

    // A token's bottleneck, and its gates of the block's columns.
    struct Mix {
        float low[RANK], gates[COPIES][32];
    };

    // What a block shares for a token: the normed streams, the norms' partial sums, and the ring, whose place the mix
    // takes after its last step.
    struct Shared {
        float x[WIDTH], partial[COPIES][NORM_WARPS];
        union {
            uint4 ring[RING][WEIGHTS];
            Mix mix;
        };
    };

    // And for a few: the norms' factors, the normed values the block mixes, and the ring's weights, whose place the
    // mixes take, and normed columns, a line a token for each step.
    struct FewShared {
        float factors[PERSIST_TOKENS][COPIES], normed[PERSIST_TOKENS][COPIES][32];
        uint4 ring[FEW_RING][WEIGHTS];
        float columns[][STEP];
    };
    static_assert(offsetof(FewShared, columns) <= FLOATS_SHARED &&
                      sizeof(float) * STEP * FEW_RING <= FLOATS_SHARED_EACH && sizeof(Mix) <= FLOATS_SHARED_EACH,
                  "what a launch gives a block");

    // Row `row` of a matrix of `cols` columns.
    __device__ __forceinline__ static const Value* row_of(const Value* matrix, size_t row, int cols) {
        return matrix + row * (Rows::bytes(cols) / sizeof(Value));
    }

    // Quads of 16 bytes of `down`, which has `rows` rows, and of `up`.
    __device__ __forceinline__ static size_t down_quads(int rows) { return rows * (Rows::bytes(WIDTH) / 16); }
    __device__ __forceinline__ static size_t up_quads() { return WIDTH * Rows::bytes(RANK) / 16; }

    // Copies the thread's quad of `step`'s columns of the block's rows of `down`, which has `rows`, to its place in the
    // ring.
    template <int SLOTS>
    __device__ __forceinline__ static void copy_weights(uint4 (&ring)[SLOTS][WEIGHTS], const Value* down, int rows,
                                                        int step) {
        const int at = threadIdx.x, row = COPIES * blockIdx.x + at / ROW_QUADS;
        if (step < STEPS && at < WEIGHTS && row < rows) {
            const uint4* from = reinterpret_cast<const uint4*>(row_of(down, row, WIDTH));
            Arch::copy_16(&ring[step % SLOTS][at], from + ROW_QUADS * step + at % ROW_QUADS, 16);
        }
    }

    // Loads the thread's values of the block's rows of `up`, an eighth of a warp's lanes', in the parts `first..end`.
    __device__ __forceinline__ static void load_up(const Value* up, Up& held, int first, int end) {
        const int at = threadIdx.x / 4;
        const Value* row = row_of(up, static_cast<size_t>(at / 32) * DIM + 32 * blockIdx.x + at % 32, RANK);
        const bool here = threadIdx.x < THREADS && blockIdx.x < PARTS;
#pragma unroll
        for (int k = first; k < end; ++k) {
            held.load(row, threadIdx.x % 4, k, here);
        }
    }

    // The gate of the thread's row of `up` before its sigmoid, alike in the row's 4 threads: the row's `held` values
    // times the bottleneck `low`, with the bits of the matrix's own kernel, whose lane 8 (threadIdx.x % 4) + i sums as
    // `sums[i]`.
    __device__ __forceinline__ static float gate(const Up& held, const float* low) {
        float sums[8] = {};
        held.add(low, threadIdx.x % 4, sums);
        // The sums join in warp_sum's order: 16 and 8 lanes apart in the row's other threads, then within the thread.
#pragma unroll
        for (int offset = 2; offset > 0; offset /= 2) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], offset);
            }
        }
#pragma unroll
        for (int half = 4; half > 0; half /= 2) {
#pragma unroll
            for (int i = 0; i < half; ++i) {
                sums[i] += sums[i + half];
            }
        }
        return sums[0];
    }

    // Rows of `up` that a thread of a few tokens' read multiplies, each for 2 lanes of its warp.
    static constexpr int FEW_ROWS = 4;
    using FewUps = typename Rows::template Pair<RANK>[FEW_ROWS];

    // Where those rows lie: their copy, and the first of them among its 32 columns.
    __device__ __forceinline__ static int few_copy() { return threadIdx.x / 128; }
    __device__ __forceinline__ static int few_row() { return threadIdx.x % 128 / 16 * FEW_ROWS; }

    // Loads them for load_up's block.
    __device__ __forceinline__ static void load_few_ups(const Value* up, FewUps& held) {
        const size_t first = static_cast<size_t>(few_copy()) * DIM + 32 * blockIdx.x + few_row();
        const bool here = threadIdx.x < THREADS && blockIdx.x < PARTS;
#pragma unroll
        for (int r = 0; r < FEW_ROWS; ++r) {
            held[r].load(row_of(up, first + r, RANK), threadIdx.x % 16, here);
        }
    }

    // Puts the gates of the rows `held` for the bottleneck `low` in their places, with the bits of `gate`.
    __device__ __forceinline__ static void put_few_gates(const FewUps& held, const float* low,
                                                         float (&gates)[COPIES][32]) {
        const int pair = threadIdx.x % 16;
        float sums[FEW_ROWS][2] = {};
#pragma unroll
        for (int r = 0; r < FEW_ROWS; ++r) {
            held[r].add(low, pair, sums[r]);
        }
        // warp_sum's order, 16, 8, 4 and 2 lanes apart: threads that far apart share out the rows they both hold.
        const auto join = [](float mine, float theirs, int offset) {
            return mine + __shfl_xor_sync(0xffffffffu, theirs, offset);
        };
        const int high = pair / 8, low_half = pair / 4 % 2, last = pair / 2 % 2;
        float two[2][2], one[2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = i / 2, half = i % 2;
            two[row][half] = join(high ? sums[row + 2][half] : sums[row][half],
                                  high ? sums[row][half] : sums[row + 2][half], 8);
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            one[half] = join(low_half ? two[1][half] : two[0][half], low_half ? two[0][half] : two[1][half], 4);
        }
        float sum = join(last ? one[1] : one[0], last ? one[0] : one[1], 2);
        sum = join(sum, sum, 1);
        sum = join(sum, sum, 2);
        if (pair % 4 == 0) {
            gates[few_copy()][few_row() + 2 * high + low_half] = sum;
        }
    }

    // Puts a row's `gate` from the first of its 4 threads into its place among the token's gates.
    __device__ __forceinline__ static void put_gate(float (&gates)[COPIES][32], float gate) {
        if (threadIdx.x % 4 == 0) {
            gates[threadIdx.x / 128][threadIdx.x / 4 % 32] = gate;
        }
    }

    // A warp: a token's mix of the block's columns, as hyper_mix gives it, into its row of `mixed`, and their int8
    // group unless `rows` is null; `normed` gives the lane's value of each copy's normed stream.
    __device__ __forceinline__ static void mix(const float (&gates)[COPIES][32], float* mixed, uint8_t* rows,
                                               const auto& normed) {
        const int lane = threadIdx.x % 32;
        float total = 0.0f;
#pragma unroll
        for (int c = 0; c < COPIES; ++c) {
            total = fmaf(normed(c), sigmoid(gates[c][lane]), total);
        }
        const float value = total / COPIES;
        mixed[32 * blockIdx.x + lane] = value;
        if (rows != nullptr) {
            round_group(value, rows, DIM, blockIdx.x, lane);
        }
    }
};

// A token's read through `down` and `up` in `Rows`, the bits of norm_rows, the matrices' own kernels, hyper_low and
// hyper_mix; each block norms the streams itself; spare blocks warm the L2.
// TODO: hand on copies of the projections, as the read of a few tokens does, and time it.
template <typename Arch, typename Rows, int COPIES, int DIM, int RANK>
__device__ __forceinline__ void hyper_read_floats(const float* __restrict__ streams, const float* __restrict__ weight,
                                                  const typename Rows::Value* __restrict__ down,
                                                  const typename Rows::Value* __restrict__ up,
                                                  float* projected, float* __restrict__ mixed,
                                                  uint8_t* __restrict__ rows, unsigned* arrived, int down_rows,
                                                  int blocks, float eps) {
    using Read = FloatRead<Arch, Rows, COPIES, DIM, RANK>;
    static_assert(sizeof(typename Read::Shared) <= FLOAT_SHARED, "what a launch gives a block");
    constexpr int NORM = 32 * NORM_WARPS, EACH = DIM / NORM, AT_ONCE = Read::THREADS / NORM, ROUNDS = COPIES / AT_ONCE;
    constexpr int RING = Read::RING, STEP = Read::STEP, WAITER = Read::THREADS;
    static_assert(DIM % NORM == 0, "whole rounds of a norm's threads");
    extern __shared__ __align__(16) uint8_t memory[];
    auto& shared = *reinterpret_cast<typename Read::Shared*>(memory);
    const int b = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    if (b >= blocks) {
        const uint4* weights[2] = {reinterpret_cast<const uint4*>(down), reinterpret_cast<const uint4*>(up)};
        const size_t quads[2] = {Read::down_quads(down_rows), Read::up_quads()};
        // TODO: a form that leaves these blocks idle, for yas to time against this.
        warm_l2<12>(weights, quads, blocks, arrived + 1);
        return;
    }
    const bool works = warp < Read::WARPS;
    unsigned sense = tid == WAITER ? barrier_sense(arrived) : 0u;
    // The block's threads take `AT_ONCE` streams a round, each the values that norm_rows' thread sums.
    const int first = tid / NORM * DIM + tid % NORM;
    float values[ROUNDS][EACH], scales[ROUNDS][EACH];
#pragma unroll
    for (int i = 0; i < ROUNDS * EACH; ++i) {
        const int at = first + i / EACH * AT_ONCE * DIM + i % EACH * NORM;
        values[i / EACH][i % EACH] = works ? streams[at] : 0.0f;
        scales[i / EACH][i % EACH] = works ? weight[at] : 0.0f;
    }
    // A step's group of copies, empty past the last step.
    const auto copy = [&](int step) {
        Read::copy_weights(shared.ring, down, down_rows, step);
        Arch::copies_grouped();
    };
    for (int s = 0; s < RING; ++s) {
        copy(s);
    }
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        float squares = 0.0f;
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            squares = fmaf(values[r][k], values[r][k], squares);
        }
        squares = warp_sum(squares);
        if (works && lane == 0) {
            shared.partial[r * AT_ONCE + tid / NORM][warp % NORM_WARPS] = squares;
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const float part = works && lane < NORM_WARPS ? shared.partial[r * AT_ONCE + tid / NORM][lane] : 0.0f;
        const float factor = rsqrtf(warp_sum(part) / DIM + eps);
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            if (works) {
                shared.x[first + r * AT_ONCE * DIM + k * NORM] = renormed(values[r][k], factor, scales[r][k]);
            }
        }
    }
    float sum = 0.0f;
    const auto take = [&](int step) {
        Arch::template copies_pending<RING - 1>();
        __syncthreads();
        if (warp < COPIES) {
            const uint4* row = shared.ring[step % RING] + Read::ROW_QUADS * warp;
            Rows::template add_lane<STEP>(row, shared.x + STEP * step, sum);
        }
        __syncthreads();
    };
    for (int s = 0; s < Read::STEPS - RING; ++s) {
        take(s);
        copy(s + RING);
    }
    // `up` loads over the last steps, behind all of `down`, and arrives while the blocks wait and take the bottleneck.
    typename Read::Up held;
    constexpr int LOADS = Read::Up::LOADS;
#pragma unroll
    for (int i = 0; i < RING; ++i) {
        Read::load_up(up, held, LOADS * i / RING, LOADS * (i + 1) / RING);
        take(Read::STEPS - RING + i);
        copy(Read::STEPS + i);
    }
    const int row = COPIES * b + warp;
    if (warp < COPIES && row < down_rows) {
        sum = warp_sum(sum);
        if (lane == 0) {
            projected[row] = sum;
        }
    }
    grid_barrier(arrived, sense, blocks, WAITER);
    if (b >= Read::PARTS) {
        return;
    }
    if (tid < RANK) {
        shared.mix.low[tid] = silu(__ldcg(projected + tid) / COPIES);
    }
    __syncthreads();
    if (works) {
        Read::put_gate(shared.mix.gates, Read::gate(held, shared.mix.low));
    }
    __syncthreads();
    if (warp == 0) {
        Read::mix(shared.mix.gates, mixed, rows, [&](int c) { return shared.x[c * DIM + 32 * b + lane]; });
    }
}

// TODO: kernels for two tokens alone: a read of 2048 columns in 27.96 us for 29.08 on an RTX 2080 Ti, 20.94 for 21.15 on an A40.
// A read of up to PERSIST_TOKENS tokens through `down` and `up` in `Rows`, each with hyper_read_floats' bits. The
// blocks norm their columns into `x`, from which each stages all of them; a thread multiplies what 2 lanes take of a
// token's columns with EACH_ROWS rows of `down`, and of its bottleneck with FEW_ROWS of `up`.
// TODO: time a ring of 4 steps for streams of 2,560 values: 1.1 us sooner at 4 tokens on an A40, above Turing's memory.
template <typename Arch, typename Rows, int COPIES, int DIM, int RANK>
__device__ __forceinline__ void hyper_read_floats_few(const float* __restrict__ streams,
                                                      const float* __restrict__ weight,
                                                      const typename Rows::Value* __restrict__ down,
                                                      const typename Rows::Value* __restrict__ up, float* projected,
                                                      float* __restrict__ mixed, uint8_t* __restrict__ rows, float* x,
                                                      float* sums, unsigned* arrived, int down_rows, int blocks,
                                                      float eps, int tokens) {
    using Read = FloatRead<Arch, Rows, COPIES, DIM, RANK>;
    using Mix = typename Read::Mix;
    constexpr int EACH_ROWS = 2, GROUPS = COPIES / EACH_ROWS, PAIRS = 16, QUADS = Read::STEP / 4;
    constexpr int RING = Read::FEW_RING, STEP = Read::STEP, STEPS = Read::STEPS;
    constexpr int WARPS = Read::WARPS, THREADS = Read::THREADS, WAITER = THREADS;
    static_assert(PAIRS * GROUPS * PERSIST_TOKENS <= THREADS, "a thread for each token's rows and pair of columns");
    static_assert(PROJECTED_COPIES <= PAIRS, "a thread a copy");
    extern __shared__ __align__(16) uint8_t memory[];
    auto& shared = *reinterpret_cast<typename Read::FewShared*>(memory);
    const int b = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    if (b >= blocks) {
        return;
    }
    const bool works = warp < WARPS;
    unsigned sense = tid == WAITER ? barrier_sense(arrived) : 0u;
    // The columns that the block mixes: warp w holds copy w % COPIES of tokens w / COPIES, TURNS more and so on.
    constexpr int TURNS = WARPS / COPIES, EACH = PERSIST_TOKENS / TURNS;
    const int copy_of = warp % COPIES, turn = warp / COPIES, column = copy_of * DIM + 32 * b + lane;
    const bool deals = works && b < Read::PARTS;
    const float scale = deals ? weight[column] : 0.0f;
    float values[EACH] = {};
#pragma unroll
    for (int k = 0; k < EACH; ++k) {
        if (deals && turn + k * TURNS < tokens) {
            values[k] = streams[static_cast<size_t>(turn + k * TURNS) * Read::WIDTH + column];
        }
    }
    persist_norm_sums<DIM>(streams, sums, COPIES, tokens, [] {});
    grid_barrier(arrived, sense, blocks, WAITER);
#pragma unroll
    for (int i = 0; i < PERSIST_TOKENS * COPIES; i += WARPS) {
        const int stream = i + warp;
        const bool here = works && stream < tokens * COPIES;
        const float part = here && lane < NORM_WARPS ? __ldcg(sums + NORM_WARPS * stream + lane) : 0.0f;
        const float factor = rsqrtf(warp_sum(part) / DIM + eps);
        if (here && lane == 0) {
            shared.factors[stream / COPIES][stream % COPIES] = factor;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < EACH; ++k) {
        const int t = turn + k * TURNS;
        if (deals && t < tokens) {
            const float value = renormed(values[k], shared.factors[t][copy_of], scale);
            shared.normed[t][copy_of][lane] = value;
            x[static_cast<size_t>(t) * Read::WIDTH + column] = value;
        }
    }
    grid_barrier(arrived, sense, blocks, WAITER);
    // A step's normed columns in the ring, a line a token.
    const auto columns = [&](int step, int token) { return shared.columns[step % RING * tokens + token]; };
    // The columns go ahead of the weights, as a multiprocessor's loads arrive in order and the L2 holds the columns.
    const auto copy = [&](int step) {
        for (int at = tid; works && step < STEPS && at < tokens * QUADS; at += THREADS) {
            const int t = at / QUADS, col = at % QUADS * 4;
            Arch::copy_16(columns(step, t) + col, x + static_cast<size_t>(t) * Read::WIDTH + STEP * step + col, 16);
        }
        Read::copy_weights(shared.ring, down, down_rows, step);
        Arch::copies_grouped();
    };
    for (int s = 0; s < RING; ++s) {
        copy(s);
    }
    const int role = tid / PAIRS, pair = tid % PAIRS, token = role / GROUPS, group = role % GROUPS;
    const bool multiplies = works && token < tokens;
    float products[EACH_ROWS][2] = {};
    const auto take = [&](int step) {
        Arch::template copies_pending<RING - 1>();
        __syncthreads();
        if (multiplies) {
            const uint4* its = shared.ring[step % RING] + group * EACH_ROWS * Read::ROW_QUADS;
            Rows::template add_pairs<STEP>(its, columns(step, token), pair, products);
        }
        __syncthreads();
    };
    for (int s = 0; s < STEPS - RING; ++s) {
        take(s);
        copy(s + RING);
    }
    typename Read::FewUps held;
    Read::load_few_ups(up, held);
    for (int s = STEPS - RING; s < STEPS; ++s) {
        take(s);
        // An empty group, as copies_pending counts one a step.
        Arch::copies_grouped();
    }
    // The sums join in warp_sum's order: 16, 8, 4 and 2 lanes apart in the row's other threads, then in the thread.
    float* copies = sums + static_cast<size_t>(NORM_WARPS * COPIES) * tokens;
    const auto copied = [&](int copy, int t) { return copies + static_cast<size_t>(copy * tokens + t) * down_rows; };
#pragma unroll
    for (int r = 0; r < EACH_ROWS; ++r) {
#pragma unroll
        for (int offset = PAIRS / 2; offset > 0; offset /= 2) {
            products[r][0] += __shfl_xor_sync(0xffffffffu, products[r][0], offset);
            products[r][1] += __shfl_xor_sync(0xffffffffu, products[r][1], offset);
        }
        const int row = COPIES * b + group * EACH_ROWS + r;
        const float sum = products[r][0] + products[r][1];
        if (multiplies && row < down_rows) {
            if (pair == 0) {
                projected[static_cast<size_t>(token) * down_rows + row] = sum;
            }
            if (pair < PROJECTED_COPIES) {
                copied(pair, token)[row] = sum;
            }
        }
    }
    grid_barrier(arrived, sense, blocks, WAITER);
    if (b >= Read::PARTS) {
        return;
    }
    Mix* mix = reinterpret_cast<Mix*>(shared.ring);
    for (int i = tid; works && i < tokens * RANK; i += THREADS) {
        const int t = i / RANK, col = i % RANK;
        mix[t].low[col] = silu(__ldcg(copied(b % PROJECTED_COPIES, t) + col) / COPIES);
    }
    __syncthreads();
    for (int t = 0; works && t < tokens; ++t) {
        Read::put_few_gates(held, mix[t].low, mix[t].gates);
    }
    __syncthreads();
    if (warp < tokens) {
        uint8_t* its_rows = rows == nullptr ? nullptr : rows + warp * int8_row_bytes(DIM);
        Read::mix(mix[warp].gates, mixed + static_cast<size_t>(warp) * DIM, its_rows,
                  [&](int c) { return shared.normed[warp][c][lane]; });
    }
}

// HYPER_READ_PERSISTENT of a token through `down`, which holds the injections too, and `up`, both of type `name` in
// `Rows`.
#define HYPER_READ_FLOATS(Arch, name, Rows, copies, dim, rank)                                                         \
    extern "C" __global__ void __launch_bounds__((FloatRead<Arch, Rows, copies, dim, rank>::THREADS + 32), 1)          \
        hyper_read_persistent_##name##_##name##_##copies##_##dim##_##rank(                                             \
            const float* __restrict__ streams, const float* __restrict__ weight, const Rows::Value* __restrict__ down, \
            const Rows::Value* __restrict__ up, const uint16_t*, float* projected, float* __restrict__ mixed,          \
            uint8_t* __restrict__ rows, float*, uint8_t*, float*, unsigned* arrived, int down_rows, int blocks,        \
            float eps, int) {                                                                                          \
        hyper_read_floats<Arch, Rows, copies, dim, rank>(streams, weight, down, up, projected, mixed, rows, arrived,   \
                                                         down_rows, blocks, eps);                                      \
    }

// HYPER_READ_FLOATS of up to PERSIST_TOKENS tokens.
#define HYPER_READ_FLOATS_FEW(Arch, name, Rows, copies, dim, rank)                                                     \
    extern "C" __global__ void __launch_bounds__((FloatRead<Arch, Rows, copies, dim, rank>::THREADS + 32), 1)          \
        hyper_read_persistent_##name##_##name##_##copies##_##dim##_##rank##_few(                                       \
            const float* __restrict__ streams, const float* __restrict__ weight, const Rows::Value* __restrict__ down, \
            const Rows::Value* __restrict__ up, const uint16_t*, float* projected, float* __restrict__ mixed,          \
            uint8_t* __restrict__ rows, float*, uint8_t* x, float* sums, unsigned* arrived, int down_rows, int blocks, \
            float eps, int tokens) {                                                                                   \
        hyper_read_floats_few<Arch, Rows, copies, dim, rank>(streams, weight, down, up, projected, mixed, rows,        \
                                                             reinterpret_cast<float*>(x), sums, arrived, down_rows,    \
                                                             blocks, eps, tokens);                                     \
    }

// Rows of the router a block of the routed read multiplies, a warp a row, and the threads of the block that routes.
constexpr int ROUTE_ROWS = 4, ROUTE_THREADS = 256;

// The barrier of the routing block's first ROUTE_THREADS threads, and what a block does before it first waits there.
#ifdef __HIP__
__device__ __forceinline__ void start_route_sync() { start_wave_barriers(); }
__device__ __forceinline__ void route_sync() { waves_sync(0, ROUTE_THREADS / 32); }
#else
__device__ __forceinline__ void start_route_sync() {}
__device__ __forceinline__ void route_sync() { asm volatile("bar.sync 1, %0;" ::"n"(ROUTE_THREADS) : "memory"); }
#endif

// A router's value as a float, from an f32 or a bf16 one.
__device__ __forceinline__ float router_value(float value) { return value; }
__device__ __forceinline__ float router_value(uint16_t value) { return from_bf16(value); }

// A spare block of a routed read warms the router after the read's weights, which leaves the read no spare block.
template <typename Down, typename Up, typename Router, int COPIES, int DIM, int RANK, int EXPERTS>
__device__ __forceinline__ void warm_routed(const typename Down::Block* down, const typename Up::Block* up,
                                            const Router* router, int down_rows, int blocks, unsigned* arrived) {
    const uint4* regions[3] = {reinterpret_cast<const uint4*>(down), reinterpret_cast<const uint4*>(up),
                               reinterpret_cast<const uint4*>(router)};
    const size_t quads[3] = {quads_of<Down, COPIES * DIM>(down_rows), quads_of<Up, RANK>(COPIES * DIM),
                             static_cast<size_t>(EXPERTS) * DIM * sizeof(Router) / 16};
    warm_l2<WARM_LOADS>(regions, quads, blocks, arrived + 1);
}

// A token's hyper_read_persistent, then its route over the rows of `router`, of float for f32 or uint16_t for bf16: the
// bits of matrix_f32 or matrix_bf16 and route.
template <typename Down, typename Up, typename Router, int COPIES, int DIM, int RANK, int EXPERTS, int USED>
__device__ __forceinline__ void hyper_read_routed(const float* __restrict__ streams, const float* __restrict__ weight,
                                                  const typename Down::Block* __restrict__ down,
                                                  const typename Up::Block* __restrict__ up, float* projected,
                                                  float* __restrict__ mixed, uint8_t* __restrict__ rows,
                                                  uint8_t* x_row, float* sums, unsigned* arrived,
                                                  const Router* __restrict__ router,
                                                  const float* __restrict__ bias, float* logits, unsigned* ids,
                                                  float* weights, int down_rows, int blocks, float eps) {
    constexpr int ROUTERS = EXPERTS / ROUTE_ROWS, WARPS = persist_warps(COPIES, RANK), WAITER = 32 * WARPS;
    static_assert(EXPERTS % ROUTE_ROWS == 0 && ROUTERS <= DIM / 32, "the router's rows in the mixing blocks");
    static_assert(EXPERTS <= ROUTE_THREADS && ROUTE_THREADS <= WAITER && USED <= 32,
                  "a thread an expert, a lane a pick");
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= blocks) {
        warm_routed<Down, Up, Router, COPIES, DIM, RANK, EXPERTS>(down, up, router, down_rows, blocks, arrived);
        return;
    }
    __shared__ __align__(16) ReadShared<Down, COPIES, DIM, RANK, 1> shared;
    unsigned sense = hyper_read_persistent<Down, Up, COPIES, DIM, RANK, false, 1>(
        streams, weight, down, up, nullptr, projected, mixed, rows, nullptr, x_row, sums, arrived, down_rows, blocks,
        eps, shared, 1);
    if (b >= ROUTERS) {
        return;
    }
    // Warp w < ROUTE_ROWS of block b loads router row ROUTE_ROWS b + w while the blocks wait for the whole mix.
    const bool routes = warp < ROUTE_ROWS;
    const Router* row = router + static_cast<size_t>(ROUTE_ROWS * b + warp) * DIM;
    float w[DIM / 32];
    if (routes) {
#pragma unroll
        for (int k = 0; k < DIM / 32; ++k) {
            w[k] = router_value(row[lane + 32 * k]);
        }
    }
    grid_barrier(arrived, sense, ROUTERS, WAITER);
    // The mix, staged once a block, each block starting at its own place to spread the loads over the L2.
    __shared__ __align__(16) float x[DIM];
    for (int i = threadIdx.x; i < DIM / 4; i += WAITER + 32) {
        const int at = (i + 37 * b) % (DIM / 4);
        reinterpret_cast<float4*>(x)[at] = __ldcg(reinterpret_cast<const float4*>(mixed) + at);
    }
    __syncthreads();
    if (routes) {
        // A lane sums its columns in order, as the matrix kernels sum a single token.
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < DIM / 32; ++k) {
            sum += w[k] * x[lane + 32 * k];
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            logits[ROUTE_ROWS * b + warp] = sum;
        }
    }
    // The block's logits, then its ticket: the last block sees every block's logits and resets the count.
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == WAITER) {
        unsigned before;
#ifdef __HIP__
        before = hip_add_acquire_release(arrived + 2, 1);
#else
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(arrived + 2) : "memory");
#endif
        last = before == ROUTERS - 1;
        if (last) {
            arrived[2] = 0;
        }
    }
    __syncthreads();
    start_route_sync();
    if (last && threadIdx.x < ROUTE_THREADS) {
        route_token([=](int e) { return __ldcg(logits + e); }, bias, ids, weights, EXPERTS, USED, 1, 1.0f,
                    SCORE_SOFTMAX,                    ROUTE_THREADS, route_sync);
    }
}

// Most tokens of a routed read of a few: their mixes fit the shared memory of a block that also routes one.
constexpr int ROUTED_TOKENS = 4;

// The shared memory of a routed read of a few tokens: the read's, then the mixes that the router multiplies.
template <typename Down, int COPIES, int DIM, int RANK>
union RoutedShared {
    ReadShared<Down, COPIES, DIM, RANK, ROUTED_TOKENS> read;
    float mixes[ROUTED_TOKENS][DIM];
};

// hyper_read_routed of up to ROUTED_TOKENS tokens, each with the bits of its own: a block a token picks its experts.
template <typename Down, typename Up, typename Router, int COPIES, int DIM, int RANK, int EXPERTS, int USED>
__device__ __forceinline__ void hyper_read_routed_few(
    const float* __restrict__ streams, const float* __restrict__ weight, const typename Down::Block* __restrict__ down,
    const typename Up::Block* __restrict__ up, float* projected, float* __restrict__ mixed, uint8_t* __restrict__ rows,
    uint8_t* x_row, float* sums, unsigned* arrived, const Router* __restrict__ router, const float* __restrict__ bias,
    float* logits, unsigned* ids, float* weights, int down_rows, int blocks, float eps, int tokens) {
    constexpr int ROUTERS = EXPERTS / ROUTE_ROWS, WARPS = persist_warps(COPIES, RANK), WAITER = 32 * WARPS;
    constexpr int THREADS = WAITER + 32;
    static_assert(EXPERTS % ROUTE_ROWS == 0 && ROUTERS <= DIM / 32, "the router's rows in the mixing blocks");
    static_assert(EXPERTS <= ROUTE_THREADS && ROUTE_THREADS <= WAITER && USED <= 32,
                  "a thread an expert, a lane a pick");
    static_assert(ROUTED_TOKENS <= ROUTERS, "a block a token's picks");
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= blocks) {
        warm_routed<Down, Up, Router, COPIES, DIM, RANK, EXPERTS>(down, up, router, down_rows, blocks, arrived);
        return;
    }
    __shared__ __align__(16) RoutedShared<Down, COPIES, DIM, RANK> shared;
    unsigned sense = hyper_read_persistent<Down, Up, COPIES, DIM, RANK, false, ROUTED_TOKENS>(
        streams, weight, down, up, nullptr, projected, mixed, rows, nullptr, x_row, sums, arrived, down_rows, blocks,
        eps, shared.read, tokens);
    if (b >= ROUTERS) {
        return;
    }
    // Warp w < ROUTE_ROWS of block b loads router row ROUTE_ROWS b + w while the blocks wait for all mixes.
    const bool routes = warp < ROUTE_ROWS;
    const Router* row = router + static_cast<size_t>(ROUTE_ROWS * b + warp) * DIM;
    float w[DIM / 32];
    if (routes) {
#pragma unroll
        for (int k = 0; k < DIM / 32; ++k) {
            w[k] = router_value(row[lane + 32 * k]);
        }
    }
    grid_barrier(arrived, sense, ROUTERS, WAITER);
    // The mixes, staged once a block, each block starting at its own place to spread the loads over the L2.
    constexpr int LOADS = (ROUTED_TOKENS * DIM / 4 + THREADS - 1) / THREADS;
    const int quads = tokens * DIM / 4;
    float4 got[LOADS];
    int to[LOADS];
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        const int slot = threadIdx.x + k * THREADS;
        to[k] = slot < quads ? (slot + 37 * b) % quads : -1;
        if (to[k] >= 0) {
            got[k] = __ldcg(reinterpret_cast<const float4*>(mixed) + to[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        if (to[k] >= 0) {
            reinterpret_cast<float4*>(shared.mixes)[to[k]] = got[k];
        }
    }
    __syncthreads();
    if (routes) {
        for (int t = 0; t < tokens; ++t) {
            // A lane sums its columns in order, as the matrix kernels sum each token.
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < DIM / 32; ++k) {
                sum += w[k] * shared.mixes[t][lane + 32 * k];
            }
            sum = warp_sum(sum);
            if (lane == 0) {
                logits[t * EXPERTS + ROUTE_ROWS * b + warp] = sum;
            }
        }
    }
    grid_barrier(arrived, sense, ROUTERS, WAITER);
    if (b < tokens && threadIdx.x < ROUTE_THREADS) {
        const float* own = logits + b * EXPERTS;
        route_token<EXPERTS>([=](int e) { return __ldcg(own + e); }, bias, ids + b * USED, weights + b * USED, EXPERTS,
                             USED, 1, 1.0f, SCORE_SOFTMAX, ROUTE_THREADS, route_sync);
    }
}

// HYPER_READ_ROUTED of up to ROUTED_TOKENS tokens.
#define HYPER_READ_ROUTED_FEW(down_name, Down, up_name, Up, copies, dim, rank, experts, used, kind, Router)            \
    extern "C" __global__ void __launch_bounds__(persist_threads(copies, rank), 1)                                     \
        hyper_read_routed_##down_name##_##up_name##_##copies##_##dim##_##rank##_##experts##_##used##_##kind##_few(     \
            const float* __restrict__ streams, const float* __restrict__ weight, const Down::Block* __restrict__ down, \
            const Up::Block* __restrict__ up, float* projected, float* __restrict__ mixed, uint8_t* __restrict__ rows, \
            uint8_t* x_row, float* sums, unsigned* arrived, const Router* __restrict__ router,                         \
            const float* __restrict__ bias, float* logits, unsigned* ids, float* weights, int down_rows, int blocks,   \
            float eps, int tokens) {                                                                                   \
        hyper_read_routed_few<Down, Up, Router, copies, dim, rank, experts, used>(                                     \
            streams, weight, down, up, projected, mixed, rows, x_row, sums, arrived, router, bias, logits, ids,        \
            weights, down_rows, blocks, eps, tokens);                                                                  \
    }

#define HYPER_READ_ROUTED(down_name, Down, up_name, Up, copies, dim, rank, experts, used, router_name, Router)         \
    extern "C" __global__ void __launch_bounds__(persist_threads(copies, rank), 1)                                     \
        hyper_read_routed_##down_name##_##up_name##_##copies##_##dim##_##rank##_##experts##_##used##_##router_name(    \
            const float* __restrict__ streams, const float* __restrict__ weight, const Down::Block* __restrict__ down, \
            const Up::Block* __restrict__ up, float* projected, float* __restrict__ mixed, uint8_t* __restrict__ rows, \
            uint8_t* x_row, float* sums, unsigned* arrived, const Router* __restrict__ router,                         \
            const float* __restrict__ bias, float* logits, unsigned* ids, float* weights, int down_rows, int blocks,   \
            float eps) {                                                                                               \
        hyper_read_routed<Down, Up, Router, copies, dim, rank, experts, used>(                                         \
            streams, weight, down, up, projected, mixed, rows, x_row, sums, arrived, router, bias, logits, ids,        \
            weights, down_rows, blocks, eps);                                                                          \
    }

// Block `blockIdx.x` of `Levels::ROWS` warps, `single_lanes` lanes a row: a single token's products of the rows of `w`
// with its int8 row `x`, as single_products gives them, each added to the token's `copies` streams as hyper_write adds
// a block's output, weighted by 2 sigmoid of the stream's injection, from `rank` on in `projected`, over `copies`. The
// row's lanes, which all hold its sum, share out the streams.
template <typename Levels>
__device__ __forceinline__ void hyper_write_out(float* __restrict__ streams, const typename Levels::Block* w,
                                                const uint8_t* x, const float* __restrict__ projected, int rows,
                                                int cols, int copies, int rank) {
    const int lanes = single_lanes(cols), lane = threadIdx.x % lanes;
    const int own = (blockIdx.x * Levels::ROWS + threadIdx.x / 32) * (32 / lanes) + threadIdx.x % 32 / lanes;
    const bool writes = own < rows && lane < copies;
    // A lane's first stream and injection load while the product sums.
    float before = writes ? streams[static_cast<size_t>(lane) * rows + own] : 0.0f;
    float injection = writes ? projected[rank + lane] : 0.0f;
    int row;
    const float sum = single_product<Levels>(w, x, rows, cols, blockIdx.x, row);
    for (int copy = lane; writes && copy < copies; copy += lanes) {
        if (copy != lane) {
            before = streams[static_cast<size_t>(copy) * rows + own];
            injection = projected[rank + copy];
        }
        streams[static_cast<size_t>(copy) * rows + own] = before + sum * write_weight(injection, copies);
    }
}

#define HYPER_WRITE_OUT(name, Levels)                                                                                  \
    extern "C" __global__ void __launch_bounds__(Levels::ROWS * 32)                                                    \
        hyper_write_out_##name(float* streams, const Levels::Block* w, const uint8_t* x, const float* projected,       \
                               int rows, int cols, int copies, int rank) {                                             \
        hyper_write_out<Levels>(streams, w, x, projected, rows, cols, copies, rank);                                   \
    }

HYPER_WRITE_OUT(q4_k, Q4KLevels)
HYPER_WRITE_OUT(q5_k, Q5KLevels)
HYPER_WRITE_OUT(q6_k, Q6KLevels)
HYPER_WRITE_OUT(q8_0, Q8_0Levels)

// The write of a hyper-connection: adds a block's output `out`, `dim` a token, to each of the token's `copies`
// streams, weighted by 2 sigmoid of the stream's injection over `copies`; the injections are the `copies` values from
// `rank` on in each row of `projected`, `stride` floats a row. A thread a value of a stream.
extern "C" __global__ void hyper_write(float* __restrict__ streams, const float* __restrict__ out,
                                       const float* __restrict__ projected, int dim, int copies, int stride, int rank,
                                       int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(tokens) * copies * dim) {
        const size_t token = i / (static_cast<size_t>(copies) * dim);
        const int copy = static_cast<int>(i / dim % copies);
        const float weight = write_weight(projected[token * stride + rank + copy], copies);
        streams[i] += out[token * dim + i % dim] * weight;
    }
}

// Values of each sum a thread of a write in parts loads before it sums them.
constexpr int PARTS_LOADS = 8;

// Adds token `blockIdx.y`'s MoE output to its `copies` streams as hyper_write does, a thread a value: `shared` times
// its gate of `gates`, then its `count` rows of `picked` in order, as add_gated and add_picks sum them.
extern "C" __global__ void hyper_write_parts(float* __restrict__ streams, const float* __restrict__ shared,
                                             const float* __restrict__ gates, const float* __restrict__ picked,
                                             int count, const float* __restrict__ projected, int dim, int copies,
                                             int rank) {
    const size_t token = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x, j = i % dim, copy = i / dim;
    if (i >= copies * dim) {
        return;
    }
    streams += token * copies * dim;
    picked += token * count * dim;
    // Every load the sums take, up to PARTS_LOADS picks, goes out before the first sum waits on one.
    float picks[PARTS_LOADS];
#pragma unroll
    for (int k = 0; k < PARTS_LOADS; ++k) {
        picks[k] = k < count ? picked[static_cast<size_t>(k) * dim + j] : 0.0f;
    }
    const float own = shared[token * dim + j], gate = gates[token], before = streams[i];
    const float injection = projected[token * (rank + copies) + rank + copy];
    float out = 0.0f;
    out += gate * own;
#pragma unroll
    for (int k = 0; k < PARTS_LOADS; ++k) {
        if (k < count) {
            out = __fadd_rn(out, picks[k]);
        }
    }
    for (int k = PARTS_LOADS; k < count; ++k) {
        out = __fadd_rn(out, picked[static_cast<size_t>(k) * dim + j]);
    }
    const float weight = write_weight(injection, copies);
    streams[i] = before + out * weight;
}

// hyper_write_parts with the token's gate made as shared_gates makes it, from its row of `x` and the weight `gate`, by
// every block of 256 threads.
extern "C" __global__ void hyper_write_parts_gating(float* __restrict__ streams, const float* __restrict__ shared,
                                                    const float* __restrict__ x, const float* __restrict__ gate,
                                                    const float* __restrict__ picked, int count,
                                                    const float* __restrict__ projected, int dim, int copies,
                                                    int rank) {
    const size_t token = blockIdx.y;
    streams += token * copies * dim;
    shared += token * dim;
    x += token * dim;
    picked += token * count * dim;
    projected += token * (rank + copies);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool here = i < copies * dim;
    const int j = i % dim, copy = i / dim;
    // Every load the sums take, up to PARTS_LOADS a sum, goes out before the first sum waits on one.
    float xs[PARTS_LOADS], gates[PARTS_LOADS], picks[PARTS_LOADS];
#pragma unroll
    for (int k = 0; k < PARTS_LOADS; ++k) {
        const int at = threadIdx.x + k * blockDim.x;
        xs[k] = at < dim ? x[at] : 0.0f;
        gates[k] = at < dim ? gate[at] : 0.0f;
        picks[k] = here && k < count ? picked[static_cast<size_t>(k) * dim + j] : 0.0f;
    }
    const float own = here ? shared[j] : 0.0f;
    const float injection = here ? projected[rank + copy] : 0.0f;
    const float before = here ? streams[i] : 0.0f;
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < PARTS_LOADS; ++k) {
        if (threadIdx.x + k * blockDim.x < dim) {
            dot += xs[k] * gates[k];
        }
    }
    for (int at = threadIdx.x + PARTS_LOADS * blockDim.x; at < dim; at += blockDim.x) {
        dot += x[at] * gate[at];
    }
    const float gated = sigmoid(block_sum(dot));
    if (here) {
        float out = 0.0f;
        out += gated * own;
#pragma unroll
        for (int k = 0; k < PARTS_LOADS; ++k) {
            if (k < count) {
                out = __fadd_rn(out, picks[k]);
            }
        }
        for (int k = PARTS_LOADS; k < count; ++k) {
            out = __fadd_rn(out, picked[static_cast<size_t>(k) * dim + j]);
        }
        const float weight = write_weight(injection, copies);
        streams[i] = before + out * weight;
    }
}

// Block (token): the gate of the token's shared expert, the sigmoid of its row of `x`, `dim` floats, dotted with
// `weight`, into `gates`; the threads sum as add_gated's do.
extern "C" __global__ void shared_gates(const float* __restrict__ x, const float* __restrict__ weight,
                                        float* __restrict__ gates, int dim) {
    const size_t row = static_cast<size_t>(blockIdx.x) * dim;
    float dot = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        dot += x[row + j] * weight[j];
    }
    const float gate = sigmoid(block_sum(dot));
    if (threadIdx.x == 0) {
        gates[blockIdx.x] = gate;
    }
}

// Block (token): adds to the token's row of `out` its row of `shared`, `dim` floats, times the sigmoid of the token's
// row of `x` dotted with `weight`.
extern "C" __global__ void add_gated(float* __restrict__ out, const float* __restrict__ shared,
                                     const float* __restrict__ x, const float* __restrict__ weight, int dim) {
    const size_t row = static_cast<size_t>(blockIdx.x) * dim;
    float dot = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        dot += x[row + j] * weight[j];
    }
    const float gate = sigmoid(block_sum(dot));
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        out[row + j] += gate * shared[row + j];
    }
}

// A thread a channel of a token: adds to `streams` the token's `gated` value and the silu of the causal convolution
// over its `normed` rows and those before, `dilation` rows apart; `history` holds the `taps - 1` times `dilation`
// rows before the chunk, oldest first, a row of `width` channels each, and `weights` channel c's taps from c * taps on.
extern "C" __global__ void ple_conv(float* __restrict__ streams, const float* __restrict__ gated,
                                    const float* __restrict__ normed, const float* __restrict__ history,
                                    const __half* __restrict__ weights, int width, int taps, int dilation,
                                    int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(tokens) * width) {
        return;
    }
    const int token = static_cast<int>(i / width), channel = static_cast<int>(i % width);
    const int held = (taps - 1) * dilation;
    float sum = 0.0f;
    for (int k = 0; k < taps; ++k) {
        const int row = token - (taps - 1 - k) * dilation;
        const float v = row >= 0 ? normed[static_cast<size_t>(row) * width + channel]
                                 : history[static_cast<size_t>(held + row) * width + channel];
        sum += __half2float(weights[channel * taps + k]) * v;
    }
    streams[i] += gated[i] + silu(sum);
}

// A thread a channel: moves the chunk's last rows of `normed` into `history`, which keeps its last `held` rows.
extern "C" __global__ void ple_history(float* __restrict__ history, const float* __restrict__ normed, int width,
                                       int held, int tokens) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) {
        return;
    }
    constexpr int MOST_HELD = 16;
    float rows[MOST_HELD];
#pragma unroll
    for (int r = 0; r < MOST_HELD; ++r) {
        const int from = tokens + r;
        rows[r] = r >= held           ? 0.0f
                  : from < held       ? history[static_cast<size_t>(from) * width + channel]
                                      : normed[static_cast<size_t>(from - held) * width + channel];
    }
#pragma unroll
    for (int r = 0; r < MOST_HELD; ++r) {
        if (r < held) {
            history[static_cast<size_t>(r) * width + channel] = rows[r];
        }
    }
}
