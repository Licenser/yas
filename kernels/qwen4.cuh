// Qwen4's own kernels: the reads and writes of its hyper-connected streams, its gated attention over grouped heads,
// the shared expert's gate and its per-layer embedding of hashed n-grams.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "architecture.cuh"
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

// The read of a hyper-connection: each of a token's `dim` values is the mean over its `copies` streams of the normed
// stream `normed` gated by the sigmoid of `gates`; unless `rows` is null, the token's int8 row goes there, `dim` a
// multiple of 32. A thread a value.
extern "C" __global__ void hyper_mix(const float* __restrict__ normed, const float* __restrict__ gates,
                                     float* __restrict__ mixed, int dim, int copies, int tokens, uint8_t* rows) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(tokens) * dim) {
        const size_t token = i / dim, j = i % dim;
        float sum = 0.0f;
        for (int c = 0; c < copies; ++c) {
            const size_t at = (token * copies + c) * dim + j;
            sum += normed[at] * sigmoid(gates[at]);
        }
        const float value = sum / copies;
        mixed[i] = value;
        if (rows != nullptr) {
            round_group(value, rows + token * int8_row_bytes(dim), dim, static_cast<int>(j) / 32, threadIdx.x % 32);
        }
    }
}

// A stream's value as norm_rows leaves it, by the `factor` of its norm and its weight `scale`.
__device__ __forceinline__ float renormed(float value, float factor, float scale) {
    return __fmul_rn(scale, __fmul_rn(value, factor));
}

// What weighs a block's output in the write into one of `copies` streams, by the stream's `injection`.
__device__ __forceinline__ float write_weight(float injection, int copies) {
    return 2.0f * sigmoid(injection / copies);
}

// The block's stream `from`, whose values' `squares` sum to its norm, in f16 as norm_rows leaves it by its weights `by`,
// into `normed`, and the factor of its norm.
__device__ __forceinline__ void norm_stream_half(const float* from, const float* by, float squares, __half* normed,
                                                 float* factors, int dim, float eps) {
    const size_t row = blockIdx.x;
    const float factor = rsqrtf(squares / dim + eps);
    if (threadIdx.x == 0) {
        factors[row] = factor;
    }
    for (int j = 2 * threadIdx.x; j < dim; j += 2 * blockDim.x) {
        const float2 value = *reinterpret_cast<const float2*>(from + j);
        const float2 scale = *reinterpret_cast<const float2*>(by + j);
        *reinterpret_cast<uint32_t*>(normed + row * dim + j) =
            pack_halves(renormed(value.x, factor, scale.x), renormed(value.y, factor, scale.y));
    }
}

// Block (stream of a token): the stream normed with the bits of norm_rows, in f16, and the factor of its norm.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    hyper_norm_half(const float* streams, const float* weight, __half* normed, float* factors, int dim,
                    int copies, float eps) {
    const size_t row = blockIdx.x;
    const float* from = streams + row * dim;
    norm_stream_half(from, weight + (row % copies) * dim, norm_squares<float>(from, dim), normed, factors, dim, eps);
}

// Block (stream of a token): hyper_write's addition to the stream, then hyper_norm_half's norm of it.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    hyper_write_norm_half(float* __restrict__ streams, const float* __restrict__ out,
                          const float* __restrict__ projected, const float* __restrict__ weight,
                          __half* __restrict__ normed, float* __restrict__ factors, int dim, int copies, int stride,
                          int rank, float eps) {
    const size_t row = blockIdx.x, token = row / copies;
    const int copy = static_cast<int>(row % copies);
    float* to = streams + row * dim;
    const float* from = out + token * dim;
    const float by = write_weight(projected[token * stride + rank + copy], copies);
    const float squares = norm_squares_of<float>(dim, [&](int j) {
        const float value = to[j] + from[j] * by;
        to[j] = value;
        return value;
    });
    norm_stream_half(to, weight + copy * dim, squares, normed, factors, dim, eps);
}

// Block (128 / COPIES dims of every copy, 128 tokens): the gates `up` times `low`, and the bits hyper_mix makes with them
// of the streams, normed again by `factors` so that their f32 rows need no buffer.
template <Architecture Arch, int COPIES>
__device__ __forceinline__ void hyper_up_mix(const __half* up, const __half* low, const float* streams,
                                             const float* factors, const float* weight, float* mixed, __half* halves,
                                             int dim, int rank, int tokens) {
    // Dims of each copy in a warp's 64 rows, and their groups of 8.
    constexpr int DIMS = 64 / COPIES, GROUPS = DIMS / 8;
    static_assert(64 % COPIES == 0 && DIMS % 8 == 0, "whole groups of sums a copy");
    const auto row_at = [&](int first_row, int r) {
        return r % 64 / DIMS * dim + first_row / COPIES + r / 64 * DIMS + r % DIMS;
    };
    const auto put = [&](const float (&gates)[4][8][4], int first_row, int first_token, int count) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int first_dim = first_row / COPIES + warp % 2 * DIMS + lane % 4 * 2;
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
                *reinterpret_cast<float2*>(mixed + at) = mean;
                *reinterpret_cast<uint32_t*>(halves + at) = pack_halves(mean.x, mean.y);
            }
        }
    };
    half_gemm_sums<Arch>(up, low, COPIES * dim, rank, tokens, row_at, put);
}

// hyper_up_mix for `copies` streams a token.
#define HYPER_READ_MANY(Arch, copies)                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 2) hyper_up_mix_##copies(                                        \
        const __half* up, const __half* low, const float* streams, const float* factors, const float* weight,          \
        float* mixed, __half* halves, int dim, int rank, int tokens) {                                                 \
        hyper_up_mix<Arch, copies>(up, low, streams, factors, weight, mixed, halves, dim, rank, tokens);               \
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

// Warp t of block 8c + w, for each stream c of each token t: the sum of squares warp w of `norm_rows` adds, into
// `sums[8 (copies t + c) + w]`.
template <int DIM>
__device__ __forceinline__ void persist_norm_sums(const float* __restrict__ streams, float* sums, int copies,
                                                  int tokens) {
    constexpr int LOADS = (DIM + 32 * NORM_WARPS - 1) / (32 * NORM_WARPS);
    const int b = blockIdx.x, t = threadIdx.x / 32, lane = threadIdx.x % 32, at = 32 * (b % NORM_WARPS) + lane;
    if (t >= tokens || b >= NORM_WARPS * copies) {
        return;
    }
    const float* from = streams + static_cast<size_t>(t * copies + b / NORM_WARPS) * DIM;
    float values[LOADS];
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        const int j = at + k * 32 * NORM_WARPS;
        values[k] = j < DIM ? from[j] : 0.0f;
    }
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

// The block's rows of the down projection, a warp's step of DOWN_STEP columns each, as `single_product` sums them: the
// int8 row `x_row` staged in shared memory, the rows' weights loading behind it, and each row's steps summed in order.
template <int WARPS, int WIDTH>
__device__ __forceinline__ void persist_down(const BlockQ8_0* __restrict__ down, const uint8_t* x_row, float* projected,
                                             int down_rows) {
    __shared__ int4 staged[WIDTH / 16];
    __shared__ __align__(16) float x_scales[WIDTH / 32];
    __shared__ float4 steps_of[WARPS][32];
    constexpr int steps = WIDTH / DOWN_STEP, chunks = WIDTH / 16 + WIDTH / 128;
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
    Q8_0Levels::Words w;
    if (works) {
        Q8_0Levels::load(down + static_cast<size_t>(row) * (WIDTH / 32), col, w);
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
    if (works) {
        int levels[16], q[16];
        float d[2], m[2];
        token_levels(nullptr, staged, true, col, levels);
        Q8_0Levels::unpack(w, col, q, d, m);
        int dots[2] = {0, 0};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dots[h] = __dp4a(q[8 * h + k], levels[8 * h + k], dots[h]);
            }
        }
        const float xs0 = x_scales[col / 32], xs1 = x_scales[col / 32 + 1];
        steps_of[warp][lane] = make_float4(static_cast<float>(dots[0]) * xs0, d[0], static_cast<float>(dots[1]) * xs1, d[1]);
    }
    __syncthreads();
    if (works && step == 0) {
        float sum = 0.0f;
        for (int s = 0; s < steps; ++s) {
            const float4 p = steps_of[warp + s][lane];
            sum = fmaf(p.x, p.y, sum);
            sum = fmaf(p.z, p.w, sum);
        }
        sum = row_sum(sum, 32);
        if (lane == 0) {
            projected[row] = sum;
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

// The mix of columns 32 * blockIdx.x on, as `hyper_read_up` gives it: hyper_low's int8 row of `projected`, each copy's
// gates of the columns through `up`, and the mean of the gated `normed` streams.
template <typename Up, int COPIES, int DIM, int RANK>
__device__ __forceinline__ void persist_mix(const float* projected, const typename Up::Block* __restrict__ up,
                                            const float (&normed)[COPIES][32], float* __restrict__ mixed,
                                            uint8_t* __restrict__ rows) {
    using Rows = UpRows<COPIES, RANK>;
    __shared__ __align__(16) uint8_t low[int8_row_bytes(RANK)];
    __shared__ float sums[Rows::SUMS][32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, first = 32 * blockIdx.x;
    const int at = Rows::row(warp, lane), copy = at / 32, col = Rows::col(warp, lane);
    const bool works = warp < Rows::WARPS;
    typename Up::Words w;
    if (works) {
        Up::load(up + static_cast<size_t>(copy * DIM + first + at % 32) * (RANK / Up::VALUES), col, w);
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

// Tokens the persistent read's few-token steps take at once.
constexpr int PERSIST_PAIR = 2;

// The block's rows of the down projection, as `persist_down` gives them, for each of `tokens` int8 rows of `x_row`,
// PERSIST_PAIR at a time, into its row of `projected`: the rows' weights load once and stay in registers.
template <int WARPS, int WIDTH>
__device__ __forceinline__ void persist_down_few(const BlockQ8_0* __restrict__ down, const uint8_t* x_row,
                                                 float* projected, int down_rows, int tokens) {
    __shared__ int4 staged[PERSIST_PAIR][WIDTH / 16];
    __shared__ __align__(16) float x_scales[PERSIST_PAIR][WIDTH / 32];
    __shared__ float2 scaled_of[PERSIST_PAIR][WARPS][32];
    __shared__ float2 d_of[WARPS][32];
    constexpr int steps = WIDTH / DOWN_STEP, chunks = WIDTH / 16 + WIDTH / 128;
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = WARPS / steps * b + warp / steps, step = warp % steps;
    const int col = 64 * lane + DOWN_STEP * step;
    const bool works = warp < WARPS && row < down_rows;
    Q8_0Levels::Words w;
    for (int first = 0; first < tokens; first += PERSIST_PAIR) {
        const int count = min(PERSIST_PAIR, tokens - first);
        // Each block starts at its own chunk of the row, spreading the blocks' first reads over the L2.
        int4 got[PERSIST_PAIR][2];
        int at[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int slot = threadIdx.x + i * 32 * WARPS;
            at[i] = slot < chunks ? (slot + 37 * b) % chunks : -1;
        }
#pragma unroll
        for (int p = 0; p < PERSIST_PAIR; ++p) {
            const uint8_t* token_row = x_row + (first + p) * int8_row_bytes(WIDTH);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (p < count && at[i] >= 0) {
                    got[p][i] = __ldcg(reinterpret_cast<const int4*>(token_row) + at[i]);
                }
            }
        }
        if (works && first == 0) {
            Q8_0Levels::load(down + static_cast<size_t>(row) * (WIDTH / 32), col, w);
        }
        // The tokens before's steps are summed before these tokens' staging overwrites their inputs.
        if (first > 0) {
            __syncthreads();
        }
#pragma unroll
        for (int p = 0; p < PERSIST_PAIR; ++p) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (p < count && at[i] >= WIDTH / 16) {
                    reinterpret_cast<int4*>(x_scales[p])[at[i] - WIDTH / 16] = got[p][i];
                } else if (p < count && at[i] >= 0) {
                    staged[p][at[i] ^ ((at[i] >> 3) & 3)] = got[p][i];
                }
            }
        }
        __syncthreads();
        if (works) {
            int q[16];
            float d[2], m[2];
            Q8_0Levels::unpack(w, col, q, d, m);
            d_of[warp][lane] = make_float2(d[0], d[1]);
#pragma unroll
            for (int p = 0; p < PERSIST_PAIR; ++p) {
                if (p < count) {
                    int levels[16];
                    token_levels(nullptr, staged[p], true, col, levels);
                    int dots[2] = {0, 0};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            dots[h] = __dp4a(q[8 * h + k], levels[8 * h + k], dots[h]);
                        }
                    }
                    const float xs0 = x_scales[p][col / 32], xs1 = x_scales[p][col / 32 + 1];
                    scaled_of[p][warp][lane] =
                        make_float2(static_cast<float>(dots[0]) * xs0, static_cast<float>(dots[1]) * xs1);
                }
            }
        }
        __syncthreads();
        // A row's warp of step p sums token p, its steps in order.
        for (int p = step; works && p < count; p += steps) {
            float sum = 0.0f;
            for (int s = 0; s < steps; ++s) {
                const float2 x = scaled_of[p][warp - step + s][lane], d = d_of[warp - step + s][lane];
                sum = fmaf(x.x, d.x, sum);
                sum = fmaf(x.y, d.y, sum);
            }
            sum = row_sum(sum, 32);
            if (lane == 0) {
                projected[static_cast<size_t>(first + p) * down_rows + row] = sum;
            }
        }
    }
}

// The mix of columns 32 * blockIdx.x on, as `persist_mix` gives it, for each of `tokens` tokens, PERSIST_PAIR at a
// time: its row of `projected`, `stride` floats a token, and its `normed` streams; the rows of `up` load once.
template <typename Up, int COPIES, int DIM, int RANK, int MOST>
__device__ __forceinline__ void persist_mix_few(const float* projected, const typename Up::Block* __restrict__ up,
                                                const float (&normed)[MOST][COPIES][32],
                                                float* __restrict__ mixed, uint8_t* __restrict__ rows, int stride,
                                                int tokens) {
    using Rows = UpRows<COPIES, RANK>;
    constexpr int GROUPS = RANK / 32;
    __shared__ __align__(16) uint8_t low[PERSIST_PAIR][int8_row_bytes(RANK)];
    __shared__ float sums[PERSIST_PAIR][Rows::SUMS][32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, first_col = 32 * blockIdx.x;
    const int at = Rows::row(warp, lane), copy = at / 32, col = Rows::col(warp, lane);
    const bool works = warp < Rows::WARPS;
    typename Up::Words w;
    if (works) {
        Up::load(up + static_cast<size_t>(copy * DIM + first_col + at % 32) * (RANK / Up::VALUES), col, w);
    }
    for (int first = 0; first < tokens; first += PERSIST_PAIR) {
        const int count = min(PERSIST_PAIR, tokens - first);
        // Warp g rounds group g % GROUPS of token g / GROUPS.
        for (int g = warp; works && g < count * GROUPS; g += Rows::WARPS) {
            const int p = g / GROUPS, group = g % GROUPS;
            const float* row = projected + static_cast<size_t>(first + p) * stride;
            round_group(silu(__ldcg(row + 32 * group + lane) / COPIES), low[p], RANK, group, lane);
        }
        __syncthreads();
        if (works) {
            int q[16];
            float d[64 / Up::SCALE], m[64 / Up::SCALE];
            Up::unpack(w, col, q, d, m);
#pragma unroll
            for (int p = 0; p < PERSIST_PAIR; ++p) {
                if (p < count) {
                    int levels[16];
                    token_levels(low[p], nullptr, false, col, levels);
                    const float* scales = reinterpret_cast<const float*>(low[p] + RANK);
                    float sum = 0.0f;
                    add_decoded<Up>(q, d, m, levels, col, scales, scales + RANK / 32, sum);
                    Rows::keep(sums[p], warp, lane, sum);
                }
            }
        }
        __syncthreads();
        if (warp < count) {
            const int t = first + warp;
            float total = 0.0f;
#pragma unroll
            for (int c = 0; c < COPIES; ++c) {
                total += normed[t][c][lane] * sigmoid(Rows::gate(sums[warp], c, lane));
            }
            const float value = total / COPIES;
            mixed[static_cast<size_t>(t) * DIM + first_col + lane] = value;
            if (rows != nullptr) {
                round_group(value, rows + t * int8_row_bytes(DIM), DIM, blockIdx.x, lane);
            }
        }
    }
}

// Quads of 16 bytes that `rows` rows of `COLS` values of `Levels` take, for warm_l2.
template <typename Levels, int COLS>
__device__ __forceinline__ constexpr size_t quads_of(int rows) {
    return static_cast<size_t>(rows) * (COLS / Levels::VALUES) * sizeof(typename Levels::Block) / 16;
}

// Each of `tokens` tokens' hyper read through a q8_0 `down` and `up` in one launch, the bits of norm_rows, the
// single-token product and hyper_read_up; spare blocks warm the L2. With APART each token's injections, its products
// with the bf16 matrix `inject`'s row a copy, go to `injected`; `sums` then also holds DIM / 32 floats an injection
// behind the norms' sums. Returns the sense of its grid barriers.
template <typename Up, int COPIES, int DIM, int RANK, bool APART, int MOST>
__device__ __forceinline__ unsigned hyper_read_persistent(const float* __restrict__ streams,
                                                          const float* __restrict__ weight,
                                                          const BlockQ8_0* __restrict__ down,
                                                          const typename Up::Block* __restrict__ up,
                                                          const uint16_t* __restrict__ inject, float* projected,
                                                          float* __restrict__ mixed, uint8_t* __restrict__ rows,
                                                          float* __restrict__ injected, uint8_t* x_row, float* sums,
                                                          unsigned* arrived, int down_rows, int blocks, float eps,
                                                          int tokens) {
    constexpr int WIDTH = COPIES * DIM, WARPS = persist_warps(COPIES, RANK), WAITER = 32 * WARPS, PARTS = DIM / 32;
    static_assert(WIDTH % DOWN_STEP == 0 && WARPS % (WIDTH / DOWN_STEP) == 0,
                  "streams whole steps of a warp wide, a row's steps in a block");
    static_assert(WIDTH / 16 + WIDTH / 128 <= 2 * WAITER, "a token's int8 row staged in two loads a thread");
    static_assert(DIM % 32 == 0 && COPIES <= MOST_COPIES && COPIES <= WARPS, "a warp a copy's 32 columns");
    static_assert(RANK % 64 == 0 && RANK / 32 <= WARPS, "a warp a group of the bottleneck, 64 of it a lane");
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= blocks) {
        const uint4* weights[2] = {reinterpret_cast<const uint4*>(down), reinterpret_cast<const uint4*>(up)};
        const size_t quads[2] = {quads_of<Q8_0Levels, WIDTH>(down_rows), quads_of<Up, RANK>(WIDTH)};
        warm_l2(weights, quads, blocks, arrived + 1);
        return 0;
    }
    static_assert(MOST <= PERSIST_TOKENS && MOST <= WARPS, "tokens whose sums a block's warps add");
    __shared__ float normed[MOST][COPIES][32];
    unsigned sense = threadIdx.x == WAITER ? barrier_sense(arrived) : 0u;
    const bool own = warp < COPIES && b < PARTS;
    tokens = MOST == 1 ? 1 : tokens;
    float values[MOST] = {}, scale = 0.0f;
    // Warp r's injection weights of the block's columns of each copy.
    float into[COPIES] = {};
    if (own) {
        scale = weight[warp * DIM + 32 * b + lane];
#pragma unroll
        for (int t = 0; t < MOST; ++t) {
            if (t < tokens) {
                values[t] = streams[t * WIDTH + warp * DIM + 32 * b + lane];
            }
        }
        if constexpr (APART) {
#pragma unroll
            for (int c = 0; c < COPIES; ++c) {
                into[c] = from_bf16(inject[warp * WIDTH + c * DIM + 32 * b + lane]);
            }
        }
    }
    persist_norm_sums<DIM>(streams, sums, COPIES, tokens);
    float* parts = sums + NORM_WARPS * COPIES * tokens;
    grid_barrier(arrived, sense, blocks, WAITER);
    if (own) {
#pragma unroll
        for (int t = 0; t < MOST; ++t) {
            if (t < tokens) {
                const float* own_sums = sums + NORM_WARPS * (COPIES * t + warp);
                const float part = lane < NORM_WARPS ? __ldcg(own_sums + lane) : 0.0f;
                const float factor = rsqrtf(warp_sum(part) / DIM + eps);
                const float normed_value = values[t] * factor * scale;
                normed[t][warp][lane] = normed_value;
                round_group(normed_value, x_row + t * int8_row_bytes(WIDTH), WIDTH, warp * PARTS + b, lane);
            }
        }
    }
    if constexpr (APART) {
        __syncthreads();
        if (own) {
#pragma unroll
            for (int t = 0; t < MOST; ++t) {
                if (t < tokens) {
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < COPIES; ++c) {
                        sum = fmaf(into[c], normed[t][c][lane], sum);
                    }
                    sum = warp_sum(sum);
                    if (lane == 0) {
                        parts[(t * COPIES + warp) * PARTS + b] = sum;
                    }
                }
            }
        }
    }
    grid_barrier(arrived, sense, blocks, WAITER);
    if constexpr (MOST == 1) {
        persist_down<WARPS, WIDTH>(down, x_row, projected, down_rows);
    } else {
        persist_down_few<WARPS, WIDTH>(down, x_row, projected, down_rows, tokens);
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
    grid_barrier(arrived, sense, blocks, WAITER);
    if (b < PARTS) {
        if constexpr (MOST == 1) {
            persist_mix<Up, COPIES, DIM, RANK>(projected, up, normed[0], mixed, rows);
        } else {
            persist_mix_few<Up, COPIES, DIM, RANK, MOST>(projected, up, normed, mixed, rows, down_rows, tokens);
        }
    }
    return sense;
}

#define HYPER_READ_PERSISTENT(name, Up, copies, dim, rank, apart, most, suffix)                                        \
    extern "C" __global__ void __launch_bounds__(persist_threads(copies, rank), 1)                                     \
        hyper_read_persistent_##name##_##copies##_##dim##_##rank##suffix(                                              \
            const float* __restrict__ streams, const float* __restrict__ weight, const BlockQ8_0* __restrict__ down,   \
            const Up::Block* __restrict__ up, const uint16_t* __restrict__ inject, float* projected,                   \
            float* __restrict__ mixed, uint8_t* __restrict__ rows, float* __restrict__ injected, uint8_t* x_row,       \
            float* sums, unsigned* arrived, int down_rows, int blocks, float eps, int tokens) {                        \
        hyper_read_persistent<Up, copies, dim, rank, apart, most>(streams, weight, down, up, inject, projected, mixed, \
                                                                  rows, injected, x_row, sums, arrived, down_rows,     \
                                                                  blocks, eps, tokens);                                \
    }

// Qwen4-35B-A3B's streams: 4 copies of 2048, through a bottleneck of 256, for a few tokens.
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, 4, 2048, 256, false, PERSIST_TOKENS, _few)
HYPER_READ_PERSISTENT(q4_k, Q4KLevels, 4, 2048, 256, false, PERSIST_TOKENS, _few)
HYPER_READ_PERSISTENT(q6_k, Q6KLevels, 4, 2048, 256, false, PERSIST_TOKENS, _few)

// Qwen3.8-Flash-Next's: 4 copies of 2560, through a bottleneck of 320, their injections in `down` or apart.
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, 4, 2560, 320, false, PERSIST_TOKENS, _few)
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, 4, 2560, 320, true, PERSIST_TOKENS, _apart_few)

// Rows of the router a block of the routed read multiplies, a warp a row, and the threads of the block that routes.
constexpr int ROUTE_ROWS = 4, ROUTE_THREADS = 256;

// The barrier of the routing block's first ROUTE_THREADS threads.
__device__ __forceinline__ void route_sync() { asm volatile("bar.sync 1, %0;" ::"n"(ROUTE_THREADS) : "memory"); }

// A router's value as a float, from an f32 or a bf16 one.
__device__ __forceinline__ float router_value(float value) { return value; }
__device__ __forceinline__ float router_value(uint16_t value) { return from_bf16(value); }

// A token's hyper_read_persistent, then its route over the rows of `router`, of float for f32 or uint16_t for bf16: the
// bits of matrix_f32 or matrix_bf16 and route.
template <typename Up, typename Router, int COPIES, int DIM, int RANK, int EXPERTS, int USED>
__device__ __forceinline__ void hyper_read_routed(const float* __restrict__ streams, const float* __restrict__ weight,
                                                  const BlockQ8_0* __restrict__ down,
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
    // The spare blocks warm the router after the read's weights; the read then finds no spare block.
    if (b >= blocks) {
        const uint4* regions[3] = {reinterpret_cast<const uint4*>(down), reinterpret_cast<const uint4*>(up),
                                   reinterpret_cast<const uint4*>(router)};
        const size_t quads[3] = {quads_of<Q8_0Levels, COPIES * DIM>(down_rows), quads_of<Up, RANK>(COPIES * DIM),
                                 static_cast<size_t>(EXPERTS) * DIM * sizeof(Router) / 16};
        warm_l2(regions, quads, blocks, arrived + 1);
        return;
    }
    unsigned sense = hyper_read_persistent<Up, COPIES, DIM, RANK, false, 1>(
        streams, weight, down, up, nullptr, projected, mixed, rows, nullptr, x_row, sums, arrived, down_rows, blocks,
        eps, 1);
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
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(arrived + 2) : "memory");
        last = before == ROUTERS - 1;
        if (last) {
            arrived[2] = 0;
        }
    }
    __syncthreads();
    if (last && threadIdx.x < ROUTE_THREADS) {
        route_token([=](int e) { return __ldcg(logits + e); }, bias, ids, weights, EXPERTS, USED, 1, 1.0f, 1,
                    ROUTE_THREADS, route_sync);
    }
}

#define HYPER_READ_ROUTED(name, Up, copies, dim, rank, experts, used, router_name, Router)                             \
    extern "C" __global__ void __launch_bounds__(persist_threads(copies, rank), 1)                                     \
        hyper_read_routed_##name##_##copies##_##dim##_##rank##_##experts##_##used##_##router_name(                     \
            const float* __restrict__ streams, const float* __restrict__ weight, const BlockQ8_0* __restrict__ down,   \
            const Up::Block* __restrict__ up, float* projected, float* __restrict__ mixed, uint8_t* __restrict__ rows, \
            uint8_t* x_row, float* sums, unsigned* arrived, const Router* __restrict__ router,                         \
            const float* __restrict__ bias, float* logits, unsigned* ids, float* weights, int down_rows, int blocks,   \
            float eps) {                                                                                               \
        hyper_read_routed<Up, Router, copies, dim, rank, experts, used>(streams, weight, down, up, projected, mixed,   \
                                                                        rows, x_row, sums, arrived, router, bias,      \
                                                                        logits, ids, weights, down_rows, blocks, eps); \
    }

// Block `blockIdx.x` of `Levels::ROWS` warps, `single_lanes` lanes a row: a single token's products of the rows of `w`
// with its int8 row `x`, as single_products gives them, each added to the token's `copies` streams as hyper_write adds
// a block's output, weighted by 2 sigmoid of the stream's injection, from `rank` on in `projected`, over `copies`.
template <typename Levels>
__device__ __forceinline__ void hyper_write_out(float* __restrict__ streams, const typename Levels::Block* w,
                                                const uint8_t* x, const float* __restrict__ projected, int rows,
                                                int cols, int copies, int rank) {
    const int lanes = single_lanes(cols);
    const int first = (blockIdx.x * Levels::ROWS + threadIdx.x / 32) * (32 / lanes) + threadIdx.x % 32 / lanes;
    const bool writes = threadIdx.x % lanes == 0 && first < rows;
    // The row's streams and injections load while the product sums; their weights follow it.
    float before[MOST_COPIES], injections[MOST_COPIES];
#pragma unroll
    for (int copy = 0; copy < MOST_COPIES; ++copy) {
        const bool here = writes && copy < copies;
        before[copy] = here ? streams[static_cast<size_t>(copy) * rows + first] : 0.0f;
        injections[copy] = here ? projected[rank + copy] : 0.0f;
    }
    int row;
    const float sum = single_product<Levels>(w, x, rows, cols, blockIdx.x, row);
    if (writes) {
#pragma unroll
        for (int copy = 0; copy < MOST_COPIES; ++copy) {
            if (copy < copies) {
                const float weight = 2.0f * sigmoid(injections[copy] / copies);
                streams[static_cast<size_t>(copy) * rows + row] = before[copy] + sum * weight;
            }
        }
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

// Values of each sum a thread of `hyper_write_parts` loads before it sums them.
constexpr int PARTS_LOADS = 8;

// The write of a hyper-connection of token `blockIdx.y`'s MoE output from its parts, summed as add_gated and add_picks
// sum them: the shared expert's `shared` gated by the sigmoid of `x` dot `gate`, then each of the token's `count` rows
// of `picked` in order; added to the token's `copies` streams as hyper_write adds. Blocks of 256 threads, a thread a
// value of a stream, each block gating as add_gated's block does.
extern "C" __global__ void hyper_write_parts(float* __restrict__ streams, const float* __restrict__ shared,
                                             const float* __restrict__ x, const float* __restrict__ gate,
                                             const float* __restrict__ picked, int count,
                                             const float* __restrict__ projected, int dim, int copies, int rank) {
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

// A warp: writes the head of `head_dim` values `in` gives to `out`, scaled to a root mean square of one and by
// `weight` unless it is null, its first `rope_dim` values turned by `position` as halves `rope_dim / 2` apart.
template <typename Out, typename In>
__device__ __forceinline__ void prepare_head(In in, Out* out, const float* weight, int head_dim, int rope_dim,
                                             float base, float position, float eps) {
    const int lane = threadIdx.x % 32, each = head_dim / 32;
    float scale = 1.0f;
    if (weight != nullptr) {
        float squares = 0.0f;
        for (int k = 0; k < each; ++k) {
            const float v = in(lane + 32 * k);
            squares += v * v;
        }
        scale = rsqrtf(warp_sum(squares) / head_dim + eps);
    }
    auto value = [&](int d) { return in(d) * scale * (weight != nullptr ? weight[d] : 1.0f); };
    const int half = rope_dim / 2;
    for (int d = lane; d < head_dim; d += 32) {
        float v;
        if (d < rope_dim) {
            const int pair = d % half;
            const float theta = position * powf(base, -2.0f * pair / rope_dim);
            float sin, cos;
            sincosf(theta, &sin, &cos);
            const float a = value(pair), b = value(pair + half);
            v = d < half ? a * cos - b * sin : a * sin + b * cos;
        } else {
            v = value(d);
        }
        if constexpr (sizeof(Out) == 2) {
            out[d] = __float2half_rn(v);
        } else {
            out[d] = v;
        }
    }
}

// Block (token), a warp a head: copies each of the token's `heads` heads of `head_dim` values from `from`, a head
// every `from_stride` floats from `from_offset` on and a token every `from_heads` of those, into `to` from row
// `first_row + token` on, prepared as prepare_head says for the position `start + token`.
template <typename Out>
__device__ __forceinline__ void prepare_heads_into(const float* __restrict__ from, int from_stride, int from_offset,
                                                   int from_heads, const float* __restrict__ weight, Out* to,
                                                   int heads, int head_dim, int rope_dim, float base, int first_row,
                                                   int start, float eps) {
    const int token = blockIdx.x, warp = threadIdx.x / 32;
    for (int head = warp; head < heads; head += blockDim.x / 32) {
        const float* in = from + static_cast<size_t>(token) * from_heads * from_stride + head * from_stride +
                          from_offset;
        Out* out = to + (static_cast<size_t>(first_row + token) * heads + head) * head_dim;
        prepare_head(
            [&](int d) { return in[d]; }, out, weight, head_dim, rope_dim, base, static_cast<float>(start + token),
            eps);
    }
}

extern "C" __global__ void prepare_heads(const float* __restrict__ from, int from_stride, int from_offset,
                                         int from_heads, const float* __restrict__ weight, __half* __restrict__ to,
                                         int heads, int head_dim, int rope_dim, float base, int first_row, int start,
                                         float eps) {
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, to, heads, head_dim, rope_dim, base,
                       first_row, start, eps);
}

extern "C" __global__ void prepare_heads_f32(const float* __restrict__ from, int from_stride, int from_offset,
                                             int from_heads, const float* __restrict__ weight, float* __restrict__ to,
                                             int heads, int head_dim, int rope_dim, float base, int first_row,
                                             int start, float eps) {
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, to, heads, head_dim, rope_dim, base,
                       first_row, start, eps);
}

// Block (block of keys), a warp: the pooled index key of block `first + blockIdx.x` into its row of `out`: the mean of
// its `ratio` rows of `head_dim` f16 in `raw`, which starts with block `first`, prepared as prepare_head says for the
// block's first position.
extern "C" __global__ void pool_blocks(const __half* __restrict__ raw, const float* __restrict__ weight,
                                       float* __restrict__ out, int head_dim, int ratio, int first, int rope_dim,
                                       float base, float eps) {
    const int block = first + blockIdx.x;
    const __half* rows = raw + static_cast<size_t>(blockIdx.x) * ratio * head_dim;
    const float share = 1.0f / ratio;
    auto mean = [&](int d) {
        float sum = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            sum += __half2float(rows[r * head_dim + d]);
        }
        return sum * share;
    };
    prepare_head(mean, out + static_cast<size_t>(block) * head_dim, weight, head_dim, rope_dim, base,
                 static_cast<float>(block * ratio), eps);
}

// The width of the heads attend_groups takes, and a block's keys a tile, warps and queries: 16 rows of the products a
// warp.
constexpr int GROUP_DIM = 256, GROUP_KEYS = 32, GROUP_WARPS = 4, GROUP_QUERIES = 16 * GROUP_WARPS;

// Rows a bit of a mask stands for, as a byte covers a tile of GROUP_KEYS rows, and the tokens whose bytes are read at
// once.
constexpr int MASK_BLOCK = GROUP_KEYS / 8, MASK_TOKENS = 8;

// Block (slot of `stride`), a thread a tile of GROUP_KEYS rows: the token's byte of each tile of its mask, a byte a
// tile and token, `stride` tokens a tile; a bit stands for MASK_BLOCK rows, set where they are of a block of
// `bits_per * MASK_BLOCK` rows that the token picks, its `counts[token]` picks in key order, or does not see whole yet. A
// slot past the tokens takes the last token's.
extern "C" __global__ void pick_mask(const unsigned* __restrict__ picks, const int* __restrict__ counts, int k,
                                     uint8_t* __restrict__ mask, int stride, int tiles, int tokens, int start,
                                     int bits_per) {
    constexpr int PER = GROUP_KEYS / MASK_BLOCK;
    const int token = min(static_cast<int>(blockIdx.x), tokens - 1), count = counts[token];
    const unsigned* row = picks + static_cast<size_t>(token) * k;
    const int open = (start + token + 1) / (MASK_BLOCK * bits_per) * bits_per;
    for (int tile = threadIdx.x; tile < tiles; tile += blockDim.x) {
        const int first = tile * PER;
        int lo = 0, hi = count;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (static_cast<int>(row[mid] + 1) * bits_per <= first) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        unsigned bits = 0;
        for (int i = lo; i < count && static_cast<int>(row[i]) * bits_per < first + PER; ++i) {
            const int from = row[i] * bits_per;
            for (int b = max(first, from); b < min(first + PER, from + bits_per); ++b) {
                bits |= 1u << (b - first);
            }
        }
        for (int b = max(first, open); b < first + PER; ++b) {
            bits |= 1u << (b - first);
        }
        mask[static_cast<size_t>(tile) * stride + blockIdx.x] = static_cast<uint8_t>(bits);
    }
}

// Chunk c of 8 halves of row r of a tile of rows GROUP_DIM wide, swizzled so that 8 rows at one chunk fall in distinct
// banks.
__device__ __forceinline__ int chunk_at(int r, int c) { return r * GROUP_DIM + 8 * (c ^ (r & 7)); }

// Block (GROUP_QUERIES queries, key head, split) of 4 warps, the last tokens first: attention on the tensor cores, f16
// in, f32 sums. A key head's queries are those of its `group` query heads, token by token, so a block may start and
// end between two of a token. Each query head of the key head attends over the rows from `split * part` on up to its
// token's own, `start + token`, those of the blocks its bits of `mask` set where there is one (as pick_mask lays it
// out, `mask_stride` tokens a tile), scaled by `scale`; tiles no token of the block picks are passed over. Where
// `blocks` is given, a single token's rows are numbered in the order it attends over them: those of its `block_count`
// blocks of `block_rows` rows in `blocks`, then its own from row `own` on. Unsplit, the output, gated by the sigmoid of
// its gate (a head every `gate_stride` floats from `gate_offset` on in `gates`), goes to its head of `out`; split, the
// block leaves each head's running maximum (in base 2), sum and output in its slot of `parts` for merge_groups.
template <Architecture Arch>
__device__ __forceinline__ void attend_groups_block(int group, const __half* queries, const __half* keys,
                                                    const __half* values, const float* gates, int gate_stride,
                                                    int gate_offset, Written out, int heads, int kv_heads, int tokens,
                                                    int start, float scale, float* parts, int part, const uint8_t* mask,
                                                    int mask_stride, const unsigned* blocks, int block_count,
                                                    int block_rows, int own) {
    constexpr int D = GROUP_DIM, T = GROUP_KEYS, M = GROUP_QUERIES, CHUNKS = D / 8;
    constexpr int THREADS = 32 * GROUP_WARPS;
    extern __shared__ __align__(16) uint16_t group_tiles[];
    uint16_t* qs = group_tiles;  // [M][D] the queries
    uint16_t* ks = qs + M * D;   // [T][D] a tile of keys
    uint16_t* vs = ks + T * D;   // [T][D] a tile of values
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    // The row and the chunk the lane names for ldmatrix_x4 of a 16 x 16 tile.
    const int r8 = (lane & 7) + 8 * ((lane >> 3) & 1), c8 = lane >> 4;
    // The block's first query, and the tokens of its first and its last.
    const int kv = blockIdx.y, query = (gridDim.x - 1 - blockIdx.x) * M;
    const int t0 = query / group, last = min((query + M - 1) / group, tokens - 1);
    const int begin = blockIdx.z * part, end = min(begin + part, start + last + 1);
    if (begin >= end) {
        return;
    }
#pragma unroll
    for (int k = 0; k < M * CHUNKS / THREADS; k++) {
        const int i = tid + k * THREADS, r = i / CHUNKS, c = i % CHUNKS;
        const int t = (query + r) / group, head = kv * group + (query + r) % group;
        const bool in = t < tokens;
        const __half* from = queries + (static_cast<size_t>(in ? t : 0) * heads + head) * D + 8 * c;
        Arch::copy_16(qs + chunk_at(r, c), from, in ? 16 : 0);
    }
    // Starts to copy the tile of rows from `first` of `rows`, zeros past the block's last.
    const auto load = [&](uint16_t* to, const __half* rows, int first) {
#pragma unroll
        for (int k = 0; k < T * CHUNKS / THREADS; k++) {
            const int i = tid + k * THREADS, r = i / CHUNKS, c = i % CHUNKS, row = first + r;
            const bool in = row < end;
            int at = row;
            if (blocks != nullptr) {
                const int gathered = block_rows * block_count;
                // The usual blocks divide by a constant, a shift.
                const int block = block_rows == MASK_BLOCK ? row / MASK_BLOCK : row / block_rows;
                at = row < gathered ? block_rows * (static_cast<int>(blocks[block]) - block) + row
                                    : own + row - gathered;
            }
            const __half* from = rows + (static_cast<size_t>(in ? at : 0) * kv_heads + kv) * D + 8 * c;
            Arch::copy_16(to + chunk_at(r, c), from, in ? 16 : 0);
        }
    };
    // The mask's byte of token `token` for the tile of rows from `first`, and the bytes after it.
    const auto bytes_at = [&](int first, int token) {
        return mask + static_cast<size_t>(first / T) * mask_stride + token;
    };
    // The first tile from `first` on that a token of the block picks.
    const auto picked = [&](int first) {
        if (mask == nullptr) {
            return first;
        }
        for (; first < end; first += T) {
            for (int from = t0 / MASK_TOKENS * MASK_TOKENS; from <= last; from += MASK_TOKENS) {
                const uint64_t of_block = (~0ull << 8 * max(t0 - from, 0)) &
                                          (~0ull >> 8 * max(from + MASK_TOKENS - 1 - last, 0));
                if ((*reinterpret_cast<const uint64_t*>(bytes_at(first, from)) & of_block) != 0) {
                    return first;
                }
            }
        }
        return first;
    };
    int first = picked(begin);
    if (first < end) {
        load(ks, keys, first);
    }
    Arch::copies_grouped();
    // The lane's two rows of the products are queries `own_query` and the eighth after it: each one's token, the last
    // for a row past the tokens, and the keys it sees, up to its own position.
    const int own_query = query + 16 * warp + g;
    int token[2], limit[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        token[i] = min((own_query + 8 * i) / group, last);
        limit[i] = min(start + token[i], end - 1);
    }
    const float factor = scale * 1.4426950408889634f;
    float o[D / 8][4] = {}, most[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
#pragma unroll 1
    while (first < end) {
        const int following = picked(first + T);
        unsigned row_bits[2] = {0xffu, 0xffu};
        if (mask != nullptr) {
            row_bits[0] = *bytes_at(first, token[0]);
            row_bits[1] = *bytes_at(first, token[1]);
        }
        load(vs, values, first);
        Arch::copies_grouped();
        Arch::template copies_pending<1>();
        __syncthreads();
        float s[T / 8][4] = {};
#pragma unroll
        for (int kk = 0; kk < D / 32; kk++) {
            uint32_t a0[4], a1[4];
            Arch::ldmatrix_x4(a0, qs + chunk_at(16 * warp + r8, 4 * kk + c8));
            Arch::ldmatrix_x4(a1, qs + chunk_at(16 * warp + r8, 4 * kk + 2 + c8));
#pragma unroll
            for (int n = 0; n < T / 8; n++) {
                uint32_t b[4];
                Arch::ldmatrix_x4(b, ks + chunk_at(8 * n + (lane & 7), 4 * kk + (lane >> 3)));
                Arch::mma_f16(s[n], a0, b[0], b[1]);
                Arch::mma_f16(s[n], a1, b[2], b[3]);
            }
        }
        __syncthreads();
        if (following < end) {
            load(ks, keys, following);
        }
        Arch::copies_grouped();
        float top[2] = {most[0], most[1]};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = first + 8 * n + 2 * tq + (e & 1);
                const bool seen = key <= limit[e >> 1] && (row_bits[e >> 1] >> ((key % T) / MASK_BLOCK) & 1u) != 0;
                s[n][e] = seen ? s[n][e] * factor : -INFINITY;
                top[e >> 1] = fmaxf(top[e >> 1], s[n][e]);
            }
        }
        float fade[2], base[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 1));
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 2));
            // A row that has seen no key yet keeps nothing.
            base[i] = top[i] == -INFINITY ? 0.0f : top[i];
            fade[i] = exp2f(most[i] - base[i]);
            most[i] = top[i];
        }
        uint32_t p[T / 16][4];
        float added[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
            float e[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                e[k] = exp2f(s[n][k] - base[k >> 1]);
                added[k >> 1] += e[k];
            }
            p[n / 2][2 * (n % 2)] = pack_halves(e[0], e[1]);
            p[n / 2][2 * (n % 2) + 1] = pack_halves(e[2], e[3]);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] = sum[i] * fade[i] + added[i];
        }
#pragma unroll
        for (int j = 0; j < D / 8; j++) {
            o[j][0] *= fade[0];
            o[j][1] *= fade[0];
            o[j][2] *= fade[1];
            o[j][3] *= fade[1];
        }
        Arch::template copies_pending<1>();
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < T / 16; kk++) {
#pragma unroll
            for (int j = 0; j < D / 8; j += 2) {
                uint32_t v[4];
                Arch::ldmatrix_x4_trans(v, vs + chunk_at(16 * kk + r8, j + c8));
                Arch::mma_f16(o[j], p[kk], v[0], v[1]);
                Arch::mma_f16(o[j + 1], p[kk], v[2], v[3]);
            }
        }
        __syncthreads();
        first = following;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
        const int in_token = own_query + 8 * i - token[i] * group;
        if (in_token >= group) {
            continue;
        }
        const size_t at = static_cast<size_t>(token[i]) * heads + kv * group + in_token;
        if (parts == nullptr) {
            const float inverse = 1.0f / sum[i];
            const float* gate = gates + at * gate_stride + gate_offset;
            const size_t to = at * D;
#pragma unroll
            for (int j = 0; j < D / 8; j++) {
                const int d = 8 * j + 2 * tq;
                const float2 gd = *reinterpret_cast<const float2*>(gate + d);
                out.put_pair(to + d, o[j][2 * i] * inverse * sigmoid(gd.x), o[j][2 * i + 1] * inverse * sigmoid(gd.y));
            }
        } else {
            float* slot = parts + (at * gridDim.z + blockIdx.z) * (D + 2);
            if (tq == 0) {
                slot[0] = most[i];
                slot[1] = sum[i];
            }
#pragma unroll
            for (int j = 0; j < D / 8; j++) {
                *reinterpret_cast<float2*>(slot + 2 + 8 * j + 2 * tq) = make_float2(o[j][2 * i], o[j][2 * i + 1]);
            }
        }
    }
}

#define ATTEND_GROUPS_OF(Arch, name, group)                                                                       \
    extern "C" __global__ void __launch_bounds__(32 * GROUP_WARPS, 1)                                             \
        name(const __half* queries, const __half* keys, const __half* values, const float* gates, int gate_stride, \
             int gate_offset, Written out, int heads, int kv_heads, int tokens, int start, float scale,           \
             float* parts, int part, const uint8_t* mask, int mask_stride, const unsigned* blocks,                \
             int block_count, int block_rows, int own) {                                                          \
        attend_groups_block<Arch>(group, queries, keys, values, gates, gate_stride, gate_offset, out, heads,      \
                                  kv_heads, tokens, start, scale, parts, part, mask, mask_stride, blocks,         \
                                  block_count, block_rows, own);                                                  \
    }

// attend_groups, and attend_groups_8 for eight query heads a key head: the constant saves registers.
#define ATTEND_GROUPS(Arch)                                                                                       \
    ATTEND_GROUPS_OF(Arch, attend_groups, heads / kv_heads)                                                       \
    ATTEND_GROUPS_OF(Arch, attend_groups_8, 8)

// Block (token, head), a thread a dim: merges the parts attend_groups left of the head, `splits` slots of up to `part`
// rows each, over the rows up to the token's own, `start + token`; the output, gated as attend_groups gates it, goes
// to its head of `out`.
extern "C" __global__ void merge_groups(const float* __restrict__ parts, const float* __restrict__ gates,
                                        int gate_stride, int gate_offset, Written out, int heads,
                                        int splits, int part, int start) {
    constexpr int SLOT = GROUP_DIM + 2;
    const int token = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int used = (start + token + part) / part;
    const float* slot = parts + (static_cast<size_t>(token) * heads + head) * splits * SLOT;
    float top = -INFINITY;
    for (int z = 0; z < used; z++) {
        top = fmaxf(top, slot[z * SLOT]);
    }
    float total = 0.0f, sum = 0.0f;
    for (int z = 0; z < used; z++) {
        const float weight = exp2f(slot[z * SLOT] - top);
        total += weight * slot[z * SLOT + 1];
        sum += weight * slot[z * SLOT + 2 + d];
    }
    const float gate = gates[static_cast<size_t>(token) * heads * gate_stride + head * gate_stride + gate_offset + d];
    out.put((static_cast<size_t>(token) * heads + head) * GROUP_DIM + d, sum / total * sigmoid(gate));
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

// Block (copy, token): the next-token layer's input, the token's embedding normed by `enorm` beside stream `copy`
// normed by its part of `hnorm`; its int8 row goes to `rows` unless null.
extern "C" __global__ void next_rows(const float* __restrict__ embedded, const float* __restrict__ streams,
                                     const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                     float* __restrict__ out, int dim, float eps, uint8_t* rows) {
    const size_t copy = blockIdx.x, token = blockIdx.y, row = token * gridDim.x + copy;
    const float* e = embedded + token * dim;
    const float* h = streams + row * dim;
    float e_squares = 0.0f, h_squares = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        e_squares += e[j] * e[j];
        h_squares += h[j] * h[j];
    }
    const float e_factor = rsqrtf(block_sum(e_squares) / dim + eps);
    const float h_factor = rsqrtf(block_sum(h_squares) / dim + eps);
    const int cols = 2 * dim;
    float* to = out + row * cols;
    uint8_t* int8_row = rows == nullptr ? nullptr : rows + row * int8_row_bytes(cols);
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const float value = j < dim ? e[j] * e_factor * enorm[j] : h[j - dim] * h_factor * hnorm[copy * dim + j - dim];
        to[j] = value;
        if (int8_row != nullptr) {
            round_group(value, int8_row, cols, j / 32, threadIdx.x % 32);
        }
    }
}
