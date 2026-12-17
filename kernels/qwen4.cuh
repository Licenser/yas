// Qwen4's own kernels: the reads and writes of its hyper-connected streams, its gated attention over grouped heads,
// the shared expert's gate and its per-layer embedding of hashed n-grams.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "architecture.cuh"
#include "grid.cuh"
#include "int8.cuh"
#include "levels.cuh"
#include "reduce.cuh"
#include "route.cuh"

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// Values of its row a thread of `group_norm` loads before summing their squares.
constexpr int NORM_LOADS = 8;

// Block (row, part): scales row blockIdx.x of `x`, `n` floats, to a root mean square of one, then by the `n` floats
// of `weight` from (row % groups) * n on, into `out`; a token's streams are `groups` rows of one weight. Unless `rows`
// is null, each token's `groups` rows also go there as one int8 row, `n` a multiple of 32. Each block sums its row's
// squares itself and writes every gridDim.y-th stretch of blockDim.x values from its part on, so a row's values are
// the same in any number of parts.
extern "C" __global__ void group_norm(const float* __restrict__ x, const float* __restrict__ weight,
                                      float* __restrict__ out, int n, int groups, float eps, uint8_t* rows) {
    const size_t row = blockIdx.x;
    const float* from = x + row * n;
    const float* scale = weight + (row % groups) * n;
    // The thread's first values and its first value's scale load at once, then sum in order.
    float values[NORM_LOADS];
#pragma unroll
    for (int k = 0; k < NORM_LOADS; ++k) {
        const int j = threadIdx.x + k * blockDim.x;
        values[k] = j < n ? from[j] : 0.0f;
    }
    const int first = blockIdx.y * blockDim.x + threadIdx.x;
    const float first_scale = first < n ? scale[first] : 0.0f;
    float squares = 0.0f;
#pragma unroll
    for (int k = 0; k < NORM_LOADS; ++k) {
        if (threadIdx.x + k * blockDim.x < n) {
            squares += values[k] * values[k];
        }
    }
    for (int j = threadIdx.x + NORM_LOADS * blockDim.x; j < n; j += blockDim.x) {
        squares += from[j] * from[j];
    }
    const float factor = rsqrtf(block_sum(squares) / n + eps);
    const int cols = groups * n;
    uint8_t* token_row = rows == nullptr ? nullptr : rows + row / groups * int8_row_bytes(cols);
    for (int j = first; j < n; j += gridDim.y * blockDim.x) {
        const float value = from[j] * factor * (j == first ? first_scale : scale[j]);
        out[row * n + j] = value;
        if (token_row != nullptr) {
            round_group(value, token_row, cols, (static_cast<int>(row % groups) * n + j) / 32, threadIdx.x % 32);
        }
    }
}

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

// Warps of a block of `hyper_read_persistent` that work, its threads with the warp that waits at the grid's barriers,
// and the widest streams and bottleneck it takes.
constexpr int PERSIST_WARPS = 16, PERSIST_THREADS = 32 * PERSIST_WARPS + 32, PERSIST_WAITER = 32 * PERSIST_WARPS;
constexpr int PERSIST_WIDTH = 8192, PERSIST_RANK = 32 * PERSIST_WARPS;
// Columns of the streams a warp's step of the down projection takes, 64 a lane, as `single_product` steps.
constexpr int DOWN_STEP = 2048;
// Warps of the blocks `group_norm` runs in, whose sums of squares the persistent read adds as `block_sum` does.
constexpr int NORM_WARPS = 8;
// Most tokens a launch of the persistent read's few-token kernels takes.
constexpr int PERSIST_TOKENS = 8;

// Warp t of block 8c + w, for each stream c of each token t: the sum of squares warp w of `group_norm` adds, into
// `sums[8 (copies t + c) + w]`.
__device__ __forceinline__ void persist_norm_sums(const float* __restrict__ streams, float* sums, int dim, int copies,
                                                  int tokens) {
    const int b = blockIdx.x, t = threadIdx.x / 32, lane = threadIdx.x % 32, at = 32 * (b % NORM_WARPS) + lane;
    if (t >= tokens || b >= NORM_WARPS * copies) {
        return;
    }
    const float* from = streams + static_cast<size_t>(t * copies + b / NORM_WARPS) * dim;
    float values[NORM_LOADS];
#pragma unroll
    for (int k = 0; k < NORM_LOADS; ++k) {
        const int j = at + k * 32 * NORM_WARPS;
        values[k] = j < dim ? from[j] : 0.0f;
    }
    float squares = 0.0f;
#pragma unroll
    for (int k = 0; k < NORM_LOADS; ++k) {
        if (at + k * 32 * NORM_WARPS < dim) {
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
__device__ __forceinline__ void persist_down(const BlockQ8_0* __restrict__ down, const uint8_t* x_row, float* projected,
                                             int width, int down_rows) {
    __shared__ int4 staged[PERSIST_WIDTH / 16];
    __shared__ __align__(16) float x_scales[PERSIST_WIDTH / 32];
    __shared__ float4 steps_of[PERSIST_WARPS][32];
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, steps = width / DOWN_STEP;
    const int row = PERSIST_WARPS / steps * b + warp / steps, step = warp % steps;
    const int col = 64 * lane + DOWN_STEP * step, chunks = width / 16 + width / 128;
    const bool works = warp < PERSIST_WARPS && row < down_rows;
    // Each block starts at its own chunk of the row, spreading the blocks' first reads over the L2.
    int4 got[2];
    int at[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int slot = threadIdx.x + i * 32 * PERSIST_WARPS;
        at[i] = slot < chunks ? (slot + 37 * b) % chunks : -1;
        if (at[i] >= 0) {
            got[i] = __ldcg(reinterpret_cast<const int4*>(x_row) + at[i]);
        }
    }
    uint32_t w[17];
    if (works) {
        Q8_0Levels::load(down + static_cast<size_t>(row) * (width / 32), col, w);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (at[i] >= width / 16) {
            reinterpret_cast<int4*>(x_scales)[at[i] - width / 16] = got[i];
        } else if (at[i] >= 0) {
            staged[at[i] ^ ((at[i] >> 3) & 3)] = got[i];
        }
    }
    __syncthreads();
    if (works) {
        int levels[16], q[16];
        float d[2];
        token_levels(nullptr, staged, true, col, levels);
        Q8_0Levels::unpack(w, q, d);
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

// The mix of columns 32 * blockIdx.x on, as `hyper_read_up` gives it: hyper_low's int8 row of `projected`, each copy's
// gates of the columns through `up`, rank / 64 lanes a row, and the mean of the gated `normed` streams.
__device__ __forceinline__ void persist_mix(const float* projected, const BlockQ8_0* __restrict__ up,
                                            const float (&normed)[MOST_COPIES][32], float* __restrict__ mixed,
                                            uint8_t* __restrict__ rows, int dim, int copies, int rank) {
    __shared__ __align__(16) uint8_t low[int8_row_bytes(PERSIST_RANK)];
    __shared__ float gates[MOST_COPIES * 32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, lanes = rank / 64, first = 32 * blockIdx.x;
    const int at = warp * (32 / lanes) + lane / lanes, copy = at / 32, col = 64 * (lane % lanes);
    const bool works = warp < PERSIST_WARPS && copy < copies;
    uint32_t w[17];
    if (works) {
        Q8_0Levels::load(up + static_cast<size_t>(copy * dim + first + at % 32) * (rank / 32), col, w);
    }
    if (warp < rank / 32) {
        round_group(silu(__ldcg(projected + 32 * warp + lane) / copies), low, rank, warp, lane);
    }
    __syncthreads();
    if (works) {
        int levels[16], q[16];
        float d[2], m[2];
        token_levels(low, nullptr, false, col, levels);
        Q8_0Levels::unpack(w, q, d);
        const float* scales = reinterpret_cast<const float*>(low + rank);
        float sum = 0.0f;
        add_decoded<Q8_0Levels>(q, d, m, levels, col, scales, scales + rank / 32, sum);
        sum = row_sum(sum, lanes);
        if (lane % lanes == 0) {
            gates[at] = sum;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float total = 0.0f;
#pragma unroll
        for (int c = 0; c < MOST_COPIES; ++c) {
            if (c < copies) {
                total += normed[c][lane] * sigmoid(gates[32 * c + lane]);
            }
        }
        const float value = total / copies;
        mixed[first + lane] = value;
        if (rows != nullptr) {
            round_group(value, rows, dim, blockIdx.x, lane);
        }
    }
}

// Tokens the persistent read's few-token steps take at once.
constexpr int PERSIST_PAIR = 2;

// The block's rows of the down projection, as `persist_down` gives them, for each of `tokens` int8 rows of `x_row`,
// PERSIST_PAIR at a time, into its row of `projected`: the rows' weights load once and stay in registers.
__device__ __forceinline__ void persist_down_few(const BlockQ8_0* __restrict__ down, const uint8_t* x_row,
                                                 float* projected, int width, int down_rows, int tokens) {
    __shared__ int4 staged[PERSIST_PAIR][PERSIST_WIDTH / 16];
    __shared__ __align__(16) float x_scales[PERSIST_PAIR][PERSIST_WIDTH / 32];
    __shared__ float2 scaled_of[PERSIST_PAIR][PERSIST_WARPS][32];
    __shared__ float2 d_of[PERSIST_WARPS][32];
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, steps = width / DOWN_STEP;
    const int row = PERSIST_WARPS / steps * b + warp / steps, step = warp % steps;
    const int col = 64 * lane + DOWN_STEP * step, chunks = width / 16 + width / 128;
    const bool works = warp < PERSIST_WARPS && row < down_rows;
    uint32_t w[17];
    for (int first = 0; first < tokens; first += PERSIST_PAIR) {
        const int count = min(PERSIST_PAIR, tokens - first);
        // Each block starts at its own chunk of the row, spreading the blocks' first reads over the L2.
        int4 got[PERSIST_PAIR][2];
        int at[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int slot = threadIdx.x + i * 32 * PERSIST_WARPS;
            at[i] = slot < chunks ? (slot + 37 * b) % chunks : -1;
        }
#pragma unroll
        for (int p = 0; p < PERSIST_PAIR; ++p) {
            const uint8_t* token_row = x_row + (first + p) * int8_row_bytes(width);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (p < count && at[i] >= 0) {
                    got[p][i] = __ldcg(reinterpret_cast<const int4*>(token_row) + at[i]);
                }
            }
        }
        if (works && first == 0) {
            Q8_0Levels::load(down + static_cast<size_t>(row) * (width / 32), col, w);
        }
        // The tokens before's steps are summed before these tokens' staging overwrites their inputs.
        if (first > 0) {
            __syncthreads();
        }
#pragma unroll
        for (int p = 0; p < PERSIST_PAIR; ++p) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (p < count && at[i] >= width / 16) {
                    reinterpret_cast<int4*>(x_scales[p])[at[i] - width / 16] = got[p][i];
                } else if (p < count && at[i] >= 0) {
                    staged[p][at[i] ^ ((at[i] >> 3) & 3)] = got[p][i];
                }
            }
        }
        __syncthreads();
        if (works) {
            int q[16];
            float d[2];
            Q8_0Levels::unpack(w, q, d);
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
template <int MOST>
__device__ __forceinline__ void persist_mix_few(const float* projected, const BlockQ8_0* __restrict__ up,
                                                const float (&normed)[MOST][MOST_COPIES][32],
                                                float* __restrict__ mixed, uint8_t* __restrict__ rows, int dim,
                                                int copies, int rank, int stride, int tokens) {
    __shared__ __align__(16) uint8_t low[PERSIST_PAIR][int8_row_bytes(PERSIST_RANK)];
    __shared__ float gates[PERSIST_PAIR][MOST_COPIES * 32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, lanes = rank / 64, first_col = 32 * blockIdx.x;
    const int at = warp * (32 / lanes) + lane / lanes, copy = at / 32, col = 64 * (lane % lanes);
    const bool works = warp < PERSIST_WARPS && copy < copies;
    uint32_t w[17];
    if (works) {
        Q8_0Levels::load(up + static_cast<size_t>(copy * dim + first_col + at % 32) * (rank / 32), col, w);
    }
    for (int first = 0; first < tokens; first += PERSIST_PAIR) {
        const int count = min(PERSIST_PAIR, tokens - first);
        // Warp g rounds group g % (rank / 32) of token g / (rank / 32).
        for (int g = warp; warp < PERSIST_WARPS && g < count * (rank / 32); g += PERSIST_WARPS) {
            const int p = g / (rank / 32), group = g % (rank / 32);
            const float* row = projected + static_cast<size_t>(first + p) * stride;
            round_group(silu(__ldcg(row + 32 * group + lane) / copies), low[p], rank, group, lane);
        }
        __syncthreads();
        if (works) {
            int q[16];
            float d[2], m[2];
            Q8_0Levels::unpack(w, q, d);
#pragma unroll
            for (int p = 0; p < PERSIST_PAIR; ++p) {
                if (p < count) {
                    int levels[16];
                    token_levels(low[p], nullptr, false, col, levels);
                    const float* scales = reinterpret_cast<const float*>(low[p] + rank);
                    float sum = 0.0f;
                    add_decoded<Q8_0Levels>(q, d, m, levels, col, scales, scales + rank / 32, sum);
                    sum = row_sum(sum, lanes);
                    if (lane % lanes == 0) {
                        gates[p][at] = sum;
                    }
                }
            }
        }
        __syncthreads();
        if (warp < count) {
            const int t = first + warp;
            float total = 0.0f;
#pragma unroll
            for (int c = 0; c < MOST_COPIES; ++c) {
                if (c < copies) {
                    total += normed[t][c][lane] * sigmoid(gates[warp][32 * c + lane]);
                }
            }
            const float value = total / copies;
            mixed[static_cast<size_t>(t) * dim + first_col + lane] = value;
            if (rows != nullptr) {
                round_group(value, rows + t * int8_row_bytes(dim), dim, blockIdx.x, lane);
            }
        }
    }
}

// Quads of 16 bytes of the persistent read's q8_0 `down`, of `down_rows` rows, and of its `up`, for warm_l2.
template <int COPIES, int DIM>
__device__ __forceinline__ size_t persist_down_quads(int down_rows) {
    return static_cast<size_t>(down_rows) * (COPIES * DIM / 32) * sizeof(BlockQ8_0) / 16;
}
template <int COPIES, int DIM, int RANK>
__device__ __forceinline__ constexpr size_t persist_up_quads() {
    return static_cast<size_t>(COPIES * DIM) * (RANK / 32) * sizeof(BlockQ8_0) / 16;
}

// Each of `tokens` tokens' hyper read through q8_0 `down` and `up` in one launch, the bits of group_norm, the
// single-token product and hyper_read_up; spare blocks warm the L2. Returns the sense of its grid barriers.
template <int COPIES, int DIM, int RANK, int MOST>
__device__ __forceinline__ unsigned hyper_read_persistent(const float* __restrict__ streams,
                                                          const float* __restrict__ weight,
                                                          const BlockQ8_0* __restrict__ down,
                                                          const BlockQ8_0* __restrict__ up, float* projected,
                                                          float* __restrict__ mixed, uint8_t* __restrict__ rows,
                                                          uint8_t* x_row, float* sums, unsigned* arrived,
                                                          int down_rows, int blocks, float eps, int tokens) {
    constexpr int WIDTH = COPIES * DIM;
    static_assert(WIDTH % DOWN_STEP == 0 && WIDTH <= PERSIST_WIDTH && PERSIST_WARPS % (WIDTH / DOWN_STEP) == 0,
                  "streams whole steps of a warp wide, a row's steps in a block");
    static_assert(DIM % 32 == 0 && DIM <= NORM_LOADS * 32 * NORM_WARPS, "streams group_norm's blocks sum");
    static_assert(COPIES <= MOST_COPIES, "copies a block's mix holds");
    static_assert(RANK % 128 == 0 && ((RANK / 64) & (RANK / 64 - 1)) == 0 && RANK <= PERSIST_RANK &&
                      COPIES * (RANK / 64) <= PERSIST_WARPS,
                  "a bottleneck whose rows of up a block's warps hold");
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= blocks) {
        const uint4* weights[2] = {reinterpret_cast<const uint4*>(down), reinterpret_cast<const uint4*>(up)};
        const size_t quads[2] = {persist_down_quads<COPIES, DIM>(down_rows), persist_up_quads<COPIES, DIM, RANK>()};
        warm_l2(weights, quads, blocks, arrived + 1);
        return 0;
    }
    static_assert(MOST <= PERSIST_TOKENS && MOST <= PERSIST_WARPS, "tokens whose sums a block's warps add");
    __shared__ float normed[MOST][MOST_COPIES][32];
    unsigned sense = threadIdx.x == PERSIST_WAITER ? barrier_sense(arrived) : 0u;
    const bool own = warp < COPIES && b < DIM / 32;
    tokens = MOST == 1 ? 1 : tokens;
    float values[MOST] = {}, scale = 0.0f;
    if (own) {
        scale = weight[warp * DIM + 32 * b + lane];
#pragma unroll
        for (int t = 0; t < MOST; ++t) {
            if (t < tokens) {
                values[t] = streams[t * WIDTH + warp * DIM + 32 * b + lane];
            }
        }
    }
    persist_norm_sums(streams, sums, DIM, COPIES, tokens);
    grid_barrier(arrived, sense, blocks, PERSIST_WAITER);
    if (own) {
#pragma unroll
        for (int t = 0; t < MOST; ++t) {
            if (t < tokens) {
                const float* own_sums = sums + NORM_WARPS * (COPIES * t + warp);
                const float part = lane < NORM_WARPS ? __ldcg(own_sums + lane) : 0.0f;
                const float factor = rsqrtf(warp_sum(part) / DIM + eps);
                const float normed_value = values[t] * factor * scale;
                normed[t][warp][lane] = normed_value;
                round_group(normed_value, x_row + t * int8_row_bytes(WIDTH), WIDTH, warp * (DIM / 32) + b, lane);
            }
        }
    }
    grid_barrier(arrived, sense, blocks, PERSIST_WAITER);
    if constexpr (MOST == 1) {
        persist_down(down, x_row, projected, WIDTH, down_rows);
    } else {
        persist_down_few(down, x_row, projected, WIDTH, down_rows, tokens);
    }
    grid_barrier(arrived, sense, blocks, PERSIST_WAITER);
    if (b < DIM / 32) {
        if constexpr (MOST == 1) {
            persist_mix(projected, up, normed[0], mixed, rows, DIM, COPIES, RANK);
        } else {
            persist_mix_few<MOST>(projected, up, normed, mixed, rows, DIM, COPIES, RANK, down_rows, tokens);
        }
    }
    return sense;
}

#define HYPER_READ_PERSISTENT(copies, dim, rank, most, suffix)                                                         \
    extern "C" __global__ void __launch_bounds__(PERSIST_THREADS, 1)                                                   \
        hyper_read_persistent_##copies##_##dim##_##rank##suffix(                                                       \
            const float* __restrict__ streams, const float* __restrict__ weight, const BlockQ8_0* __restrict__ down,   \
            const BlockQ8_0* __restrict__ up, float* projected, float* __restrict__ mixed, uint8_t* __restrict__ rows, \
            uint8_t* x_row, float* sums, unsigned* arrived, int down_rows, int blocks, float eps, int tokens) {        \
        hyper_read_persistent<copies, dim, rank, most>(streams, weight, down, up, projected, mixed, rows, x_row, sums, \
                                                       arrived, down_rows, blocks, eps, tokens);                       \
    }

// Qwen4-35B-A3B's streams: 4 copies of 2048, through a bottleneck of 256, for a single token and for a few.
HYPER_READ_PERSISTENT(4, 2048, 256, 1, )
HYPER_READ_PERSISTENT(4, 2048, 256, PERSIST_TOKENS, _few)

// Rows of the router a block of the routed read multiplies, a warp a row, and the threads of the block that routes.
constexpr int ROUTE_ROWS = 4, ROUTE_THREADS = 256;

// The barrier of the routing block's first ROUTE_THREADS threads.
__device__ __forceinline__ void route_sync() { asm volatile("bar.sync 1, %0;" ::"n"(ROUTE_THREADS) : "memory"); }

// A token's hyper_read_persistent, then its route over the rows of the f32 `router`, the bits of matrix_f32 and route.
template <int COPIES, int DIM, int RANK, int EXPERTS, int USED>
__device__ __forceinline__ void hyper_read_routed(const float* __restrict__ streams, const float* __restrict__ weight,
                                                  const BlockQ8_0* __restrict__ down, const BlockQ8_0* __restrict__ up,
                                                  float* projected, float* __restrict__ mixed,
                                                  uint8_t* __restrict__ rows, uint8_t* x_row, float* sums,
                                                  unsigned* arrived, const float* __restrict__ router,
                                                  const float* __restrict__ bias, float* logits, unsigned* ids,
                                                  float* weights, int down_rows, int blocks, float eps) {
    constexpr int ROUTERS = EXPERTS / ROUTE_ROWS;
    static_assert(EXPERTS % ROUTE_ROWS == 0 && ROUTERS <= DIM / 32, "the router's rows in the mixing blocks");
    static_assert(EXPERTS <= ROUTE_THREADS && ROUTE_THREADS <= 32 * PERSIST_WARPS && USED <= 32,
                  "a thread an expert, a lane a pick");
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // The spare blocks warm the router after the read's weights; the read then finds no spare block.
    if (b >= blocks) {
        const uint4* regions[3] = {reinterpret_cast<const uint4*>(down), reinterpret_cast<const uint4*>(up),
                                   reinterpret_cast<const uint4*>(router)};
        const size_t quads[3] = {persist_down_quads<COPIES, DIM>(down_rows), persist_up_quads<COPIES, DIM, RANK>(),
                                 static_cast<size_t>(EXPERTS) * DIM * sizeof(float) / 16};
        warm_l2(regions, quads, blocks, arrived + 1);
        return;
    }
    unsigned sense = hyper_read_persistent<COPIES, DIM, RANK, 1>(streams, weight, down, up, projected, mixed, rows,
                                                                 x_row, sums, arrived, down_rows, blocks, eps, 1);
    if (b >= ROUTERS) {
        return;
    }
    // Warp w < ROUTE_ROWS of block b loads router row ROUTE_ROWS b + w while the blocks wait for the whole mix.
    const bool routes = warp < ROUTE_ROWS;
    const float* row = router + static_cast<size_t>(ROUTE_ROWS * b + warp) * DIM;
    float w[DIM / 32];
    if (routes) {
#pragma unroll
        for (int k = 0; k < DIM / 32; ++k) {
            w[k] = row[lane + 32 * k];
        }
    }
    grid_barrier(arrived, sense, ROUTERS, PERSIST_WAITER);
    // The mix, staged once a block, each block starting at its own place to spread the loads over the L2.
    __shared__ __align__(16) float x[DIM];
    for (int i = threadIdx.x; i < DIM / 4; i += PERSIST_THREADS) {
        const int at = (i + 37 * b) % (DIM / 4);
        reinterpret_cast<float4*>(x)[at] = __ldcg(reinterpret_cast<const float4*>(mixed) + at);
    }
    __syncthreads();
    if (routes) {
        // A lane sums its columns in order, as matrix_f32 sums a single token.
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
    if (threadIdx.x == PERSIST_WAITER) {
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

#define HYPER_READ_ROUTED(copies, dim, rank, experts, used)                                                            \
    extern "C" __global__ void __launch_bounds__(PERSIST_THREADS, 1)                                                   \
        hyper_read_routed_##copies##_##dim##_##rank##_##experts##_##used(                                              \
            const float* __restrict__ streams, const float* __restrict__ weight, const BlockQ8_0* __restrict__ down,   \
            const BlockQ8_0* __restrict__ up, float* projected, float* __restrict__ mixed,                             \
            uint8_t* __restrict__ rows, uint8_t* x_row, float* sums, unsigned* arrived,                                \
            const float* __restrict__ router, const float* __restrict__ bias, float* logits, unsigned* ids,            \
            float* weights, int down_rows, int blocks, float eps) {                                                    \
        hyper_read_routed<copies, dim, rank, experts, used>(streams, weight, down, up, projected, mixed, rows,         \
                                                            x_row, sums, arrived, router, bias, logits, ids, weights, \
                                                            down_rows, blocks, eps);                                  \
    }

// Qwen4-35B-A3B's router: 256 experts, 8 picked a token.
HYPER_READ_ROUTED(4, 2048, 256, 256, 8)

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
        const float weight = 2.0f * sigmoid(projected[token * stride + rank + copy] / copies);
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
        const float weight = 2.0f * sigmoid(injection / copies);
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
// its `ratio` rows of `head_dim` f16 in `raw`, prepared as prepare_head says for the block's first position.
extern "C" __global__ void pool_blocks(const __half* __restrict__ raw, const float* __restrict__ weight,
                                       float* __restrict__ out, int head_dim, int ratio, int first, int rope_dim,
                                       float base, float eps) {
    const int block = first + blockIdx.x;
    const __half* rows = raw + static_cast<size_t>(block) * ratio * head_dim;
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

// The width of the heads attend_groups takes, the query heads that share a key head, and a block's keys a tile, warps
// and tokens: a warp's 16 rows of the products are 2 tokens of the 8 query heads.
constexpr int GROUP_DIM = 256, GROUP = 8, GROUP_KEYS = 32, GROUP_WARPS = 4, GROUP_TOKENS = 2 * GROUP_WARPS;

// Rows a bit of a mask stands for: a byte covers a tile of GROUP_KEYS rows.
constexpr int MASK_BLOCK = GROUP_KEYS / 8;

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

__device__ __forceinline__ uint32_t pack_halves(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

// Block (8 tokens, key head, split) of 4 warps, the last tokens first: attention on the tensor cores, f16 in, f32 sums.
// Each query head of the key head attends over the rows from `split * part` on up to its token's own, `start + token`,
// those of the blocks its bits of `mask` set where there is one (as pick_mask lays it out, `mask_stride` tokens a
// tile), scaled by `scale`; tiles no token of the block picks are passed over. Where `blocks` is given, a single
// token's rows are numbered in the order it attends over them: those of its `block_count` blocks of `block_rows` rows
// in `blocks`, then its own from row `own` on. Unsplit, the output, gated by the sigmoid of its gate (a head every
// `gate_stride` floats from `gate_offset` on in `gates`), goes to its head of `out`; split, the block leaves each
// head's running maximum (in base 2), sum and output in its slot of `parts` for merge_groups.
template <Architecture Arch>
__device__ __forceinline__ void attend_groups_block(const __half* queries, const __half* keys, const __half* values,
                                                    const float* gates, int gate_stride, int gate_offset, float* out,
                                                    int heads, int kv_heads, int tokens, int start, float scale,
                                                    float* parts, int part, const uint8_t* mask, int mask_stride,
                                                    const unsigned* blocks, int block_count, int block_rows,
                                                    int own) {
    constexpr int D = GROUP_DIM, T = GROUP_KEYS, M = GROUP * GROUP_TOKENS, CHUNKS = D / 8;
    constexpr int THREADS = 32 * GROUP_WARPS;
    extern __shared__ __align__(16) uint16_t group_tiles[];
    uint16_t* qs = group_tiles;  // [M][D] the queries, a row a token's head
    uint16_t* ks = qs + M * D;   // [T][D] a tile of keys
    uint16_t* vs = ks + T * D;   // [T][D] a tile of values
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    // The row and the chunk the lane names for ldmatrix_x4 of a 16 x 16 tile.
    const int r8 = (lane & 7) + 8 * ((lane >> 3) & 1), c8 = lane >> 4;
    const int t0 = (gridDim.x - 1 - blockIdx.x) * GROUP_TOKENS, kv = blockIdx.y;
    const int last = min(t0 + GROUP_TOKENS, tokens) - 1;
    const int begin = blockIdx.z * part, end = min(begin + part, start + last + 1);
    if (begin >= end) {
        return;
    }
#pragma unroll
    for (int k = 0; k < M * CHUNKS / THREADS; k++) {
        const int i = tid + k * THREADS, r = i / CHUNKS, c = i % CHUNKS, t = t0 + r / GROUP;
        const bool in = t < tokens;
        const __half* from = queries + (static_cast<size_t>(in ? t : 0) * heads + kv * GROUP + r % GROUP) * D + 8 * c;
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
    // The bits of the block's tokens for the tile of rows from `first`, a byte a token, every bit set without a mask.
    const auto bits = [&](int first) -> uint64_t {
        return mask == nullptr
                   ? ~0ull
                   : *reinterpret_cast<const uint64_t*>(mask + static_cast<size_t>(first / T) * mask_stride + t0);
    };
    // The first tile from `first` on that a token of the block picks.
    const auto picked = [&](int first) {
        while (first < end && bits(first) == 0) {
            first += T;
        }
        return first;
    };
    int first = picked(begin);
    if (first < end) {
        load(ks, keys, first);
    }
    Arch::copies_grouped();
    // The lane's two rows of the products: heads g of tokens t0 + 2 * warp and the one after, each seeing the keys up
    // to its own position; a row past the tokens sees those of the last.
    int limit[2], row_shift[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        limit[i] = min(start + min(t0 + 2 * warp + i, last), end - 1);
        row_shift[i] = 8 * (min(t0 + 2 * warp + i, last) - t0);
    }
    const float factor = scale * 1.4426950408889634f;
    float o[D / 8][4] = {}, most[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
#pragma unroll 1
    while (first < end) {
        const int following = picked(first + T);
        const uint64_t tile_bits = bits(first);
        const unsigned row_bits[2] = {static_cast<unsigned>(tile_bits >> row_shift[0]) & 0xffu,
                                      static_cast<unsigned>(tile_bits >> row_shift[1]) & 0xffu};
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
        const int t = t0 + 2 * warp + i, head = kv * GROUP + g;
        if (t >= tokens) {
            continue;
        }
        if (parts == nullptr) {
            const float inverse = 1.0f / sum[i];
            const float* gate = gates + static_cast<size_t>(t) * heads * gate_stride + head * gate_stride + gate_offset;
            float* to = out + (static_cast<size_t>(t) * heads + head) * D;
#pragma unroll
            for (int j = 0; j < D / 8; j++) {
                const int d = 8 * j + 2 * tq;
                const float2 gd = *reinterpret_cast<const float2*>(gate + d);
                *reinterpret_cast<float2*>(to + d) =
                    make_float2(o[j][2 * i] * inverse * sigmoid(gd.x), o[j][2 * i + 1] * inverse * sigmoid(gd.y));
            }
        } else {
            float* slot = parts + ((static_cast<size_t>(t) * heads + head) * gridDim.z + blockIdx.z) * (D + 2);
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

#define ATTEND_GROUPS(Arch)                                                                                       \
    extern "C" __global__ void __launch_bounds__(32 * GROUP_WARPS, 1)                                             \
        attend_groups(const __half* queries, const __half* keys, const __half* values, const float* gates,        \
                      int gate_stride, int gate_offset, float* out, int heads, int kv_heads, int tokens, int start, \
                      float scale, float* parts, int part, const uint8_t* mask, int mask_stride,                  \
                      const unsigned* blocks, int block_count, int block_rows, int own) {                         \
        attend_groups_block<Arch>(queries, keys, values, gates, gate_stride, gate_offset, out, heads, kv_heads,  \
                                  tokens, start, scale, parts, part, mask, mask_stride, blocks, block_count,      \
                                  block_rows, own);                                                               \
    }

// Block (token, head), a thread a dim: merges the parts attend_groups left of the head, `splits` slots of up to `part`
// rows each, over the rows up to the token's own, `start + token`; the output, gated as attend_groups gates it, goes
// to its head of `out`.
extern "C" __global__ void merge_groups(const float* __restrict__ parts, const float* __restrict__ gates,
                                        int gate_stride, int gate_offset, float* __restrict__ out, int heads,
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
    out[(static_cast<size_t>(token) * heads + head) * GROUP_DIM + d] = sum / total * sigmoid(gate);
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

// Block (stream, token): the gate of a per-layer embedding on one of a token's `copies` streams, from how far its
// normed key matches the normed stream; writes the stream's gated value, the token's `value` times the gate, into
// `gated`, and that normed by `norm_conv` into `normed`. Each norm is over the stream's `dim` values.
extern "C" __global__ void ple_gate(const float* __restrict__ keys, const float* __restrict__ streams,
                                    const float* __restrict__ values, const float* __restrict__ norm_key,
                                    const float* __restrict__ norm_query, const float* __restrict__ norm_conv,
                                    float* __restrict__ gated, float* __restrict__ normed, int dim, int copies,
                                    float eps) {
    const int copy = blockIdx.x, token = blockIdx.y;
    const size_t row = (static_cast<size_t>(token) * copies + copy) * dim;
    const float* value = values + static_cast<size_t>(token) * dim;
    const float* nk = norm_key + copy * dim;
    const float* nq = norm_query + copy * dim;
    float key_squares = 0.0f, query_squares = 0.0f, value_squares = 0.0f, dot = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float k = keys[row + j], q = streams[row + j], v = value[j];
        key_squares += k * k;
        query_squares += q * q;
        value_squares += v * v;
        dot += k * nk[j] * q * nq[j];
    }
    key_squares = block_sum(key_squares);
    query_squares = block_sum(query_squares);
    value_squares = block_sum(value_squares);
    dot = block_sum(dot);
    const float similarity = dot * rsqrtf(key_squares / dim + eps) * rsqrtf(query_squares / dim + eps) / sqrtf(dim);
    const float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(similarity), 1e-6f)), similarity));
    const float factor = rsqrtf(gate * gate * value_squares / dim + eps);
    const float* nc = norm_conv + copy * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float g = value[j] * gate;
        gated[row + j] = g;
        normed[row + j] = g * factor * nc[j];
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

// A logit's key for the largest of a row, the lowest index among equals: its value's order in the high half, the
// index's complement in the low; zero, which every key beats, for a NaN and minus infinity, which never win.
__device__ __forceinline__ unsigned long long likeliest_key(float value, unsigned index) {
    if (!(value > -INFINITY)) {
        return 0ull;
    }
    const unsigned bits = value == 0.0f ? 0u : __float_as_uint(value);
    const unsigned order = (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
    return (static_cast<unsigned long long>(order) << 32) | ~index;
}

// Block (part, row): the largest key, as likeliest_key makes them, of the row's logits its part holds, `n` a row,
// raised into the row's `best`, which starts at zero. Blocks of 256 threads.
extern "C" __global__ void __launch_bounds__(256) likeliest(const float* __restrict__ logits, int n,
                                                            unsigned long long* best) {
    __shared__ unsigned long long most[256];
    const float* row = logits + static_cast<size_t>(blockIdx.y) * n;
    unsigned long long key = 0ull;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        key = max(key, likeliest_key(row[i], static_cast<unsigned>(i)));
    }
    most[threadIdx.x] = key;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            most[threadIdx.x] = max(most[threadIdx.x], most[threadIdx.x + half]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && most[0] != 0ull) {
        atomicMax(best + blockIdx.y, most[0]);
    }
}

// Block (part, row), 256 threads: its part of sum exp(logit - logit[best]) into `shares`, summed in order on the host.
extern "C" __global__ void __launch_bounds__(256) likeliest_shares(const float* __restrict__ logits, int n,
                                                                   const unsigned long long* __restrict__ best,
                                                                   float* __restrict__ shares) {
    const float* row = logits + static_cast<size_t>(blockIdx.y) * n;
    const unsigned long long key = best[blockIdx.y];
    const float top = key == 0ull ? 0.0f : row[~static_cast<unsigned>(key)];
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float value = row[i];
        if (value > -INFINITY) {
            sum += expf(value - top);
        }
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0) {
        shares[static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
    }
}
