// The kernels only Qwen4 runs: its hyper-connections, from a token's read of its streams to the write of a block's
// output, its heads and their attention in groups, and its per-layer embeddings.

#include "common.h"
#include "halves.h"
#include "levels.h"
#include "route.h"

inline float silu(float x) { return x / (1.0f + exp(-x)); }

// The bottleneck of a hyper-connection read: for each of `tokens` rows of `projected`, `stride` floats each, silu
// of its first `rank` values over `copies`, into a row of `rank` in `low`, and unless `rows` is null its int8 row
// there, `rank` a multiple of 32. A thread a value.
KERNEL void hyper_low(__global const float* restrict projected, __global float* restrict low, int rank, int stride,
                      int copies, int tokens, __global uchar* rows) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < (size_t)tokens * rank) {
        const float value = silu(projected[i / rank * stride + i % rank] / copies);
        low[i] = value;
        if (rows != 0) {
            const int col = (int)(i % rank);
            round_group(value, rows + i / rank * int8_row_bytes(rank), rank, col / 32, LANE);
        }
    }
}

// The read of a hyper-connection: each of a token's `dim` values is the mean over its `copies` streams of the
// normed stream `normed` gated by the sigmoid of `gates`; unless `rows` is null, the token's int8 row goes there,
// `dim` a multiple of 32. A thread a value.
KERNEL void hyper_mix(__global const float* restrict normed, __global const float* restrict gates,
                      __global float* restrict mixed, int dim, int copies, int tokens, __global uchar* rows) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < (size_t)tokens * dim) {
        const size_t token = i / dim, j = i % dim;
        float sum = 0.0f;
        for (int c = 0; c < copies; ++c) {
            const size_t at = (token * copies + c) * dim + j;
            sum += normed[at] * sigmoid(gates[at]);
        }
        const float value = sum / copies;
        mixed[i] = value;
        if (rows != 0) {
            round_group(value, rows + token * int8_row_bytes(dim), dim, (int)j / 32, LANE);
        }
    }
}

// The most copies of the streams a single token's read or write in one launch takes.
#define MOST_COPIES 8

// Block (32 columns) of `copies * lanes` warps, `lanes = rank / 64` lanes a row of `up`: a single token's hyper
// read after its down projection. hyper_low's int8 row of `projected` goes to local memory, the block's columns'
// gates of each copy come from `up`, a step of 64 columns a lane, and hyper_mix writes each column's value to
// `mixed` and, unless `rows` is null, its int8 row: the bits of hyper_low, the single-token product and hyper_mix.
#define HYPER_READ_UP(name, NAME)                                                                                  \
    KERNEL void hyper_read_up_##name(__global const float* restrict projected, __global const Block_##name* up,    \
                                     __global const float* restrict normed, __global float* restrict mixed,        \
                                     __global uchar* rows, int dim, int copies, int rank, __local uchar* low) {     \
        __local float* gates = (__local float*)(low + int8_row_bytes(rank));                                       \
        const int warp = threadIdx_x / 32, lane = LANE, warps = blockDim_x / 32;                                   \
        const int lanes = rank / 64, first = blockIdx_x * 32;                                                      \
        /* The block's rows are each copy's 32 columns in turn, `32 / lanes` a warp. */                            \
        const int at = warp * (32 / lanes) + lane / lanes, copy = at / 32, col = 64 * (lane % lanes);              \
        __global const Block_##name* blocks = up + (size_t)(copy * dim + first + at % 32) * (rank / NAME##_VALUES); \
        /* The row's weights and warp 0's normed values load while the bottleneck's row is made. */                \
        int q[16];                                                                                                 \
        float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                          \
        decode_##name(blocks, col, q, d, m);                                                                       \
        float own[MOST_COPIES];                                                                                    \
        for (int c = 0; c < MOST_COPIES; ++c) {                                                                    \
            own[c] = warp == 0 && c < copies ? normed[(size_t)c * dim + first + lane] : 0.0f;                      \
        }                                                                                                          \
        for (int g = warp; g < rank / 32; g += warps) {                                                            \
            round_group_local(silu(projected[32 * g + lane] / copies), low, rank, g, lane);                        \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        int levels[16], dots[64 / NAME##_SCALE];                                                                   \
        token_levels_local(low, col, levels);                                                                      \
        __local const float* x_scales = (__local const float*)(low + rank);                                        \
        decoded_dots(q, levels, NAME##_SCALE, dots);                                                               \
        float sum = add_dots_local(dots, d, m, NAME##_SCALE, SUMMED(NAME), col, x_scales, x_scales + rank / 32,     \
                                   0.0f);                                                                          \
        if (ADDED(NAME)) {                                                                                         \
            sum = less_minimums(levels, m, x_scales[col / 32], x_scales[col / 32 + 1], sum);                       \
        }                                                                                                          \
        sum = row_sum(sum, lanes);                                                                                 \
        if (lane % lanes == 0) {                                                                                   \
            gates[at] = sum;                                                                                       \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        if (warp == 0) {                                                                                           \
            float total = 0.0f;                                                                                    \
            for (int c = 0; c < MOST_COPIES; ++c) {                                                                \
                if (c < copies) {                                                                                  \
                    total += own[c] * sigmoid(gates[32 * c + lane]);                                               \
                }                                                                                                  \
            }                                                                                                      \
            const float value = total / copies;                                                                    \
            mixed[first + lane] = value;                                                                           \
            if (rows != 0) {                                                                                       \
                round_group(value, rows, dim, first / 32, lane);                                                   \
            }                                                                                                      \
        }                                                                                                          \
    }

HYPER_READ_UP(q4_k, Q4_K)
HYPER_READ_UP(q5_k, Q5_K)
HYPER_READ_UP(q6_k, Q6_K)
HYPER_READ_UP(q8_0, Q8_0)

// Warps of a block of the persistent read that work, each copy's rows of 32 columns at 64 columns of the bottleneck a
// lane.
#define PERSIST_WARPS(COPIES, RANK) ((COPIES) * ((RANK) / 64))
// Columns of the streams a warp's step of the down projection takes, 64 a lane, as `single_product` steps.
#define DOWN_STEP 2048
// Most tokens a launch of the persistent read's few-token kernels takes, and those its steps take at once.
#define PERSIST_TOKENS 8
#define PERSIST_PAIR 2

// The sense of the barrier's count `arrived`, read before the block first arrives: its top bit, flipped by each
// barrier.
inline uint barrier_sense(__global uint* arrived) { return acquire_word(arrived) & 0x80000000u; }

// The word of `arrived` that a block sets when it gives up waiting; a block looks at the count MOST_LOOKS times, about
// half a second and far over any wait for blocks that run, and at the word every LOOKS of them.
#define GAVE_UP 3
#define LOOKS 1024
#define MOST_LOOKS (1 << 20)

// Waits until the grid's first `blocks` blocks have all arrived, each block's writes before it seen by all after
// it. Thread `waiter` arrives for its block: block 0 adds 2^31 - (blocks - 1) and the others 1, so the last flips
// the top bit. OpenCL may hold blocks back until others end, so a block gives up where the rest do not come.
inline void grid_barrier(__global uint* arrived, uint* sense, int blocks, int waiter) {
    device_barrier();
    if (threadIdx_x == waiter) {
        const uint add = blockIdx_x == 0 ? 0x80000000u - (uint)(blocks - 1) : 1u;
        device_fence();
        atomic_add(arrived, add);
        for (int looks = 1; (acquire_word(arrived) & 0x80000000u) == *sense; ++looks) {
            if (looks % LOOKS == 0 && (looks == MOST_LOOKS || acquire_word(arrived + GAVE_UP) != 0)) {
                atomic_or(arrived + GAVE_UP, 1u);
                break;
            }
        }
        *sense ^= 0x80000000u;
    }
    device_barrier();
}

// 16-byte loads of each matrix a thread of the warming blocks keeps in flight.
#define WARM_LOADS 14

// Blocks from `first_block` on: load the `n` regions of `quads[r]` 16-byte quads in turn, where their threads have each
// whole in flight at once: fewer blocks would end after the work and hold it up. `sink` keeps the loads.
inline void warm_l2(__global const uint4* const* regions, const size_t* quads, int n, int first_block,
                    __global uint* sink) {
    const uint CHOSEN = 0x9e3779b9u;
    const size_t loaders = (size_t)(gridDim_x - first_block) * blockDim_x;
    const size_t first = (size_t)(blockIdx_x - first_block) * blockDim_x + threadIdx_x;
    for (int r = 0; r < n; ++r) {
        if (quads[r] > WARM_LOADS * loaders) {
            return;
        }
    }
    uint seen = 0, got[WARM_LOADS];
    for (int k = 0; k < WARM_LOADS; ++k) {
        got[k] = 0;
    }
    for (int r = 0; r < n; ++r) {
        for (int k = 0; k < WARM_LOADS; ++k) {
            const size_t i = first + k * loaders;
            seen ^= got[k];
            // The test of the data holds the load back until that data arrives.
            got[k] = i < quads[r] && (r == 0 || seen != CHOSEN) ? regions[r][i].x : 0u;
        }
    }
    for (int k = 0; k < WARM_LOADS; ++k) {
        seen ^= got[k];
    }
    if (seen == CHOSEN) {
        *sink = seen;
    }
}

// Values of its row a warp of `persist_norm_sums` loads at most: those of streams of 2560.
#define PERSIST_NORM_LOADS 10

// Warp t of block 8c + w, for each stream c of each token t: the sum of squares warp w of `norm_rows` adds, into
// `sums[8 (copies t + c) + w]`.
inline void persist_norm_sums(__global const float* restrict streams, __global float* sums, int dim, int copies,
                              int tokens) {
    const int b = blockIdx_x, t = threadIdx_x / 32, lane = LANE, at = 32 * (b % NORM_WARPS) + lane;
    if (t >= tokens || b >= NORM_WARPS * copies) {
        return;
    }
    __global const float* from = streams + (size_t)(t * copies + b / NORM_WARPS) * dim;
    float values[PERSIST_NORM_LOADS];
    for (int k = 0; k < PERSIST_NORM_LOADS; ++k) {
        const int j = at + k * 32 * NORM_WARPS;
        values[k] = j < dim ? from[j] : 0.0f;
    }
    float squares = 0.0f;
    for (int k = 0; k < PERSIST_NORM_LOADS; ++k) {
        if (at + k * 32 * NORM_WARPS < dim) {
            squares = fma(values[k], values[k], squares);
        }
    }
    squares = warp_sum(squares);
    if (lane == 0) {
        sums[NORM_WARPS * copies * t + b] = squares;
    }
}

// The sums of 32 gates a block keeps in `persist_mix`: a copy's whole, or each of their steps.
#define UP_WHOLE(RANK) ((((RANK) / 64) & ((RANK) / 64 - 1)) == 0)
#define UP_SUMS(COPIES, RANK) (UP_WHOLE(RANK) ? (COPIES) : PERSIST_WARPS(COPIES, RANK))

// The local memory of `persist_down` and `persist_mix` for a shape of streams: rows of a warp's 32 lanes where a warp
// or a copy has some.
#define PERSIST_ONE(COPIES, DIM, RANK)                                                                             \
    struct PersistOne_##COPIES##_##DIM##_##RANK {                                                                  \
        int4 staged[COPIES * DIM / 16];                                                                            \
        float4 x_scales[COPIES * DIM / 128];                                                                       \
        float4 steps_of[PERSIST_WARPS(COPIES, RANK) * 32];                                                         \
        int4 low[INT8_ROW_BYTES(RANK) / 16];                                                                       \
        float sums[UP_SUMS(COPIES, RANK) * 32];                                                                    \
        float normed[COPIES * 32];                                                                                 \
    };

// The same of `persist_down_few` and `persist_mix_few`, each token's of a pair after the other's; the mix's sums take
// the memory of `d_of`, which the down projection is done with.
#define PERSIST_FEW(COPIES, DIM, RANK)                                                                             \
    struct PersistFew_##COPIES##_##DIM##_##RANK {                                                                  \
        int4 staged[PERSIST_PAIR * (COPIES * DIM / 16)];                                                           \
        float4 x_scales[PERSIST_PAIR * (COPIES * DIM / 128)];                                                      \
        float2 scaled_of[PERSIST_PAIR * PERSIST_WARPS(COPIES, RANK) * 32];                                         \
        float2 d_of[PERSIST_WARPS(COPIES, RANK) * 32];                                                             \
        int4 low[PERSIST_PAIR * (INT8_ROW_BYTES(RANK) / 16)];                                                      \
        float normed[PERSIST_TOKENS * COPIES * 32];                                                                \
    };

PERSIST_ONE(4, 2048, 256)
PERSIST_ONE(4, 2560, 320)
PERSIST_FEW(4, 2048, 256)
PERSIST_FEW(4, 2560, 320)

// The row of a block's copies' columns, 32 a copy, that a thread of `persist_mix` works on, `steps` times 64 columns of
// the bottleneck long, and its first column: a row's steps in neighbouring lanes where a warp holds whole rows, else a
// step a warp with a row a lane.
inline int up_row(int steps, int warp, int lane) {
    return (steps & (steps - 1)) == 0 ? warp * (32 / steps) + lane / steps : warp / steps * 32 + lane;
}
inline int up_col(int steps, int warp, int lane) {
    return 64 * ((steps & (steps - 1)) == 0 ? lane % steps : warp % steps);
}

// Keeps `sum`, the thread's step of its row, for `gate_of`.
inline void keep_step(__local float* sums, int steps, int warp, int lane, float sum) {
    if ((steps & (steps - 1)) == 0) {
        sum = row_sum(sum, steps);
        if (lane % steps == 0) {
            sums[up_row(steps, warp, lane)] = sum;
        }
    } else {
        sums[32 * warp + lane] = sum;
    }
}

// The gate of column `lane` of `copy`, before its sigmoid.
inline float gate_of(__local const float* sums, int steps, int copy, int lane) {
    if ((steps & (steps - 1)) == 0) {
        return sums[32 * copy + lane];
    }
    float sum = 0.0f;
    for (int step = 0; step < steps; ++step) {
        sum += sums[32 * (copy * steps + step) + lane];
    }
    return sum;
}

// The block's rows of the down projection, a warp's step of DOWN_STEP columns each, as `single_product` sums them:
// the int8 row `x_row` staged in local memory, the rows' weights loading behind it, and each row's steps summed in
// order.
inline void persist_down(__global const Block_q8_0* restrict down, __global const uchar* x_row,
                         __global float* projected, int warps, int width, int down_rows, __local int4* staged,
                         __local float4* scales, __local float4* steps_of) {
    const int b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE, steps = width / DOWN_STEP;
    const int row = warps / steps * b + warp / steps, step = warp % steps;
    const int col = 64 * lane + DOWN_STEP * step, chunks = width / 16 + width / 128;
    const bool works = warp < warps && row < down_rows;
    // Each block starts at its own chunk of the row, spreading the blocks' first reads over the caches.
    int4 got[2];
    int at[2];
    for (int i = 0; i < 2; ++i) {
        const int slot = threadIdx_x + i * 32 * warps;
        at[i] = slot < chunks ? (slot + 37 * b) % chunks : -1;
        if (at[i] >= 0) {
            got[i] = ldcg_i4((__global const int4*)x_row + at[i]);
        }
    }
    Words_q8_0 w;
    if (works) {
        load_q8_0(down + (size_t)row * (width / 32), col, w);
    }
    for (int i = 0; i < 2; ++i) {
        if (at[i] >= width / 16) {
            ((__local int4*)scales)[at[i] - width / 16] = got[i];
        } else if (at[i] >= 0) {
            staged[at[i] ^ ((at[i] >> 3) & 3)] = got[i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __local const float* x_scales = (__local const float*)scales;
    if (works) {
        int levels[16], q[16];
        float d[2], m[2];
        token_levels(0, staged, true, col, levels);
        unpack_q8_0(w, col, q, d, m);
        int dots[2] = {0, 0};
        for (int h = 0; h < 2; ++h) {
            for (int k = 0; k < 8; ++k) {
                dots[h] = dp4a(q[8 * h + k], levels[8 * h + k], dots[h]);
            }
        }
        const float xs0 = x_scales[col / 32], xs1 = x_scales[col / 32 + 1];
        steps_of[32 * warp + lane] = (float4)((float)dots[0] * xs0, d[0], (float)dots[1] * xs1, d[1]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (works && step == 0) {
        float sum = 0.0f;
        for (int k = 0; k < steps; ++k) {
            const float4 p = steps_of[32 * (warp + k) + lane];
            sum = fma(p.x, p.y, sum);
            sum = fma(p.z, p.w, sum);
        }
        sum = row_sum(sum, 32);
        if (lane == 0) {
            projected[row] = sum;
        }
    }
}

// The mix of columns 32 * blockIdx.x on, as `hyper_read_up` gives it: hyper_low's int8 row of `projected`, each
// copy's gates of the columns through `up`, and the mean of the gated `normed` streams.
#define PERSIST_MIX(name, NAME)                                                                                    \
    inline void persist_mix_##name(__global const float* projected, __global const Block_##name* restrict up,      \
                                   __global float* restrict mixed, __global uchar* restrict rows, int dim,         \
                                   int copies, int rank, __local int4* low_row, __local float* sums,               \
                                   __local const float* normed) {                                                  \
        __local uchar* low = (__local uchar*)low_row;                                                              \
        const int warp = threadIdx_x / 32, lane = LANE, steps = rank / 64, first = 32 * blockIdx_x;                \
        const int at = up_row(steps, warp, lane), copy = at / 32, col = up_col(steps, warp, lane);                 \
        const bool works = warp < PERSIST_WARPS(copies, rank);                                                     \
        Words_##name w;                                                                                            \
        if (works) {                                                                                               \
            load_##name(up + (size_t)(copy * dim + first + at % 32) * (rank / NAME##_VALUES), col, w);             \
        }                                                                                                          \
        if (warp < rank / 32) {                                                                                    \
            round_group_local(silu(ldcg_f(projected + 32 * warp + lane) / copies), low, rank, warp, lane);         \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        if (works) {                                                                                               \
            int levels[16], q[16], dots[64 / NAME##_SCALE];                                                        \
            float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                      \
            token_levels_local(low, col, levels);                                                                  \
            unpack_##name(w, col, q, d, m);                                                                        \
            __local const float* scales = (__local const float*)(low + rank);                                      \
            decoded_dots(q, levels, NAME##_SCALE, dots);                                                           \
            const float sum = add_dots_local(dots, d, m, NAME##_SCALE, SUMMED(NAME), col, scales,                  \
                                             scales + rank / 32, 0.0f);                                            \
            keep_step(sums, steps, warp, lane, sum);                                                               \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        if (warp == 0) {                                                                                           \
            float total = 0.0f;                                                                                    \
            for (int c = 0; c < copies; ++c) {                                                                     \
                total += normed[32 * c + lane] * sigmoid(gate_of(sums, steps, c, lane));                           \
            }                                                                                                      \
            const float value = total / copies;                                                                    \
            mixed[first + lane] = value;                                                                           \
            if (rows != 0) {                                                                                       \
                round_group(value, rows, dim, blockIdx_x, lane);                                                   \
            }                                                                                                      \
        }                                                                                                          \
    }

PERSIST_MIX(q4_k, Q4_K)
PERSIST_MIX(q6_k, Q6_K)
PERSIST_MIX(q8_0, Q8_0)

// The block's rows of the down projection, as `persist_down` gives them, for each of `tokens` int8 rows of
// `x_row`, PERSIST_PAIR at a time, into its row of `projected`: the rows' weights load once and stay in registers.
inline void persist_down_few(__global const Block_q8_0* restrict down, __global const uchar* x_row,
                             __global float* projected, int warps, int width, int down_rows, int tokens,
                             __local int4* staged, __local float4* scales, __local float2* scaled_of,
                             __local float2* d_of) {
    const int b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE, steps = width / DOWN_STEP;
    const int row = warps / steps * b + warp / steps, step = warp % steps;
    const int col = 64 * lane + DOWN_STEP * step, chunks = width / 16 + width / 128;
    const bool works = warp < warps && row < down_rows;
    Words_q8_0 w;
    for (int first = 0; first < tokens; first += PERSIST_PAIR) {
        const int count = min(PERSIST_PAIR, tokens - first);
        // Each block starts at its own chunk of the row, spreading the blocks' first reads over the caches.
        int4 got[PERSIST_PAIR][2];
        int at[2];
        for (int i = 0; i < 2; ++i) {
            const int slot = threadIdx_x + i * 32 * warps;
            at[i] = slot < chunks ? (slot + 37 * b) % chunks : -1;
        }
        for (int p = 0; p < PERSIST_PAIR; ++p) {
            __global const uchar* token_row = x_row + (first + p) * int8_row_bytes(width);
            for (int i = 0; i < 2; ++i) {
                if (p < count && at[i] >= 0) {
                    got[p][i] = ldcg_i4((__global const int4*)token_row + at[i]);
                }
            }
        }
        if (works && first == 0) {
            load_q8_0(down + (size_t)row * (width / 32), col, w);
        }
        // The tokens before's steps are summed before these tokens' staging overwrites their inputs.
        if (first > 0) {
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int p = 0; p < PERSIST_PAIR; ++p) {
            for (int i = 0; i < 2; ++i) {
                if (p < count && at[i] >= width / 16) {
                    ((__local int4*)(scales + p * (width / 128)))[at[i] - width / 16] = got[p][i];
                } else if (p < count && at[i] >= 0) {
                    staged[p * (width / 16) + (at[i] ^ ((at[i] >> 3) & 3))] = got[p][i];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (works) {
            int q[16];
            float d[2], m[2];
            unpack_q8_0(w, col, q, d, m);
            d_of[32 * warp + lane] = (float2)(d[0], d[1]);
            for (int p = 0; p < PERSIST_PAIR; ++p) {
                if (p < count) {
                    int levels[16];
                    token_levels(0, staged + p * (width / 16), true, col, levels);
                    int dots[2] = {0, 0};
                    for (int h = 0; h < 2; ++h) {
                        for (int k = 0; k < 8; ++k) {
                            dots[h] = dp4a(q[8 * h + k], levels[8 * h + k], dots[h]);
                        }
                    }
                    __local const float* x_scales = (__local const float*)(scales + p * (width / 128));
                    const float xs0 = x_scales[col / 32], xs1 = x_scales[col / 32 + 1];
                    scaled_of[32 * (p * warps + warp) + lane] = (float2)((float)dots[0] * xs0, (float)dots[1] * xs1);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // A row's warp of step p sums token p, its steps in order.
        for (int p = step; works && p < count; p += steps) {
            float sum = 0.0f;
            for (int k = 0; k < steps; ++k) {
                const int of = 32 * (warp - step + k) + lane;
                const float2 x = scaled_of[p * warps * 32 + of], d = d_of[of];
                sum = fma(x.x, d.x, sum);
                sum = fma(x.y, d.y, sum);
            }
            sum = row_sum(sum, 32);
            if (lane == 0) {
                projected[(size_t)(first + p) * down_rows + row] = sum;
            }
        }
    }
}

// The mix of columns 32 * blockIdx.x on, as `persist_mix` gives it, for each of `tokens` tokens, PERSIST_PAIR at a
// time: its row of `projected`, `stride` floats a token, and its `normed` streams; the rows of `up` load once.
#define PERSIST_MIX_FEW(name, NAME)                                                                                \
    inline void persist_mix_few_##name(__global const float* projected, __global const Block_##name* restrict up,  \
                                       __global float* restrict mixed, __global uchar* restrict rows, int dim,     \
                                       int copies, int rank, int stride, int tokens, __local int4* low_rows,       \
                                       __local float* sums, __local const float* normed) {                         \
        const int warp = threadIdx_x / 32, lane = LANE, steps = rank / 64, first_col = 32 * blockIdx_x;            \
        const int warps = PERSIST_WARPS(copies, rank), groups = rank / 32, kept = 32 * UP_SUMS(copies, rank);      \
        const int at = up_row(steps, warp, lane), copy = at / 32, col = up_col(steps, warp, lane);                 \
        const bool works = warp < warps;                                                                           \
        Words_##name w;                                                                                            \
        if (works) {                                                                                               \
            load_##name(up + (size_t)(copy * dim + first_col + at % 32) * (rank / NAME##_VALUES), col, w);         \
        }                                                                                                          \
        for (int first = 0; first < tokens; first += PERSIST_PAIR) {                                               \
            const int count = min(PERSIST_PAIR, tokens - first);                                                   \
            /* Warp g rounds group g % groups of token g / groups. */                                              \
            for (int g = warp; works && g < count * groups; g += warps) {                                          \
                const int p = g / groups, group = g % groups;                                                      \
                __global const float* row = projected + (size_t)(first + p) * stride;                              \
                __local uchar* low = (__local uchar*)(low_rows + p * (INT8_ROW_BYTES(rank) / 16));                 \
                round_group_local(silu(ldcg_f(row + 32 * group + lane) / copies), low, rank, group, lane);         \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            if (works) {                                                                                           \
                int q[16];                                                                                         \
                float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                  \
                unpack_##name(w, col, q, d, m);                                                                    \
                for (int p = 0; p < PERSIST_PAIR; ++p) {                                                           \
                    if (p < count) {                                                                               \
                        __local const uchar* low =                                                                 \
                            (__local const uchar*)(low_rows + p * (INT8_ROW_BYTES(rank) / 16));                    \
                        int levels[16], dots[64 / NAME##_SCALE];                                                   \
                        token_levels_local(low, col, levels);                                                      \
                        __local const float* scales = (__local const float*)(low + rank);                          \
                        decoded_dots(q, levels, NAME##_SCALE, dots);                                               \
                        const float sum = add_dots_local(dots, d, m, NAME##_SCALE, SUMMED(NAME), col, scales,      \
                                                         scales + rank / 32, 0.0f);                                \
                        keep_step(sums + p * kept, steps, warp, lane, sum);                                        \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            if (warp < count) {                                                                                    \
                const int t = first + warp;                                                                        \
                float total = 0.0f;                                                                                \
                for (int c = 0; c < copies; ++c) {                                                                 \
                    total += normed[32 * (t * copies + c) + lane] *                                                \
                             sigmoid(gate_of(sums + warp * kept, steps, c, lane));                                 \
                }                                                                                                  \
                const float value = total / copies;                                                                \
                mixed[(size_t)t * dim + first_col + lane] = value;                                                 \
                if (rows != 0) {                                                                                   \
                    round_group(value, rows + t * int8_row_bytes(dim), dim, blockIdx_x, lane);                     \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

PERSIST_MIX_FEW(q4_k, Q4_K)
PERSIST_MIX_FEW(q6_k, Q6_K)
PERSIST_MIX_FEW(q8_0, Q8_0)

// Each of `tokens` tokens' hyper read through a q8_0 `down` and an `up` of type `NAME` in one launch, `COPIES`
// streams of `DIM` through a bottleneck of `RANK`, `MOST` tokens at most: the bits of norm_rows, the single-token
// product and hyper_read_up; spare blocks warm the caches. Where APART each token's injections, its products with the
// bf16 matrix `inject`'s row a copy, go to `injected`; `sums` then also holds DIM / 32 floats an injection behind the
// norms' sums. Returns the sense of its grid barriers.
#define HYPER_READ_PERSISTENT(function, name, NAME, COPIES, DIM, RANK, APART, MOST, Shared, DOWN, MIX)             \
    inline uint function(__global const float* restrict streams, __global const float* restrict weight,            \
                         __global const Block_q8_0* restrict down, __global const Block_##name* restrict up,       \
                         __global const ushort* restrict inject, __global float* projected,                        \
                         __global float* restrict mixed, __global uchar* restrict rows,                            \
                         __global float* restrict injected, __global uchar* x_row, __global float* sums,           \
                         __global uint* arrived, int down_rows, int blocks, float eps, int tokens,                 \
                         __local Shared* s) {                                                                      \
        const int WIDTH = COPIES * DIM, WARPS = PERSIST_WARPS(COPIES, RANK), WAITER = 32 * WARPS;                  \
        const int PARTS = DIM / 32, dim = DIM, copies = COPIES, rank = RANK;                                       \
        const int b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE;                                            \
        if (b >= blocks) {                                                                                         \
            __global const uint4* weights[2] = {(__global const uint4*)down, (__global const uint4*)up};           \
            const size_t quads[2] = {(size_t)down_rows * (WIDTH / 32) * sizeof(Block_q8_0) / 16,                   \
                                     (size_t)WIDTH * (RANK / NAME##_VALUES) * sizeof(Block_##name) / 16};          \
            warm_l2(weights, quads, 2, blocks, arrived + 1);                                                       \
            return 0;                                                                                              \
        }                                                                                                          \
        uint sense = threadIdx_x == WAITER ? barrier_sense(arrived) : 0u;                                          \
        const bool own = warp < COPIES && b < PARTS;                                                               \
        tokens = MOST == 1 ? 1 : tokens;                                                                           \
        /* Warp r's injection weights of the block's columns of each copy. */                                      \
        float values[MOST], scale = 0.0f, into[COPIES];                                                            \
        for (int t = 0; t < MOST; ++t) {                                                                           \
            values[t] = 0.0f;                                                                                      \
        }                                                                                                          \
        for (int c = 0; c < COPIES; ++c) {                                                                         \
            into[c] = own && APART ? from_bf16(inject[warp * WIDTH + c * DIM + 32 * b + lane]) : 0.0f;       \
        }                                                                                                          \
        if (own) {                                                                                                 \
            scale = weight[warp * DIM + 32 * b + lane];                                                            \
            for (int t = 0; t < MOST; ++t) {                                                                       \
                if (t < tokens) {                                                                                  \
                    values[t] = streams[t * WIDTH + warp * DIM + 32 * b + lane];                                   \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        persist_norm_sums(streams, sums, DIM, COPIES, tokens);                                                     \
        __global float* parts = sums + NORM_WARPS * COPIES * tokens;                                               \
        grid_barrier(arrived, &sense, blocks, WAITER);                                                             \
        if (own) {                                                                                                 \
            for (int t = 0; t < MOST; ++t) {                                                                       \
                if (t < tokens) {                                                                                  \
                    __global const float* own_sums = sums + NORM_WARPS * (COPIES * t + warp);                      \
                    const float part = lane < NORM_WARPS ? ldcg_f(own_sums + lane) : 0.0f;                         \
                    const float factor = rsqrt(warp_sum(part) / DIM + eps);                                        \
                    const float normed_value = values[t] * factor * scale;                                         \
                    s->normed[32 * (t * COPIES + warp) + lane] = normed_value;                                     \
                    round_group(normed_value, x_row + t * int8_row_bytes(WIDTH), WIDTH, warp * PARTS + b, lane);   \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        if (APART) {                                                                                               \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            for (int t = 0; own && t < tokens; ++t) {                                                              \
                float sum = 0.0f;                                                                                  \
                for (int c = 0; c < COPIES; ++c) {                                                                 \
                    sum = fma(into[c], s->normed[32 * (t * COPIES + c) + lane], sum);                              \
                }                                                                                                  \
                sum = warp_sum(sum);                                                                               \
                if (lane == 0) {                                                                                   \
                    parts[(t * COPIES + warp) * PARTS + b] = sum;                                                  \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        grid_barrier(arrived, &sense, blocks, WAITER);                                                             \
        DOWN;                                                                                                      \
        /* The waiting warp of a block an injection joins its parts. */                                            \
        if (APART && warp == WARPS && b < tokens * COPIES) {                                                       \
            float sum = 0.0f;                                                                                      \
            for (int part = lane; part < PARTS; part += 32) {                                                      \
                sum += ldcg_f(parts + b * PARTS + part);                                                           \
            }                                                                                                      \
            sum = warp_sum(sum);                                                                                   \
            if (lane == 0) {                                                                                       \
                injected[b] = sum;                                                                                 \
            }                                                                                                      \
        }                                                                                                          \
        grid_barrier(arrived, &sense, blocks, WAITER);                                                             \
        if (b < PARTS) {                                                                                           \
            MIX;                                                                                                   \
        }                                                                                                          \
        return sense;                                                                                              \
    }

// The reads of `COPIES` streams of `DIM` through a bottleneck of `RANK`, for a single token and for a few, with the
// suffix `apart` where the injections lie so.
#define PERSISTENT_READS(name, NAME, COPIES, DIM, RANK, APART, apart)                                              \
    HYPER_READ_PERSISTENT(read_one_##name##_##DIM##apart, name, NAME, COPIES, DIM, RANK, APART, 1,                 \
                          struct PersistOne_##COPIES##_##DIM##_##RANK,                                             \
                          persist_down(down, x_row, projected, WARPS, WIDTH, down_rows, s->staged, s->x_scales,    \
                                       s->steps_of),                                                               \
                          persist_mix_##name(projected, up, mixed, rows, dim, copies, rank, s->low, s->sums,       \
                                             s->normed))                                                           \
    HYPER_READ_PERSISTENT(read_few_##name##_##DIM##apart, name, NAME, COPIES, DIM, RANK, APART, PERSIST_TOKENS,    \
                          struct PersistFew_##COPIES##_##DIM##_##RANK,                                             \
                          persist_down_few(down, x_row, projected, WARPS, WIDTH, down_rows, tokens, s->staged,     \
                                           s->x_scales, s->scaled_of, s->d_of),                                    \
                          persist_mix_few_##name(projected, up, mixed, rows, dim, copies, rank, down_rows, tokens, \
                                                 s->low, (__local float*)s->d_of, s->normed))                      \
    PERSISTENT_READ(name, COPIES, DIM, RANK, apart, read_one_##name##_##DIM##apart,                                \
                    PersistOne_##COPIES##_##DIM##_##RANK)                                                          \
    PERSISTENT_READ(name, COPIES, DIM, RANK, apart##_few, read_few_##name##_##DIM##apart,                          \
                    PersistFew_##COPIES##_##DIM##_##RANK)

// The kernel of `read`, with its local memory. Its blocks' size has the compiler fit their registers.
#define PERSISTENT_READ(name, COPIES, DIM, RANK, suffix, read, Shared)                                             \
    KERNEL_OF(32 * PERSIST_WARPS(COPIES, RANK) + 32)                                                               \
    void hyper_read_persistent_##name##_##COPIES##_##DIM##_##RANK##suffix(                                         \
        __global const float* restrict streams, __global const float* restrict weight,                             \
        __global const Block_q8_0* restrict down, __global const Block_##name* restrict up,                        \
        __global const ushort* restrict inject, __global float* projected, __global float* restrict mixed,         \
        __global uchar* restrict rows, __global float* restrict injected, __global uchar* x_row,                   \
        __global float* sums, __global uint* arrived, int down_rows, int blocks, float eps, int tokens) {          \
        __local struct Shared shared;                                                                              \
        read(streams, weight, down, up, inject, projected, mixed, rows, injected, x_row, sums, arrived, down_rows, \
             blocks, eps, tokens, &shared);                                                                        \
    }

// Qwen4-35B-A3B's streams: 4 copies of 2048, through a bottleneck of 256.
PERSISTENT_READS(q4_k, Q4_K, 4, 2048, 256, false, )
PERSISTENT_READS(q6_k, Q6_K, 4, 2048, 256, false, )
PERSISTENT_READS(q8_0, Q8_0, 4, 2048, 256, false, )

// Qwen3.8-Flash-Next's: 4 copies of 2560, through a bottleneck of 320, their injections in `down` or apart.
PERSISTENT_READS(q8_0, Q8_0, 4, 2560, 320, false, )
PERSISTENT_READS(q8_0, Q8_0, 4, 2560, 320, true, _apart)

// Rows of the router a block of the routed read multiplies, a warp a row, and the threads of the block that
// routes.
#define ROUTE_ROWS 4
#define ROUTE_THREADS 256

// Qwen4-35B-A3B's routed read: a token's hyper_read_persistent of 4 streams of 2048 through 256, then its route
// over the rows of `router`, of float for f32 or ushort for bf16 and read by `value`: 256 experts of which it picks 8,
// the bits of matrix_f32 or matrix_bf16 and route.
#define HYPER_READ_ROUTED(name, NAME, router_name, Router, value)                                                  \
    KERNEL_OF(32 * PERSIST_WARPS(4, 256) + 32) void hyper_read_routed_##name##_4_2048_256_256_8_##router_name(     \
        __global const float* restrict streams, __global const float* restrict weight,                             \
        __global const Block_q8_0* restrict down, __global const Block_##name* restrict up,                        \
        __global float* projected, __global float* restrict mixed, __global uchar* restrict rows,                  \
        __global uchar* x_row, __global float* sums, __global uint* arrived,                                       \
        __global const Router* restrict router, __global const float* restrict bias, __global float* logits,       \
        __global uint* ids, __global float* weights, int down_rows, int blocks, float eps) {                       \
        const int DIM = 2048, EXPERTS = 256, USED = 8, ROUTERS = EXPERTS / ROUTE_ROWS;                             \
        const int WAITER = 32 * PERSIST_WARPS(4, 256);                                                             \
        __local struct PersistOne_4_2048_256 shared;                                                               \
        __local float x[2048];                                                                                     \
        __local struct RouteShared route;                                                                          \
        __local bool last;                                                                                         \
        const int b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE;                                            \
        /* The spare blocks warm the router after the read's weights; the read then finds no spare block. */       \
        if (b >= blocks) {                                                                                         \
            __global const uint4* regions[3] = {(__global const uint4*)down, (__global const uint4*)up,            \
                                                (__global const uint4*)router};                                    \
            const size_t quads[3] = {(size_t)down_rows * (4 * DIM / 32) * sizeof(Block_q8_0) / 16,                 \
                                     (size_t)(4 * DIM) * (256 / NAME##_VALUES) * sizeof(Block_##name) / 16,        \
                                     (size_t)EXPERTS * DIM * sizeof(Router) / 16};                                 \
            warm_l2(regions, quads, 3, blocks, arrived + 1);                                                       \
            return;                                                                                                \
        }                                                                                                          \
        uint sense = read_one_##name##_2048(streams, weight, down, up, 0, projected, mixed, rows, 0, x_row, sums,  \
                                            arrived, down_rows, blocks, eps, 1, &shared);                          \
        if (b >= ROUTERS) {                                                                                        \
            return;                                                                                                \
        }                                                                                                          \
        /* Warp w < ROUTE_ROWS of block b loads router row ROUTE_ROWS b + w while the blocks wait for the mix. */  \
        const bool routes = warp < ROUTE_ROWS;                                                                     \
        __global const Router* row = router + (size_t)(ROUTE_ROWS * b + warp) * DIM;                               \
        float w[2048 / 32];                                                                                        \
        for (int k = 0; k < DIM / 32; ++k) {                                                                       \
            w[k] = routes ? value(row[lane + 32 * k]) : 0.0f;                                                      \
        }                                                                                                          \
        grid_barrier(arrived, &sense, ROUTERS, WAITER);                                                            \
        /* The mix, staged once a block, each block starting at its own place to spread loads over the caches. */  \
        for (int i = threadIdx_x; i < DIM / 4; i += WAITER + 32) {                                                 \
            const int at = (i + 37 * b) % (DIM / 4);                                                               \
            vstore4(ldcg_f4((__global const float4*)mixed + at), at, x);                                           \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        if (routes) {                                                                                              \
            /* A lane sums its columns in order, as the matrix kernels sum a single token. */                      \
            float sum = 0.0f;                                                                                      \
            for (int k = 0; k < DIM / 32; ++k) {                                                                   \
                sum = fma(w[k], x[lane + 32 * k], sum);                                                            \
            }                                                                                                      \
            sum = warp_sum(sum);                                                                                   \
            if (lane == 0) {                                                                                       \
                /* Finite even where the read gave up, so that the picks are experts. */                           \
                logits[ROUTE_ROWS * b + warp] = fmin(fmax(sum, -FLT_MAX), FLT_MAX);                                \
            }                                                                                                      \
        }                                                                                                          \
        /* The block's logits, then its ticket: the last block sees every block's logits and resets the count. */  \
        device_barrier();                                                                                          \
        if (threadIdx_x == WAITER) {                                                                               \
            device_fence();                                                                                        \
            const uint before = atomic_add(arrived + 2, 1u);                                                       \
            device_fence();                                                                                        \
            last = before == ROUTERS - 1;                                                                          \
            if (last) {                                                                                            \
                arrived[2] = 0;                                                                                    \
            }                                                                                                      \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        if (last) {                                                                                                \
            route_token(logits, bias, ids, weights, EXPERTS, USED, 1, 1.0f, 1, ROUTE_THREADS, &route);             \
        }                                                                                                          \
    }

HYPER_READ_ROUTED(q4_k, Q4_K, f32, float, (float))
HYPER_READ_ROUTED(q4_k, Q4_K, bf16, ushort, from_bf16)
HYPER_READ_ROUTED(q6_k, Q6_K, f32, float, (float))
HYPER_READ_ROUTED(q6_k, Q6_K, bf16, ushort, from_bf16)
HYPER_READ_ROUTED(q8_0, Q8_0, f32, float, (float))
HYPER_READ_ROUTED(q8_0, Q8_0, bf16, ushort, from_bf16)

// Block `blockIdx.x` of `NAME_ROWS` warps, `single_lanes` lanes a row: a single token's products of the rows of
// `w` with its int8 row `x`, as single_products gives them, each added to the token's `copies` streams as
// hyper_write adds a block's output, weighted by 2 sigmoid of the stream's injection, from `rank` on in
// `projected`, over `copies`.
#define HYPER_WRITE_OUT(name, NAME)                                                                                \
    KERNEL void hyper_write_out_##name(__global float* restrict streams, __global const Block_##name* w,           \
                                       __global const uchar* x, __global const float* restrict projected,          \
                                       int rows, int cols, int copies, int rank) {                                 \
        __local int4 staged[1];                                                                                    \
        const int lanes = single_lanes(cols);                                                                      \
        const int first = (blockIdx_x * NAME##_ROWS + threadIdx_x / 32) * (32 / lanes) + threadIdx_x % 32 / lanes; \
        const bool writes = threadIdx_x % lanes == 0 && first < rows;                                              \
        /* The row's streams and injections load while the product sums; their weights follow it. */              \
        float before[MOST_COPIES], injections[MOST_COPIES];                                                        \
        for (int copy = 0; copy < MOST_COPIES; ++copy) {                                                           \
            const bool here = writes && copy < copies;                                                             \
            before[copy] = here ? streams[(size_t)copy * rows + first] : 0.0f;                                     \
            injections[copy] = here ? projected[rank + copy] : 0.0f;                                               \
        }                                                                                                          \
        int row;                                                                                                   \
        const float sum = single_product_##name(w, x, rows, cols, blockIdx_x, &row, staged);                       \
        if (writes) {                                                                                              \
            for (int copy = 0; copy < MOST_COPIES; ++copy) {                                                       \
                if (copy < copies) {                                                                               \
                    const float weight = 2.0f * sigmoid(injections[copy] / copies);                                \
                    streams[(size_t)copy * rows + row] = before[copy] + sum * weight;                              \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

HYPER_WRITE_OUT(q4_k, Q4_K)
HYPER_WRITE_OUT(q5_k, Q5_K)
HYPER_WRITE_OUT(q6_k, Q6_K)
HYPER_WRITE_OUT(q8_0, Q8_0)

// The write of a hyper-connection: adds a block's output `out`, `dim` a token, to each of the token's `copies`
// streams, weighted by 2 sigmoid of the stream's injection over `copies`; the injections are the `copies` values
// from `rank` on in each row of `projected`, `stride` floats a row. A thread a value of a stream.
KERNEL void hyper_write(__global float* restrict streams, __global const float* restrict out,
                        __global const float* restrict projected, int dim, int copies, int stride, int rank,
                        int tokens) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < (size_t)tokens * copies * dim) {
        const size_t token = i / ((size_t)copies * dim);
        const int copy = (int)(i / dim % copies);
        const float weight = 2.0f * sigmoid(projected[token * stride + rank + copy] / copies);
        streams[i] += out[token * dim + i % dim] * weight;
    }
}

// Values of each sum a thread of `hyper_write_parts` loads before it sums them.
#define PARTS_LOADS 8

// The write of a hyper-connection of token `blockIdx.y`'s MoE output from its parts, summed as add_gated and
// add_picks sum them: the shared expert's `shared` gated by the sigmoid of `x` dot `gate`, then each of the
// token's `count` rows of `picked` in order; added to the token's `copies` streams as hyper_write adds. Blocks of
// 256 threads, a thread a value of a stream, each block gating as add_gated's block does.
KERNEL void hyper_write_parts(__global float* restrict streams, __global const float* restrict shared,
                              __global const float* restrict x, __global const float* restrict gate,
                              __global const float* restrict picked, int count,
                              __global const float* restrict projected, int dim, int copies, int rank) {
    __local float partial[32];
    const size_t token = blockIdx_y;
    streams += token * copies * dim;
    shared += token * dim;
    x += token * dim;
    picked += token * count * dim;
    projected += token * (rank + copies);
    const int i = blockIdx_x * blockDim_x + threadIdx_x;
    const bool here = i < copies * dim;
    const int j = i % dim, copy = i / dim;
    // Every load the sums take, up to PARTS_LOADS a sum, goes out before the first sum waits on one.
    float xs[PARTS_LOADS], gates[PARTS_LOADS], picks[PARTS_LOADS];
    for (int k = 0; k < PARTS_LOADS; ++k) {
        const int at = threadIdx_x + k * blockDim_x;
        xs[k] = at < dim ? x[at] : 0.0f;
        gates[k] = at < dim ? gate[at] : 0.0f;
        picks[k] = here && k < count ? picked[(size_t)k * dim + j] : 0.0f;
    }
    const float own = here ? shared[j] : 0.0f;
    const float injection = here ? projected[rank + copy] : 0.0f;
    const float before = here ? streams[i] : 0.0f;
    float dot = 0.0f;
    for (int k = 0; k < PARTS_LOADS; ++k) {
        if (threadIdx_x + k * blockDim_x < dim) {
            dot = fma(xs[k], gates[k], dot);
        }
    }
    for (int at = threadIdx_x + PARTS_LOADS * blockDim_x; at < dim; at += blockDim_x) {
        dot = fma(x[at], gate[at], dot);
    }
    const float gated = sigmoid(block_sum(dot, partial));
    if (here) {
        float out = 0.0f;
        out = fma(gated, own, out);
        for (int k = 0; k < PARTS_LOADS; ++k) {
            if (k < count) {
                out = fadd_rn(out, picks[k]);
            }
        }
        for (int k = PARTS_LOADS; k < count; ++k) {
            out = fadd_rn(out, picked[(size_t)k * dim + j]);
        }
        const float weight = 2.0f * sigmoid(injection / copies);
        streams[i] = before + out * weight;
    }
}

// Where a head's values come from: `head_dim` floats from `floats`, or with `halves` the mean of `ratio` rows of
// f16, `head_dim` apart.
typedef struct {
    __global const float* floats;
    __global const ushort* halves;
    int ratio, head_dim;
} HeadIn;

inline float head_in(HeadIn in, int d) {
    if (in.halves == 0) {
        return in.floats[d];
    }
    float sum = 0.0f;
    for (int r = 0; r < in.ratio; ++r) {
        sum += from_f16(in.halves[r * in.head_dim + d]);
    }
    return sum * (1.0f / in.ratio);
}

// A warp: writes the head of `head_dim` values `in` gives to `out`, f16 where `is_half`, scaled to a root mean
// square of one and by `weight` unless it is null, its first `rope_dim` values turned by `position` as halves
// `rope_dim / 2` apart.
inline void prepare_head(HeadIn in, Written out, __global const float* weight, int head_dim, int rope_dim, float base,
                         float position, float eps) {
    const int lane = LANE, each = head_dim / 32;
    float scale = 1.0f;
    if (weight != 0) {
        float squares = 0.0f;
        for (int k = 0; k < each; ++k) {
            const float v = head_in(in, lane + 32 * k);
            squares += v * v;
        }
        scale = rsqrt(warp_sum(squares) / head_dim + eps);
    }
    const int side = rope_dim / 2;
    for (int d = lane; d < head_dim; d += 32) {
        float v;
        if (d < rope_dim) {
            const int pair = d % side;
            const float theta = position * pow(base, -2.0f * pair / rope_dim);
            float cos_;
            const float sin_ = sincos(theta, &cos_);
            const float a = head_in(in, pair) * scale * (weight != 0 ? weight[pair] : 1.0f);
            const float b = head_in(in, pair + side) * scale * (weight != 0 ? weight[pair + side] : 1.0f);
            v = d < side ? a * cos_ - b * sin_ : a * sin_ + b * cos_;
        } else {
            v = head_in(in, d) * scale * (weight != 0 ? weight[d] : 1.0f);
        }
        put(out, d, v);
    }
}

// Block (token), a warp a head: copies each of the token's `heads` heads of `head_dim` values from `from`, a head
// every `from_stride` floats from `from_offset` on and a token every `from_heads` of those, into `to` from row
// `first_row + token` on, prepared as prepare_head says for the position `start + token`.
inline void prepare_heads_into(__global const float* restrict from, int from_stride, int from_offset, int from_heads,
                               __global const float* restrict weight, Written to, int heads, int head_dim,
                               int rope_dim, float base, int first_row, int start, float eps) {
    const int token = blockIdx_x, warp = threadIdx_x / 32;
    const size_t width = to.is_half ? 2 : 4;
    for (int head = warp; head < heads; head += blockDim_x / 32) {
        const HeadIn in = {from + (size_t)token * from_heads * from_stride + head * from_stride + from_offset, 0, 1,
                           head_dim};
        const Written out = {to.at + ((size_t)(first_row + token) * heads + head) * head_dim * width, to.is_half};
        prepare_head(in, out, weight, head_dim, rope_dim, base, (float)(start + token), eps);
    }
}

KERNEL void prepare_heads(__global const float* restrict from, int from_stride, int from_offset, int from_heads,
                          __global const float* restrict weight, __global ushort* restrict to, int heads,
                          int head_dim, int rope_dim, float base, int first_row, int start, float eps) {
    const Written out = {(ulong)to, 1};
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, out, heads, head_dim, rope_dim, base,
                       first_row, start, eps);
}

KERNEL void prepare_heads_f32(__global const float* restrict from, int from_stride, int from_offset, int from_heads,
                              __global const float* restrict weight, __global float* restrict to, int heads,
                              int head_dim, int rope_dim, float base, int first_row, int start, float eps) {
    const Written out = {(ulong)to, 0};
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, out, heads, head_dim, rope_dim, base,
                       first_row, start, eps);
}

// Block (block of keys), a warp: the pooled index key of block `first + blockIdx.x` into its row of `out`: the
// mean of its `ratio` rows of `head_dim` f16 in `raw`, which starts with block `first`, prepared as prepare_head
// says for the block's first position.
KERNEL void pool_blocks(__global const ushort* restrict raw, __global const float* restrict weight,
                        __global float* restrict out, int head_dim, int ratio, int first, int rope_dim, float base,
                        float eps) {
    const int block = first + blockIdx_x;
    const HeadIn in = {0, raw + (size_t)blockIdx_x * ratio * head_dim, ratio, head_dim};
    const Written to = {(ulong)(out + (size_t)block * head_dim), 0};
    prepare_head(in, to, weight, head_dim, rope_dim, base, (float)(block * ratio), eps);
}

// The width of the heads attend_groups takes, and a block's keys a tile, warps and queries.
#define GROUP_DIM 256
#define GROUP_KEYS 32
#define GROUP_WARPS 4
#define GROUP_QUERIES (16 * GROUP_WARPS)

// Rows a bit of a mask stands for, as a byte covers a tile of GROUP_KEYS rows, and the tokens whose bytes are read
// at once.
#define MASK_BLOCK (GROUP_KEYS / 8)
#define MASK_TOKENS 8

// Block (slot of `stride`), a thread a tile of GROUP_KEYS rows: the token's byte of each tile of its mask, a byte a
// tile and token, `stride` tokens a tile; a bit stands for MASK_BLOCK rows, set where they are of a block of
// `bits_per * MASK_BLOCK` rows that the token picks, its `counts[token]` picks in key order, or does not see whole
// yet. A slot past the tokens takes the last token's.
KERNEL void pick_mask(__global const uint* restrict picks, __global const int* restrict counts, int k,
                      __global uchar* restrict mask, int stride, int tiles, int tokens, int start, int bits_per) {
    const int PER = GROUP_KEYS / MASK_BLOCK;
    const int token = min(blockIdx_x, tokens - 1), count = counts[token];
    __global const uint* row = picks + (size_t)token * k;
    const int open = (start + token + 1) / (MASK_BLOCK * bits_per) * bits_per;
    for (int tile = threadIdx_x; tile < tiles; tile += blockDim_x) {
        const int first = tile * PER;
        int lo = 0, hi = count;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if ((int)(row[mid] + 1) * bits_per <= first) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        uint bits = 0;
        for (int i = lo; i < count && (int)row[i] * bits_per < first + PER; ++i) {
            const int from = row[i] * bits_per;
            for (int b = max(first, from); b < min(first + PER, from + bits_per); ++b) {
                bits |= 1u << (b - first);
            }
        }
        for (int b = max(first, open); b < first + PER; ++b) {
            bits |= 1u << (b - first);
        }
        mask[(size_t)tile * stride + blockIdx_x] = (uchar)bits;
    }
}

// Block (GROUP_QUERIES queries, key head, split) of 4 warps, the last tokens first: attention in f32 from f16
// queries, keys and values, the weights rounded to f16 before they take the values. A key head's queries are those
// of its `heads / kv_heads` query heads, token by token, so a block may start and end between two of a token. Each
// query head of the key head attends over the rows from `split * part` on up to its token's own, `start + token`,
// those of the blocks its bits of `mask` set where there is one (as pick_mask lays it out, `mask_stride` tokens a
// tile), scaled by `scale`; tiles no token of the block picks are passed over. Where `blocks` is given, a single
// token's rows are numbered in the order it attends over them: those of its `block_count` blocks of `block_rows`
// rows in `blocks`, then its own from row `own` on. Unsplit, the output, gated by the sigmoid of its gate (a head
// every `gate_stride` floats from `gate_offset` on in `gates`), goes to its head of `out`; split, the block leaves
// each head's running maximum (in base 2), sum and output in its slot of `parts` for merge_groups. Two neighbouring
// threads take a query, each half its dims.
KERNEL_HOLDING void attend_groups(__global const ushort* queries, __global const ushort* keys,
                                  __global const ushort* values, __global const float* gates, int gate_stride,
                                  int gate_offset, Written out, int heads, int kv_heads, int tokens, int start,
                                  float scale, __global float* parts, int part, __global const uchar* mask,
                                  int mask_stride, __global const uint* blocks, int block_count, int block_rows,
                                  int own) {
#define D GROUP_DIM
#define T GROUP_KEYS
#define HALF_D (GROUP_DIM / 2)
    // Aligned for the wide loads that the compilers make of a row's words.
    __local ushort ks[T][D] __attribute__((aligned(16))), vs[T][D] __attribute__((aligned(16)));
    const int tid = threadIdx_x, side = tid % 2;
    // The query heads that share the key head, the block's first query, and the tokens of its first and its last.
    const int group = heads / kv_heads, kv = blockIdx_y, query = (gridDim_x - 1 - blockIdx_x) * GROUP_QUERIES;
    const int t0 = query / group, last = min((query + GROUP_QUERIES - 1) / group, tokens - 1);
    const int begin = blockIdx_z * part, end = min(begin + part, start + last + 1);
    if (begin >= end) {
        return;
    }
    // The query's token and head; one past the tokens sees the keys of the last.
    const int row = query + tid / 2, t = row / group, head = kv * group + row % group, seen_t = min(t, last);
    const int limit = min(start + seen_t, end - 1);
    uint q[HALF_D / 2];
    {
        __global const uint* from =
            (__global const uint*)(queries + ((size_t)min(t, tokens - 1) * heads + head) * D + side * HALF_D);
        #pragma unroll
        for (int i = 0; i < HALF_D / 2; ++i) {
            q[i] = t < tokens ? from[i] : 0u;
        }
    }
    const float factor = scale * 1.4426950408889634f;
    float o[HALF_D], most = -INFINITY, sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < HALF_D; ++i) {
        o[i] = 0.0f;
    }
    for (int first = begin; first < end; first += T) {
        uint row_bits = 0xffu;
        if (mask != 0) {
            // The tile's bytes of the mask, a token's at its number.
            __global const uchar* bytes = mask + (size_t)(first / T) * mask_stride;
            ulong picked = 0;
            for (int from = t0 / MASK_TOKENS * MASK_TOKENS; from <= last; from += MASK_TOKENS) {
                const ulong of_block =
                    (~0ul << 8 * max(t0 - from, 0)) & (~0ul >> 8 * max(from + MASK_TOKENS - 1 - last, 0));
                picked |= *(__global const ulong*)(bytes + from) & of_block;
            }
            if (picked == 0) {
                continue;
            }
            row_bits = bytes[seen_t];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = tid; i < T * D / 2; i += 32 * GROUP_WARPS) {
            const int k = i / (D / 2), c = i % (D / 2), key_row = first + k;
            int at = key_row;
            if (blocks != 0) {
                const int gathered = block_rows * block_count;
                const int block = key_row / block_rows;
                at = key_row < gathered ? block_rows * ((int)blocks[block] - block) + key_row
                                        : own + key_row - gathered;
            }
            const bool in = key_row < end;
            const size_t from = ((size_t)(in ? at : 0) * kv_heads + kv) * D / 2 + c;
            ((__local uint*)ks[k])[c] = in ? ((__global const uint*)keys)[from] : 0u;
            ((__local uint*)vs[k])[c] = in ? ((__global const uint*)values)[from] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float s[T];
        float top = most;
        for (int k = 0; k < T; ++k) {
            __local const uint* key = (__local const uint*)ks[k] + side * HALF_D / 2;
            float partial = 0.0f;
            #pragma unroll
            for (int i = 0; i < HALF_D / 2; ++i) {
                const uint a = q[i], b = key[i];
                partial = fma(from_f16((ushort)a), from_f16((ushort)b), partial);
                partial = fma(from_f16((ushort)(a >> 16)), from_f16((ushort)(b >> 16)), partial);
            }
            const float whole = partial + shfl_xor_f(partial, 1);
            const int key_row = first + k;
            const bool seen = key_row <= limit && (row_bits >> ((key_row % T) / MASK_BLOCK) & 1u) != 0;
            s[k] = seen ? whole * factor : -INFINITY;
            top = fmax(top, s[k]);
        }
        // A row that has seen no key yet keeps nothing.
        const float base = top == -INFINITY ? 0.0f : top;
        const float fade = exp2(most - base);
        most = top;
        float added = 0.0f;
        #pragma unroll
        for (int i = 0; i < HALF_D; ++i) {
            o[i] *= fade;
        }
        for (int k = 0; k < T; ++k) {
            const float e = exp2(s[k] - base);
            added += e;
            const float weight = from_f16(f2h(e));
            __local const ushort* value = vs[k] + side * HALF_D;
            #pragma unroll
            for (int i = 0; i < HALF_D; ++i) {
                o[i] = fma(weight, from_f16(value[i]), o[i]);
            }
        }
        sum = sum * fade + added;
    }
    if (t >= tokens) {
        return;
    }
    if (parts == 0) {
        const float inverse = 1.0f / sum;
        __global const float* gate = gates + (size_t)t * heads * gate_stride + head * gate_stride + gate_offset;
        const size_t to = ((size_t)t * heads + head) * D + side * HALF_D;
        #pragma unroll
        for (int i = 0; i < HALF_D; i += 2) {
            const float2 gd = vload2(0, gate + side * HALF_D + i);
            put_pair(out, to + i, o[i] * inverse * sigmoid(gd.x), o[i + 1] * inverse * sigmoid(gd.y));
        }
    } else {
        __global float* slot = parts + (((size_t)t * heads + head) * gridDim_z + blockIdx_z) * (D + 2);
        if (side == 0) {
            slot[0] = most;
            slot[1] = sum;
        }
        #pragma unroll
        for (int i = 0; i < HALF_D; ++i) {
            slot[2 + side * HALF_D + i] = o[i];
        }
    }
#undef D
#undef T
#undef HALF_D
}

// Block (token, head), a thread a dim: merges the parts attend_groups left of the head, `splits` slots of up to
// `part` rows each, over the rows up to the token's own, `start + token`; the output, gated as attend_groups gates
// it, goes to its head of `out`.
KERNEL void merge_groups(__global const float* restrict parts, __global const float* restrict gates, int gate_stride,
                         int gate_offset, Written out, int heads, int splits, int part, int start) {
    const int SLOT = GROUP_DIM + 2;
    const int token = blockIdx_x, head = blockIdx_y, d = threadIdx_x;
    const int used = (start + token + part) / part;
    __global const float* slot = parts + ((size_t)token * heads + head) * splits * SLOT;
    float top = -INFINITY;
    for (int z = 0; z < used; z++) {
        top = fmax(top, slot[z * SLOT]);
    }
    float total = 0.0f, sum = 0.0f;
    for (int z = 0; z < used; z++) {
        const float weight = exp2(slot[z * SLOT] - top);
        total += weight * slot[z * SLOT + 1];
        sum += weight * slot[z * SLOT + 2 + d];
    }
    const float gate = gates[(size_t)token * heads * gate_stride + head * gate_stride + gate_offset + d];
    put(out, ((size_t)token * heads + head) * GROUP_DIM + d, sum / total * sigmoid(gate));
}

// Block (token): adds to the token's row of `out` its row of `shared`, `dim` floats, times the sigmoid of the
// token's row of `x` dotted with `weight`.
KERNEL void add_gated(__global float* restrict out, __global const float* restrict shared,
                      __global const float* restrict x, __global const float* restrict weight, int dim) {
    __local float partial[32];
    const size_t row = (size_t)blockIdx_x * dim;
    float dot = 0.0f;
    for (int j = threadIdx_x; j < dim; j += blockDim_x) {
        dot += x[row + j] * weight[j];
    }
    const float gate = sigmoid(block_sum(dot, partial));
    for (int j = threadIdx_x; j < dim; j += blockDim_x) {
        out[row + j] += gate * shared[row + j];
    }
}

// A thread a channel of a token: adds to `streams` the token's `gated` value and the silu of the causal convolution
// over its `normed` rows and those before, `dilation` rows apart; `history` holds the `taps - 1` times `dilation`
// rows before the chunk, oldest first, a row of `width` channels each, and `weights` channel c's taps from c * taps
// on.
KERNEL void ple_conv(__global float* restrict streams, __global const float* restrict gated,
                     __global const float* restrict normed, __global const float* restrict history,
                     __global const ushort* restrict weights, int width, int taps, int dilation, int tokens) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= (size_t)tokens * width) {
        return;
    }
    const int token = (int)(i / width), channel = (int)(i % width);
    const int held = (taps - 1) * dilation;
    float sum = 0.0f;
    for (int k = 0; k < taps; ++k) {
        const int row = token - (taps - 1 - k) * dilation;
        const float v =
            row >= 0 ? normed[(size_t)row * width + channel] : history[(size_t)(held + row) * width + channel];
        sum += from_f16(weights[channel * taps + k]) * v;
    }
    streams[i] += gated[i] + silu(sum);
}

// A thread a channel: moves the chunk's last rows of `normed` into `history`, which keeps its last `held` rows.
KERNEL void ple_history(__global float* restrict history, __global const float* restrict normed, int width, int held,
                        int tokens) {
    const int channel = blockIdx_x * blockDim_x + threadIdx_x;
    if (channel >= width) {
        return;
    }
    const int MOST_HELD = 16;
    float rows[16];
    for (int r = 0; r < MOST_HELD; ++r) {
        const int from = tokens + r;
        rows[r] = r >= held     ? 0.0f
                  : from < held ? history[(size_t)from * width + channel]
                                : normed[(size_t)(from - held) * width + channel];
    }
    for (int r = 0; r < MOST_HELD; ++r) {
        if (r < held) {
            history[(size_t)r * width + channel] = rows[r];
        }
    }
}

// Block (copy, token): the next-token layer's input, the token's embedding normed by `enorm` beside stream `copy`
// normed by its part of `hnorm`; its int8 row goes to `rows` unless null.
KERNEL void next_rows(__global const float* restrict embedded, __global const float* restrict streams,
                      __global const float* restrict enorm, __global const float* restrict hnorm,
                      __global float* restrict out, int dim, float eps, __global uchar* rows) {
    __local float partial[32];
    const size_t copy = blockIdx_x, token = blockIdx_y, row = token * gridDim_x + copy;
    __global const float* e = embedded + token * dim;
    __global const float* h = streams + row * dim;
    float e_squares = 0.0f, h_squares = 0.0f;
    for (int j = threadIdx_x; j < dim; j += blockDim_x) {
        e_squares += e[j] * e[j];
        h_squares += h[j] * h[j];
    }
    const float e_factor = rsqrt(block_sum(e_squares, partial) / dim + eps);
    const float h_factor = rsqrt(block_sum(h_squares, partial) / dim + eps);
    const int cols = 2 * dim;
    __global float* to = out + row * cols;
    __global uchar* int8_row = rows == 0 ? 0 : rows + row * int8_row_bytes(cols);
    for (int j = threadIdx_x; j < cols; j += blockDim_x) {
        const float value = j < dim ? e[j] * e_factor * enorm[j] : h[j - dim] * h_factor * hnorm[copy * dim + j - dim];
        to[j] = value;
        if (int8_row != 0) {
            round_group(value, int8_row, cols, j / 32, LANE);
        }
    }
}
