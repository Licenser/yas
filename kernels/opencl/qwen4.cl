// The kernels only Qwen4 runs: its hyper-connections, from a token's read of its streams to the write of a block's
// output, and its per-layer embeddings.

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

// The sum over a value's `copies` streams, the first at `at` of `normed` and each `dim` further, of the value gated by
// the sigmoid of its place in `gates`.
inline float mix_in_turn(__global const float* restrict normed, __global const float* restrict gates, size_t at, int dim,
                         int copies) {
    float sum = 0.0f;
    for (int c = 0; c < copies; ++c) {
        const size_t copy = at + (size_t)c * dim;
        sum += normed[copy] * sigmoid(gates[copy]);
    }
    return sum;
}

// Copies that mix_ahead loads before it sums them.
#define COPIES_AHEAD 4

// mix_in_turn with COPIES_AHEAD copies on their way at once.
inline float mix_ahead(__global const float* restrict normed, __global const float* restrict gates, size_t at, int dim,
                       int copies) {
    float sum = 0.0f;
    for (int first = 0; first < copies; first += COPIES_AHEAD) {
        float values[COPIES_AHEAD], its_gates[COPIES_AHEAD];
        for (int k = 0; k < COPIES_AHEAD; ++k) {
            const bool here = first + k < copies;
            const size_t copy = at + (size_t)(first + k) * dim;
            values[k] = here ? normed[copy] : 0.0f;
            its_gates[k] = here ? gates[copy] : 0.0f;
        }
        for (int k = 0; k < COPIES_AHEAD; ++k) {
            if (first + k < copies) {
                sum += values[k] * sigmoid(its_gates[k]);
            }
        }
    }
    return sum;
}

// The read of a hyper-connection: each of a token's `dim` values is the mean over its `copies` streams of the
// normed stream `normed` gated by the sigmoid of `gates`, whose sum is `sum_of` a value's; unless `rows` is null, the
// token's int8 row goes there, `dim` a multiple of 32. A thread a value.
#define HYPER_MIX(name, sum_of)                                                                                    \
    KERNEL void name(__global const float* restrict normed, __global const float* restrict gates,                  \
                     __global float* restrict mixed, int dim, int copies, int tokens, __global uchar* rows) {      \
        const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;                                            \
        if (i < (size_t)tokens * dim) {                                                                            \
            const size_t token = i / dim, j = i % dim;                                                             \
            const float value = sum_of(normed, gates, token * copies * dim + j, dim, copies) / copies;             \
            mixed[i] = value;                                                                                      \
            if (rows != 0) {                                                                                       \
                round_group(value, rows + token * int8_row_bytes(dim), dim, (int)j / 32, LANE);                    \
            }                                                                                                      \
        }                                                                                                          \
    }

HYPER_MIX(hyper_mix, mix_in_turn)
HYPER_MIX(hyper_mix_ahead, mix_ahead)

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
#define PERSIST_ROUND 4
// 16-byte loads of a round's int8 rows a thread makes, and the groups of its bottlenecks' rows it rounds.
#define ROUND_LOADS 5
#define ROUND_TURNS 2
// Pieces of 16 bytes of an int8 row that a product with a matrix of type `NAME` reads: the levels, the scales and, for
// its minimums, the sums.
#define READ_CHUNKS(NAME, COLS) ((COLS) / 16 + (SUMMED(NAME) ? 2 : 1) * ((COLS) / 128))
// Fails to compile where they are too few for a shape of streams and the type of their down projection.
#define ROUND_FITS(down_name, DOWN, COPIES, DIM, RANK)                                                             \
    typedef char RoundFits_##down_name##_##COPIES##_##DIM##_##RANK                                                 \
        [PERSIST_ROUND * READ_CHUNKS(DOWN, COPIES * DIM) <= ROUND_LOADS * 32 * PERSIST_WARPS(COPIES, RANK) &&      \
                 PERSIST_ROUND * ((RANK) / 32) <= ROUND_TURNS * PERSIST_WARPS(COPIES, RANK)                        \
             ? 1                                                                                                   \
             : -1];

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
// TODO: load one word a line, as CUDA's warm_l2 does, once it is timed on an Arc card.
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

// Runs of 32 columns that a warp of `norm_rows` sums of a stream.
#define NORM_RUNS(DIM) ((DIM) / (32 * NORM_WARPS))

// Pairs of scales that a row of type `NAME` has for a step's 64 columns.
#define PAIRS(NAME) (32 / NAME##_SCALE)

// The local memory of `persist_down` and `persist_mix` for a shape of streams and the type of their down projection:
// rows of a warp's 32 lanes where a warp or a copy has some.
#define PERSIST_ONE(down_name, DOWN, COPIES, DIM, RANK)                                                            \
    struct PersistOne_##down_name##_##COPIES##_##DIM##_##RANK {                                                    \
        int4 staged[COPIES * DIM / 16];                                                                            \
        float4 x_scales[READ_CHUNKS(DOWN, COPIES * DIM) - COPIES * DIM / 16];                                      \
        float4 steps_of[PERSIST_WARPS(COPIES, RANK) * 32];                                                         \
        float2 minimums[SUMMED(DOWN) ? PERSIST_WARPS(COPIES, RANK) * 32 : 1];                                      \
        int4 low[INT8_ROW_BYTES(RANK) / 16];                                                                       \
        float sums[UP_SUMS(COPIES, RANK) * 32];                                                                    \
        float normed[COPIES * 32];                                                                                 \
    };

// The local memory of a read of a few tokens, whose steps take it in turn: the normed streams, a round's int8 rows or a
// write's columns, the steps of the down projection's sums with the scales first and the minimums last, and what the
// mix reads. The steps leave the tokens' sums, behind all levels and scales, in place where the minimums need them.
#define PERSIST_FEW(down_name, DOWN, COPIES, DIM, RANK)                                                            \
    union PersistFew_##down_name##_##COPIES##_##DIM##_##RANK {                                                     \
        float normed[PERSIST_TOKENS * COPIES * 32];                                                                \
        int4 staged[PERSIST_ROUND * READ_CHUNKS(DOWN, COPIES * DIM)];                                              \
        float2 steps[((PERSIST_ROUND + 1) * PAIRS(DOWN) + SUMMED(DOWN)) * PERSIST_WARPS(COPIES, RANK) * 32];       \
        struct {                                                                                                   \
            int4 low[PERSIST_ROUND * (INT8_ROW_BYTES(RANK) / 16)];                                                 \
            float sums[PERSIST_ROUND * UP_SUMS(COPIES, RANK) * 32];                                                \
            float normed[PERSIST_TOKENS * COPIES * 32];                                                            \
        } mix;                                                                                                     \
    };

PERSIST_ONE(q8_0, Q8_0, 4, 2048, 256)
PERSIST_ONE(q4_k, Q4_K, 4, 2048, 256)
PERSIST_ONE(q6_k, Q6_K, 4, 2048, 256)
PERSIST_ONE(q8_0, Q8_0, 4, 2560, 320)
PERSIST_FEW(q8_0, Q8_0, 4, 2048, 256)
PERSIST_FEW(q4_k, Q4_K, 4, 2048, 256)
PERSIST_FEW(q6_k, Q6_K, 4, 2048, 256)
PERSIST_FEW(q8_0, Q8_0, 4, 2560, 320)
ROUND_FITS(q8_0, Q8_0, 4, 2048, 256)
ROUND_FITS(q4_k, Q4_K, 4, 2048, 256)
ROUND_FITS(q6_k, Q6_K, 4, 2048, 256)
ROUND_FITS(q8_0, Q8_0, 4, 2560, 320)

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

// A step's dots of the row's levels `q` with the token's `levels`, one to each of the row's scales, `scale` columns
// each, by the token's `scales` at the step's columns.
inline void scaled_dots(const int* q, const int* levels, int scale, __local const float* scales, float2* x) {
    int dots[4];
    decoded_dots(q, levels, scale, dots);
    for (int k = 0; k < 32 / scale; ++k) {
        x[k] = (float2)((float)dots[2 * k] * scales[2 * k * scale / 32],
                        (float)dots[2 * k + 1] * scales[(2 * k + 1) * scale / 32]);
    }
}

// Adds a pair of a step's scaled dots `x` times the row's scales `d` to its `sum`, each followed, with `minimums`, by
// the token's sum of `sums` that the row's minimum of `m` takes off, in the order of `add_dots`.
inline float add_scaled(float2 x, float2 d, bool minimums, float2 m, __local const float* sums, float sum) {
    sum = fma(x.x, d.x, sum);
    if (minimums) {
        sum = fma(-sums[0], m.x, sum);
    }
    sum = fma(x.y, d.y, sum);
    return minimums ? fma(-sums[1], m.y, sum) : sum;
}

// The block's rows of the down projection, a warp's step of DOWN_STEP columns each, as `single_product` sums them:
// the int8 row `x_row` staged in local memory, the rows' weights loading behind it, and each row's steps summed in
// order.
#define PERSIST_DOWN(name, NAME)                                                                                   \
    inline void persist_down_##name(__global const Block_##name* restrict down, __global const uchar* x_row,       \
                                    __global float* projected, int warps, int width, int down_rows,                \
                                    __local int4* staged, __local float4* scales, __local float4* steps_of,        \
                                    __local float2* minimums) {                                                    \
        const int b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE, steps = width / DOWN_STEP;                 \
        const int row = warps / steps * b + warp / steps, step = warp % steps;                                     \
        const int col = 64 * lane + DOWN_STEP * step, chunks = READ_CHUNKS(NAME, width);                           \
        const bool works = warp < warps && row < down_rows;                                                        \
        /* Each block starts at its own chunk of the row, spreading the blocks' first reads over the caches. */    \
        int4 got[2];                                                                                               \
        int at[2];                                                                                                 \
        for (int i = 0; i < 2; ++i) {                                                                              \
            const int slot = threadIdx_x + i * 32 * warps;                                                         \
            at[i] = slot < chunks ? (slot + 37 * b) % chunks : -1;                                                 \
            if (at[i] >= 0) {                                                                                      \
                got[i] = ldcg_i4((__global const int4*)x_row + at[i]);                                             \
            }                                                                                                      \
        }                                                                                                          \
        Words_##name w;                                                                                            \
        if (works) {                                                                                               \
            load_##name(down + (size_t)row * (width / NAME##_VALUES), col, w);                                     \
        }                                                                                                          \
        for (int i = 0; i < 2; ++i) {                                                                              \
            if (at[i] >= width / 16) {                                                                             \
                ((__local int4*)scales)[at[i] - width / 16] = got[i];                                              \
            } else if (at[i] >= 0) {                                                                               \
                staged[at[i] ^ ((at[i] >> 3) & 3)] = got[i];                                                       \
            }                                                                                                      \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        __local const float* x_scales = (__local const float*)scales;                                              \
        float2 x[PAIRS(NAME)];                                                                                     \
        float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                          \
        if (works) {                                                                                               \
            int levels[16], q[16];                                                                                 \
            token_levels(0, staged, true, col, levels);                                                            \
            unpack_##name(w, col, q, d, m);                                                                        \
            scaled_dots(q, levels, NAME##_SCALE, x_scales + col / 32, x);                                          \
        }                                                                                                          \
        /* A step's second pair takes the place of the levels, once all have read them. */                         \
        if (PAIRS(NAME) > 1) {                                                                                     \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
        }                                                                                                          \
        if (works) {                                                                                               \
            for (int k = 0; k < PAIRS(NAME); ++k) {                                                                \
                (k == 0 ? steps_of : (__local float4*)staged)[32 * warp + lane] =                                  \
                    (float4)(x[k].x, d[2 * k], x[k].y, d[2 * k + 1]);                                              \
            }                                                                                                      \
            if (SUMMED(NAME)) {                                                                                    \
                minimums[32 * warp + lane] = (float2)(m[0], m[1]);                                                 \
            }                                                                                                      \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        if (works && step == 0) {                                                                                  \
            float sum = 0.0f;                                                                                      \
            for (int s = 0; s < steps; ++s) {                                                                      \
                const int of = 32 * (warp + s) + lane;                                                             \
                __local const float* sums = x_scales + width / 32 + (64 * lane + DOWN_STEP * s) / 32;              \
                for (int k = 0; k < PAIRS(NAME); ++k) {                                                            \
                    const float4 p = (k == 0 ? steps_of : (__local const float4*)staged)[of];                      \
                    sum = add_scaled(p.xz, p.yw, SUMMED(NAME), minimums[SUMMED(NAME) ? of : 0], sums, sum);        \
                }                                                                                                  \
            }                                                                                                      \
            sum = row_sum(sum, 32);                                                                                \
            if (lane == 0) {                                                                                       \
                projected[row] = sum;                                                                              \
            }                                                                                                      \
        }                                                                                                          \
    }

PERSIST_DOWN(q8_0, Q8_0)
PERSIST_DOWN(q4_k, Q4_K)
PERSIST_DOWN(q6_k, Q6_K)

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

// The block's rows of the down projection, as `persist_down` gives them, for `tokens` int8 rows of `x_row`, `round` at
// a time, up to PERSIST_ROUND; the weights load once, and `steps_of` takes the memory of the `staged` rows after them.
#define PERSIST_DOWN_FEW(name, NAME)                                                                               \
    inline void persist_down_few_##name(__global const Block_##name* restrict down, __global const uchar* x_row,   \
                                        __global float* projected, int warps, int width, int down_rows, int tokens,\
                                        int round,                                                                 \
                                        __local int4* staged, __local float2* steps_of) {                          \
        const int b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE, steps = width / DOWN_STEP;                 \
        const int row = warps / steps * b + warp / steps, step = warp % steps;                                     \
        const int col = 64 * lane + DOWN_STEP * step, each = READ_CHUNKS(NAME, width);                             \
        /* The tokens' levels and scales lie before their sums, `behind` pieces each, and a step's `pairs` in rows. */ \
        const int held = width / 16 + width / 128, behind = each - held, pairs = PAIRS(NAME), row_of = 32 * warps; \
        const bool works = warp < warps && row < down_rows;                                                        \
        Words_##name w;                                                                                            \
        for (int first = 0; first < tokens; first += round) {                                                      \
            const int count = min(round, tokens - first), chunks = count * each;                                   \
            /* Each block starts at its own chunk of the rows, spreading the first reads over the caches. */       \
            const int start = count * (37 * b % each);                                                             \
            int4 got[ROUND_LOADS];                                                                                 \
            int to[ROUND_LOADS];                                                                                   \
            for (int k = 0; k < ROUND_LOADS; ++k) {                                                                \
                const int slot = threadIdx_x + k * 32 * warps;                                                     \
                to[k] = -1;                                                                                        \
                if (warp < warps && slot < chunks) {                                                               \
                    const int at = slot + start < chunks ? slot + start : slot + start - chunks;                   \
                    const int p = at / each, chunk = at % each;                                                    \
                    __global const uchar* token_row = x_row + (size_t)(first + p) * int8_row_bytes(width);         \
                    to[k] = p * held + (chunk < width / 16 ? chunk ^ ((chunk >> 3) & 3) : chunk);                  \
                    if (SUMMED(NAME) && chunk >= held) {                                                           \
                        to[k] = PERSIST_ROUND * held + p * behind + chunk - held;                                  \
                    }                                                                                              \
                    got[k] = ldcg_i4((__global const int4*)token_row + chunk);                                     \
                }                                                                                                  \
            }                                                                                                      \
            if (works && first == 0) {                                                                             \
                load_##name(down + (size_t)row * (width / NAME##_VALUES), col, w);                                 \
            }                                                                                                      \
            /* The tokens before's steps are summed before these tokens' rows take their memory. */                \
            if (first > 0) {                                                                                       \
                barrier(CLK_LOCAL_MEM_FENCE);                                                                      \
            }                                                                                                      \
            for (int k = 0; k < ROUND_LOADS; ++k) {                                                                \
                if (to[k] >= 0) {                                                                                  \
                    staged[to[k]] = got[k];                                                                        \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            float2 x[PERSIST_ROUND][PAIRS(NAME)];                                                                  \
            float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                      \
            if (works) {                                                                                           \
                int q[16];                                                                                         \
                unpack_##name(w, col, q, d, m);                                                                    \
                for (int p = 0; p < PERSIST_ROUND; ++p) {                                                          \
                    if (p < count) {                                                                               \
                        int levels[16];                                                                            \
                        token_levels(0, staged + p * held, true, col, levels);                                     \
                        __local const float* scales =                                                              \
                            (__local const float*)(staged + p * held + width / 16) + col / 32;                     \
                        scaled_dots(q, levels, NAME##_SCALE, scales, x[p]);                                        \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            /* The rows' scales, then each token's dots by its scales, and the rows' minimums. */                  \
            if (works) {                                                                                           \
                const int of = 32 * warp + lane;                                                                   \
                for (int k = 0; k < pairs; ++k) {                                                                  \
                    steps_of[k * row_of + of] = (float2)(d[2 * k], d[2 * k + 1]);                                  \
                    for (int p = 0; p < PERSIST_ROUND; ++p) {                                                      \
                        if (p < count) {                                                                           \
                            steps_of[((p + 1) * pairs + k) * row_of + of] = x[p][k];                               \
                        }                                                                                          \
                    }                                                                                              \
                }                                                                                                  \
                if (SUMMED(NAME)) {                                                                                \
                    steps_of[(PERSIST_ROUND + 1) * pairs * row_of + of] = (float2)(m[0], m[1]);                    \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            /* A row's warp of step p sums token p, its steps in order. */                                         \
            for (int p = step; works && p < count; p += steps) {                                                   \
                __local const float* sums = (__local const float*)(staged + PERSIST_ROUND * held + p * behind);    \
                float sum = 0.0f;                                                                                  \
                for (int s = 0; s < steps; ++s) {                                                                  \
                    const int of = 32 * (warp - step + s) + lane;                                                  \
                    const float2 less = steps_of[SUMMED(NAME) ? (PERSIST_ROUND + 1) * pairs * row_of + of : of];   \
                    for (int k = 0; k < pairs; ++k) {                                                              \
                        sum = add_scaled(steps_of[((p + 1) * pairs + k) * row_of + of], steps_of[k * row_of + of], \
                                         SUMMED(NAME), less, sums + (64 * lane + DOWN_STEP * s) / 32, sum);        \
                    }                                                                                              \
                }                                                                                                  \
                sum = row_sum(sum, 32);                                                                            \
                if (lane == 0) {                                                                                   \
                    projected[(size_t)(first + p) * down_rows + row] = sum;                                        \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

PERSIST_DOWN_FEW(q8_0, Q8_0)
PERSIST_DOWN_FEW(q4_k, Q4_K)
PERSIST_DOWN_FEW(q6_k, Q6_K)

// The mixes of `tokens` tokens in columns 32 * blockIdx.x on, as `persist_mix` gives each, `round` at a time, up to
// PERSIST_ROUND; a token's row of `projected` is `stride` floats, and `up` loads once.
#define PERSIST_MIX_FEW(name, NAME)                                                                                \
    inline void persist_mix_few_##name(__global const float* projected, __global const Block_##name* restrict up,  \
                                       __global float* restrict mixed, __global uchar* restrict rows, int dim,     \
                                       int copies, int rank, int stride, int tokens, int round,                    \
                                       __local int4* low_rows,                                                     \
                                       __local float* sums, __local const float* normed) {                         \
        const int warp = threadIdx_x / 32, lane = LANE, steps = rank / 64, first_col = 32 * blockIdx_x;            \
        const int warps = PERSIST_WARPS(copies, rank), groups = rank / 32, kept = 32 * UP_SUMS(copies, rank);      \
        const int at = up_row(steps, warp, lane), copy = at / 32, col = up_col(steps, warp, lane);                 \
        const bool works = warp < warps;                                                                           \
        Words_##name w;                                                                                            \
        if (works) {                                                                                               \
            load_##name(up + (size_t)(copy * dim + first_col + at % 32) * (rank / NAME##_VALUES), col, w);         \
        }                                                                                                          \
        for (int first = 0; first < tokens; first += round) {                                                      \
            const int count = min(round, tokens - first);                                                          \
            /* Warp g rounds group g % groups of token g / groups; its loads all go out before it waits for one. */ \
            float values[ROUND_TURNS];                                                                             \
            for (int k = 0; k < ROUND_TURNS; ++k) {                                                                \
                const int g = warp + k * warps;                                                                    \
                values[k] = works && g < count * groups                                                            \
                                ? ldcg_f(projected + (size_t)(first + g / groups) * stride + 32 * (g % groups) + lane) \
                                : 0.0f;                                                                            \
            }                                                                                                      \
            for (int k = 0; k < ROUND_TURNS; ++k) {                                                                \
                const int g = warp + k * warps;                                                                    \
                if (works && g < count * groups) {                                                                 \
                    __local uchar* low = (__local uchar*)(low_rows + g / groups * (INT8_ROW_BYTES(rank) / 16));    \
                    round_group_local(silu(values[k] / copies), low, rank, g % groups, lane);                      \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            if (works) {                                                                                           \
                int q[16];                                                                                         \
                float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                  \
                unpack_##name(w, col, q, d, m);                                                                    \
                for (int p = 0; p < PERSIST_ROUND; ++p) {                                                          \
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
            /* The tokens' sums and rows are read before the next tokens' take their memory. */                    \
            if (first + round < tokens) {                                                                          \
                barrier(CLK_LOCAL_MEM_FENCE);                                                                      \
            }                                                                                                      \
        }                                                                                                          \
    }

PERSIST_MIX_FEW(q4_k, Q4_K)
PERSIST_MIX_FEW(q6_k, Q6_K)
PERSIST_MIX_FEW(q8_0, Q8_0)

// Most picked experts whose outputs a read adds.
#define MOST_PICKS 10

// The write a read adds to the streams first: `out`, or with `picked` rows, `picks` a token, the parts of
// hyper_write_parts; value `from + c` of a token's row of `injections`, `stride` floats, weighs stream c.
typedef struct {
    __global const float *out, *gates, *picked, *injections;
    int picks, stride, from;
} WaitingWrite;

// Column `j` of token `t`'s output of `write`, `dim` wide.
inline float written_column(const WaitingWrite* write, int dim, int t, int j) {
    const float own = write->out[(size_t)t * dim + j];
    if (write->picked == 0) {
        return own;
    }
    const float gate = write->gates[t];
    float picks[MOST_PICKS];
    for (int k = 0; k < MOST_PICKS; ++k) {
        picks[k] = k < write->picks ? write->picked[((size_t)t * write->picks + k) * dim + j] : 0.0f;
    }
    float sum = 0.0f;
    sum = fma(gate, own, sum);
    for (int k = 0; k < MOST_PICKS; ++k) {
        if (k < write->picks) {
            sum = fadd_rn(sum, picks[k]);
        }
    }
    return sum;
}

// Puts a thread's `held` values, value k a column of stream `copy + k copy_step` of token `token + k token_step`, among
// the block's `normed` streams, `copies` a token.
inline void hold_streams(__local float* normed, const float* values, int held, int token, int token_step, int copy,
                         int copy_step, int tokens, int copies) {
    for (int k = 0; k < held; ++k) {
        if (token + k * token_step < tokens) {
            normed[32 * ((token + k * token_step) * copies + copy + k * copy_step) + LANE] = values[k];
        }
    }
}

// Adds `write` to the `values` of an `own` thread, a column of each of its token's streams, and sums their squares as
// persist_norm_sums does: the last warps write a run of 32 columns each to `fresh`, of which warp c sums stream c's.
inline void persist_write_sums(const WaitingWrite* write, __global const float* streams, __global float* sums, int dim,
                               int copies, int tokens, int warps, bool own, float* values, __local float* fresh) {
    const int runs = NORM_RUNS(dim), b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE;
    const int run = warp - (warps - runs), t = own ? warp : b / NORM_WARPS;
    const bool sums_here = b < NORM_WARPS * tokens, stages = sums_here && run >= 0 && run < runs;
    const int j = own ? 32 * b + lane : 32 * (b % NORM_WARPS) + lane + 32 * NORM_WARPS * run;
    if (own || stages) {
        const float out = written_column(write, dim, t, j);
        for (int c = 0; c < copies; ++c) {
            const float share = 2.0f * sigmoid(write->injections[(size_t)t * write->stride + write->from + c] / copies);
            const float before = stages ? streams[((size_t)t * copies + c) * dim + j] : values[c];
            values[c] = before + out * share;
            if (stages) {
                fresh[32 * (c * runs + run) + lane] = values[c];
            }
        }
    }
    if (!sums_here) {
        return;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (warp < copies) {
        float squares = 0.0f;
        for (int k = 0; k < runs; ++k) {
            const float value = fresh[32 * (warp * runs + k) + lane];
            squares = fma(value, value, squares);
        }
        squares = warp_sum(squares);
        if (lane == 0) {
            sums[NORM_WARPS * (copies * (b / NORM_WARPS) + warp) + b % NORM_WARPS] = squares;
        }
    }
}

// `tokens` tokens' hyper reads, where WRITES after the `write` that waits, the bits of norm_rows, single_product and
// hyper_read_up; APART gives their products with `inject`, summed behind the norms' `sums`. Returns the sense.
#define HYPER_READ_PERSISTENT(function, down_name, DOWN, up_name, UP, COPIES, DIM, RANK, APART, MOST, WRITES, Shared,\
                              PROJECT, MIX)                                                                        \
    inline uint function(__global float* streams, __global const float* restrict weight,                           \
                         __global const Block_##down_name* restrict down,                                          \
                         __global const Block_##up_name* restrict up,                                              \
                         __global const ushort* restrict inject, __global float* projected,                        \
                         __global float* restrict mixed, __global uchar* restrict rows,                            \
                         __global float* restrict injected, __global uchar* x_row, __global float* sums,           \
                         __global uint* arrived, int down_rows, int blocks, float eps, int tokens, int round,      \
                         const WaitingWrite* write, __local Shared* s) {                                           \
        const int WIDTH = COPIES * DIM, WARPS = PERSIST_WARPS(COPIES, RANK), WAITER = 32 * WARPS;                  \
        const int PARTS = DIM / 32, dim = DIM, copies = COPIES, rank = RANK;                                       \
        const int b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE;                                            \
        if (b >= blocks) {                                                                                         \
            __global const uint4* weights[2] = {(__global const uint4*)down, (__global const uint4*)up};           \
            const size_t quads[2] = {(size_t)down_rows * (WIDTH / DOWN##_VALUES) * sizeof(Block_##down_name) / 16, \
                                     (size_t)WIDTH * (RANK / UP##_VALUES) * sizeof(Block_##up_name) / 16};         \
            warm_l2(weights, quads, 2, blocks, arrived + 1);                                                       \
            return 0;                                                                                              \
        }                                                                                                          \
        uint sense = threadIdx_x == WAITER ? barrier_sense(arrived) : 0u;                                          \
        tokens = MOST == 1 ? 1 : tokens;                                                                           \
        /* Warp `copy + COPIES turn` holds a column of stream `copy` of every TURNS-th token from `turn` on; before a\
           write, whose column of the output all streams take, warp t holds one of each of token t's streams. */   \
        const int TURNS = WARPS / COPIES < MOST ? WARPS / COPIES : MOST, EACH = (MOST + TURNS - 1) / TURNS;        \
        const int copy = warp % COPIES, turn = warp / COPIES, first_col = 32 * b + lane;                           \
        const bool deals = turn < TURNS && b < PARTS, holds = WRITES ? warp < tokens && b < PARTS : deals;         \
        const int held = WRITES ? COPIES : EACH, token = WRITES ? warp : turn, token_step = WRITES ? 0 : TURNS;    \
        const int from = WRITES ? 0 : copy, copy_step = WRITES ? 1 : 0;                                            \
        float values[COPIES], scales[COPIES], into[COPIES];                                                        \
        for (int k = 0; k < held; ++k) {                                                                           \
            const int t = token + k * token_step, j = (from + k * copy_step) * DIM + first_col;                    \
            values[k] = holds && t < tokens ? streams[(size_t)t * WIDTH + j] : 0.0f;                               \
            scales[k] = holds ? weight[j] : 0.0f;                                                                  \
        }                                                                                                          \
        /* The weights of the warp's injection. */                                                                 \
        for (int c = 0; c < COPIES; ++c) {                                                                         \
            into[c] = APART && deals ? from_bf16(inject[copy * WIDTH + c * DIM + first_col]) : 0.0f;               \
        }                                                                                                          \
        if (WRITES) {                                                                                              \
            persist_write_sums(write, streams, sums, DIM, COPIES, tokens, WARPS, holds, values,                    \
                               (__local float*)s->staged);                                                         \
        } else {                                                                                                   \
            persist_norm_sums(streams, sums, DIM, COPIES, tokens);                                                 \
        }                                                                                                          \
        __global float* parts = sums + NORM_WARPS * COPIES * tokens;                                               \
        grid_barrier(arrived, &sense, blocks, WAITER);                                                             \
        if (holds) {                                                                                               \
            float part[COPIES];                                                                                    \
            for (int k = 0; k < held; ++k) {                                                                       \
                const int t = token + k * token_step, c = from + k * copy_step;                                    \
                part[k] = t < tokens && lane < NORM_WARPS ? ldcg_f(sums + NORM_WARPS * (COPIES * t + c) + lane) : 0.0f;\
                if (WRITES) {                                                                                      \
                    streams[(size_t)t * WIDTH + c * DIM + first_col] = values[k];                                  \
                }                                                                                                  \
            }                                                                                                      \
            for (int k = 0; k < held; ++k) {                                                                       \
                const int t = token + k * token_step, c = from + k * copy_step;                                    \
                if (t < tokens) {                                                                                  \
                    values[k] = values[k] * rsqrt(warp_sum(part[k]) / DIM + eps) * scales[k];                      \
                    round_group(values[k], x_row + t * int8_row_bytes(WIDTH), WIDTH, c * PARTS + b, lane);         \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        if ((APART || MOST == 1) && holds) {                                                                       \
            hold_streams(s->normed, values, held, token, token_step, from, copy_step, tokens, COPIES);             \
        }                                                                                                          \
        if (APART) {                                                                                               \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            for (int t = turn; deals && t < tokens; t += TURNS) {                                                  \
                float sum = 0.0f;                                                                                  \
                for (int c = 0; c < COPIES; ++c) {                                                                 \
                    sum = fma(into[c], s->normed[32 * (t * COPIES + c) + lane], sum);                              \
                }                                                                                                  \
                sum = warp_sum(sum);                                                                               \
                if (lane == 0) {                                                                                   \
                    parts[(t * COPIES + copy) * PARTS + b] = sum;                                                  \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        grid_barrier(arrived, &sense, blocks, WAITER);                                                             \
        PROJECT;                                                                                                   \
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

// The function `one##suffix` that reads a single token's streams, with the write before where WRITES.
#define READ_ONE(down_name, DOWN, up_name, UP, COPIES, DIM, RANK, APART, suffix, WRITES, one)                      \
    HYPER_READ_PERSISTENT(one##_##down_name##_##up_name##_##DIM##suffix, down_name, DOWN, up_name, UP, COPIES, DIM,\
                          RANK, APART, 1, WRITES, struct PersistOne_##down_name##_##COPIES##_##DIM##_##RANK,       \
                          persist_down_##down_name(down, x_row, projected, WARPS, WIDTH, down_rows, s->staged,     \
                                                   s->x_scales, s->steps_of, s->minimums),                         \
                          persist_mix_##up_name(projected, up, mixed, rows, dim, copies, rank, s->low, s->sums,    \
                                                s->normed))

// The function `few##suffix` that reads the streams of up to PERSIST_TOKENS tokens so.
#define READ_FEW(down_name, DOWN, up_name, UP, COPIES, DIM, RANK, APART, suffix, WRITES, few)                      \
    HYPER_READ_PERSISTENT(few##_##down_name##_##up_name##_##DIM##suffix, down_name, DOWN, up_name, UP, COPIES, DIM,\
                          RANK, APART, PERSIST_TOKENS, WRITES,                                                     \
                          union PersistFew_##down_name##_##COPIES##_##DIM##_##RANK,                                \
                          persist_down_few_##down_name(down, x_row, projected, WARPS, WIDTH, down_rows, tokens, round,\
                                                       s->staged, s->steps),                                       \
                          if (holds) {                                                                             \
                              hold_streams(s->mix.normed, values, held, token, token_step, from, copy_step, tokens,\
                                           COPIES);                                                                \
                          }                                                                                        \
                          persist_mix_few_##up_name(projected, up, mixed, rows, dim, copies, rank, down_rows,      \
                                                    tokens, round, s->mix.low, s->mix.sums, s->mix.normed))

// The kernel of `read`, with its local memory. Its blocks' size has the compiler fit their registers.
#define PERSISTENT_READ(down_name, up_name, COPIES, DIM, RANK, suffix, read, Shared)                               \
    KERNEL_OF(32 * PERSIST_WARPS(COPIES, RANK) + 32)                                                               \
    void hyper_read_persistent_##down_name##_##up_name##_##COPIES##_##DIM##_##RANK##suffix(                        \
        __global float* streams, __global const float* restrict weight,                                            \
        __global const Block_##down_name* restrict down, __global const Block_##up_name* restrict up,              \
        __global const ushort* restrict inject,                                                                    \
        __global float* projected, __global float* restrict mixed, __global uchar* restrict rows,                  \
        __global float* restrict injected, __global uchar* x_row, __global float* sums, __global uint* arrived,    \
        int down_rows, int blocks, float eps, int tokens, int round) {                                             \
        __local Shared shared;                                                                                     \
        read(streams, weight, down, up, inject, projected, mixed, rows, injected, x_row, sums, arrived, down_rows, \
             blocks, eps, tokens, round, 0, &shared);                                                              \
    }

// The kernel of `read` that adds the write that waits for it, `out` or its parts with `picks` picked experts a token.
#define WRITE_READ(down_name, up_name, COPIES, DIM, RANK, picks, suffix, read, Shared)                             \
    KERNEL_OF(32 * PERSIST_WARPS(COPIES, RANK) + 32)                                                               \
    void hyper_write_read_##down_name##_##up_name##_##COPIES##_##DIM##_##RANK##suffix(                             \
        __global float* streams, __global const float* restrict weight,                                            \
        __global const Block_##down_name* restrict down, __global const Block_##up_name* restrict up,              \
        __global const ushort* restrict inject,                                                                    \
        __global float* projected, __global float* restrict mixed, __global uchar* restrict rows,                  \
        __global float* restrict injected, __global uchar* x_row, __global float* sums, __global uint* arrived,    \
        int down_rows, int blocks, float eps, int tokens, int round, __global const float* restrict out,           \
        __global const float* restrict gates, __global const float* restrict picked,                               \
        __global const float* restrict injections, int stride, int from) {                                         \
        __local Shared shared;                                                                                     \
        const WaitingWrite write = {out, gates, picked, injections, picks, stride, from};                          \
        read(streams, weight, down, up, inject, projected, mixed, rows, injected, x_row, sums, arrived, down_rows, \
             blocks, eps, tokens, round, &write, &shared);                                                         \
    }

// TODO: hand on copies of the projections and of the int8 rows, as CUDA's `Handing` does, once timed on an Arc card.
// The reads of `COPIES` streams of `DIM` through a bottleneck of `RANK`, for a single token and for a few, and those
// that add a write first, of `picks` picked experts a token, with the suffix `apart` where the injections lie so.
#define PERSISTENT_READS(down_name, DOWN, up_name, UP, COPIES, DIM, RANK, APART, picks, apart)                     \
    READ_ONE(down_name, DOWN, up_name, UP, COPIES, DIM, RANK, APART, apart, false, read_alone)                     \
    READ_FEW(down_name, DOWN, up_name, UP, COPIES, DIM, RANK, APART, apart, false, read_few)                       \
    READ_ONE(down_name, DOWN, up_name, UP, COPIES, DIM, RANK, APART, apart, true, write_read_one)                  \
    READ_FEW(down_name, DOWN, up_name, UP, COPIES, DIM, RANK, APART, apart, true, write_read_few)                  \
    PERSISTENT_READ(down_name, up_name, COPIES, DIM, RANK, apart, read_alone_##down_name##_##up_name##_##DIM##apart,\
                    struct PersistOne_##down_name##_##COPIES##_##DIM##_##RANK)                                     \
    PERSISTENT_READ(down_name, up_name, COPIES, DIM, RANK, apart##_few,                                            \
                    read_few_##down_name##_##up_name##_##DIM##apart,                                               \
                    union PersistFew_##down_name##_##COPIES##_##DIM##_##RANK)                                      \
    WRITE_READ(down_name, up_name, COPIES, DIM, RANK, picks, apart,                                                \
               write_read_one_##down_name##_##up_name##_##DIM##apart,                                              \
               struct PersistOne_##down_name##_##COPIES##_##DIM##_##RANK)                                          \
    WRITE_READ(down_name, up_name, COPIES, DIM, RANK, picks, apart##_few,                                          \
               write_read_few_##down_name##_##up_name##_##DIM##apart,                                              \
               union PersistFew_##down_name##_##COPIES##_##DIM##_##RANK)

// Qwen4-35B-A3B's streams: 4 copies of 2048, through a bottleneck of 256, 8 experts a token.
PERSISTENT_READS(q8_0, Q8_0, q4_k, Q4_K, 4, 2048, 256, false, 8, )
PERSISTENT_READS(q8_0, Q8_0, q6_k, Q6_K, 4, 2048, 256, false, 8, )
PERSISTENT_READS(q8_0, Q8_0, q8_0, Q8_0, 4, 2048, 256, false, 8, )
PERSISTENT_READS(q4_k, Q4_K, q4_k, Q4_K, 4, 2048, 256, false, 8, )
PERSISTENT_READS(q6_k, Q6_K, q4_k, Q4_K, 4, 2048, 256, false, 8, )
PERSISTENT_READS(q6_k, Q6_K, q6_k, Q6_K, 4, 2048, 256, false, 8, )

// The read of a token's streams as they are, for the routed read.
#define ROUTED_READ(down_name, up_name)                                                                            \
    inline uint read_one_##down_name##_##up_name##_2048(                                                           \
        __global const float* streams, __global const float* restrict weight,                                      \
        __global const Block_##down_name* restrict down, __global const Block_##up_name* restrict up,              \
        __global const ushort* restrict inject, __global float* projected, __global float* restrict mixed,         \
        __global uchar* restrict rows, __global float* restrict injected, __global uchar* x_row,                   \
        __global float* sums, __global uint* arrived, int down_rows, int blocks, float eps, int tokens,            \
        __local struct PersistOne_##down_name##_4_2048_256* s) {                                                   \
        return read_alone_##down_name##_##up_name##_2048((__global float*)streams, weight, down, up, inject,       \
                                                         projected, mixed, rows, injected, x_row, sums, arrived,   \
                                                         down_rows, blocks, eps, tokens, 1, 0, s);                 \
    }

ROUTED_READ(q8_0, q4_k)
ROUTED_READ(q8_0, q6_k)
ROUTED_READ(q8_0, q8_0)
ROUTED_READ(q4_k, q4_k)
ROUTED_READ(q6_k, q4_k)
ROUTED_READ(q6_k, q6_k)

// Qwen3.8-Flash-Next's: 4 copies of 2560, through a bottleneck of 320, 10 experts a token, their injections in `down`
// or apart.
PERSISTENT_READS(q8_0, Q8_0, q8_0, Q8_0, 4, 2560, 320, false, 10, )
PERSISTENT_READS(q8_0, Q8_0, q8_0, Q8_0, 4, 2560, 320, true, 10, _apart)

// Reads in floats, through bf16 matrices or, where `HC8`, through HC8 ones.
// Columns of the streams a step of such a read takes, and their quads of 16 bytes.
#define FLOAT_STEP 512
#define FLOAT_QUADS (FLOAT_STEP / 4)
// Warps of a block of such a read that work, 4 for each copy's row of the down projection.
#define FLOAT_WARPS(COPIES) (4 * (COPIES))
// Steps of 32 columns of the bottleneck a thread of such a read holds at most: those of a bottleneck of 320 in bf16,
// where HC8 takes 4 for each 128 columns.
#define FLOAT_GROUPS 12
// Quads of 16 bytes of `cols` columns.
#define FLOAT_ROW_QUADS(HC8, cols) ((HC8) ? (cols) / 64 * (int)sizeof(Block_hc8) / 16 : (cols) / 8)

// A thread's part of a step: 8 neighbouring weights, and 4 neighbouring columns of up to 2 tokens with their scales.
typedef struct {
    uint4 weights;
    float4 scales, values[2];
} FloatStep;

// The thread's part of the step from column `col` on; zeros where there is no such row, token or column.
inline FloatStep load_floats(__global const float* streams, __global const float* weight, __global const uint4* down,
                             bool HC8, int copies, int width, int rows, int tokens, int col) {
    const int at = threadIdx_x, quads = FLOAT_ROW_QUADS(HC8, FLOAT_STEP), row = copies * blockIdx_x + at / quads;
    const int quad = col + 4 * (at % FLOAT_QUADS), at_once = 32 * FLOAT_WARPS(copies) / FLOAT_QUADS;
    const bool works = at < 32 * FLOAT_WARPS(copies) && col < width;
    FloatStep step;
    step.scales = works ? *(__global const float4*)(weight + quad) : (float4)(0.0f);
    for (int h = 0; h < 2; ++h) {
        const int t = at / FLOAT_QUADS + at_once * h;
        step.values[h] = works && t < tokens ? *(__global const float4*)(streams + (size_t)t * width + quad)
                                             : (float4)(0.0f);
    }
    step.weights = works && at < copies * quads && row < rows
                       ? down[(size_t)row * FLOAT_ROW_QUADS(HC8, width) + col / FLOAT_STEP * quads + at % quads]
                       : (uint4)(0);
    return step;
}

// Adds the products of 4 levels under `scale` with `x` to `sum`, one after another.
inline float add_hc8(float sum, char4 levels, float scale, float4 x) {
    const float4 w = scale * convert_float4(levels);
    return fma(w.w, x.w, fma(w.z, x.z, fma(w.y, x.y, fma(w.x, x.x, sum))));
}

// A thread's values of 32 columns of a row of `up`: 8 neighbours in bf16, or 8 levels in `quad` under `scale`.
typedef struct {
    uint4 quad;
    float scale;
} FloatGroup;

// The first column of the thread's group `k` of a row of HC8: 8 of the 32 it takes of every 128.
inline int hc8_group(int k) { return 128 * (k / 4) + 32 * (threadIdx_x % 4) + 8 * (k % 4); }

// The thread's group `k` of row `row` of `up`, which has `rank` columns; zeros past them or unless `here`.
inline FloatGroup load_group(__global const uint* up, bool HC8, size_t row, int rank, int k, bool here) {
    FloatGroup group = {(uint4)(0), 0.0f};
    if (HC8) {
        const int col = hc8_group(k);
        if (here && col < rank) {
            __global const Block_hc8* block = (__global const Block_hc8*)up + row * (rank / 64) + col / 64;
            group.quad.xy = vload2(0, (__global const uint*)(block->levels + col % 64));
            group.scale = from_f16(block->scales[col % 64 / 32]);
        }
    } else if (here && k < rank / 32) {
        group.quad = ((__global const uint4*)(up + row * rank / 2))[threadIdx_x % 4 + 4 * k];
    }
    return group;
}

// The gate of the thread's row of `up` before its sigmoid, alike in the row's 4 threads, with the bits of the matrix's
// own kernel.
inline float floats_gate(const FloatGroup* held, bool HC8, int rank, __local const float4* low) {
    float8 sums = (float8)(0.0f);
    for (int k = 0; k < FLOAT_GROUPS; ++k) {
        if (HC8 && hc8_group(k) < rank) {
            __local const float4* from = low + hc8_group(k) / 4;
            const char4 four = as_char4(held[k].quad.x), next = as_char4(held[k].quad.y);
            const float scale = held[k].scale;
            switch (k % 4) {
                case 0:
                    sums.s0 = add_hc8(sums.s0, four, scale, from[0]);
                    sums.s1 = add_hc8(sums.s1, next, scale, from[1]);
                    break;
                case 1:
                    sums.s2 = add_hc8(sums.s2, four, scale, from[0]);
                    sums.s3 = add_hc8(sums.s3, next, scale, from[1]);
                    break;
                case 2:
                    sums.s4 = add_hc8(sums.s4, four, scale, from[0]);
                    sums.s5 = add_hc8(sums.s5, next, scale, from[1]);
                    break;
                default:
                    sums.s6 = add_hc8(sums.s6, four, scale, from[0]);
                    sums.s7 = add_hc8(sums.s7, next, scale, from[1]);
            }
        } else if (!HC8 && k < rank / 32) {
            __local const float4* from = low + 8 * k + threadIdx_x % 4 * 2;
            const uint4 quad = held[k].quad;
            const float4 even = as_float4(quad << 16), odd = as_float4(quad & 0xFFFF0000u);
            const float8 w = (float8)(even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w);
            sums = fma(w, (float8)(from[0], from[1]), sums);
        }
    }
    // The sums join in warp_sum's order: 16 and 8 lanes apart in the row's other threads, then within the thread.
    for (int offset = 2; offset > 0; offset /= 2) {
        sums += (float8)(shfl_xor_f(sums.s0, offset), shfl_xor_f(sums.s1, offset), shfl_xor_f(sums.s2, offset),
                         shfl_xor_f(sums.s3, offset), shfl_xor_f(sums.s4, offset), shfl_xor_f(sums.s5, offset),
                         shfl_xor_f(sums.s6, offset), shfl_xor_f(sums.s7, offset));
    }
    const float4 halves = sums.lo + sums.hi;
    const float2 pairs = halves.lo + halves.hi;
    return pairs.x + pairs.y;
}

// Tokens' hyper reads in floats, with the bits of norm_rows, the matrices' own kernels, hyper_low and hyper_mix.
inline void hyper_read_floats(__global const float* restrict streams, __global const float* restrict weight,
                              __global const uint4* restrict down, __global const uint* restrict up, bool HC8,
                              __global float* projected, __global float* restrict mixed, __global uchar* restrict rows,
                              __global float* sums, __global uint* arrived, int down_rows, int blocks, float eps,
                              int tokens, int copies, int dim, int rank, __local uint4* weights,
                              __local float4* columns, __local float* factors, __local float* normed) {
    const int width = copies * dim, warps = FLOAT_WARPS(copies), waiter = 32 * warps, parts = dim / 32;
    const int b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE;
    if (b >= blocks) {
        // TODO: warm the caches from here, as the reads through int8 projections do, and time it on an Arc card.
        return;
    }
    const bool works = warp < warps;
    uint sense = threadIdx_x == waiter ? barrier_sense(arrived) : 0u;
    persist_norm_sums(streams, sums, dim, copies, tokens);
    // Two steps load ahead of the one the block multiplies, the first two while the blocks wait for the norms' sums.
    FloatStep now = load_floats(streams, weight, down, HC8, copies, width, down_rows, tokens, 0);
    FloatStep next = load_floats(streams, weight, down, HC8, copies, width, down_rows, tokens, FLOAT_STEP);
    grid_barrier(arrived, &sense, blocks, waiter);
    for (int stream = warp; works && stream < tokens * copies; stream += warps) {
        const float part = lane < NORM_WARPS ? ldcg_f(sums + NORM_WARPS * stream + lane) : 0.0f;
        const float factor = rsqrt(warp_sum(part) / dim + eps);
        if (lane == 0) {
            factors[stream] = factor;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // The thread's token, the first of its 2 rows, and its pair of every 32 columns.
    const int role = threadIdx_x / 16, pair = threadIdx_x % 16;
    const int token = role / (copies / 2), first = role % (copies / 2) * 2, kept = warp * dim + 32 * b;
    const bool multiplies = works && token < tokens;
    float2 products[2] = {(float2)(0.0f), (float2)(0.0f)};
    for (int col = 0; col < width; col += FLOAT_STEP) {
        const int quads = FLOAT_ROW_QUADS(HC8, FLOAT_STEP);
        if (threadIdx_x < copies * quads) {
            weights[threadIdx_x] = now.weights;
        }
        for (int h = 0; h < 2; ++h) {
            const int t = threadIdx_x / FLOAT_QUADS + waiter / FLOAT_QUADS * h;
            if (works && t < tokens) {
                const float factor = factors[t * copies + col / dim];
                columns[t * FLOAT_QUADS + threadIdx_x % FLOAT_QUADS] = now.values[h] * factor * now.scales;
            }
        }
        now = next;
        next = load_floats(streams, weight, down, HC8, copies, width, down_rows, tokens, col + 2 * FLOAT_STEP);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (multiplies && HC8) {
            for (int k = 0; k < FLOAT_STEP / 128; ++k) {
                const int its = 128 * k + 8 * pair;
                __local const float4* x = columns + token * FLOAT_QUADS + its / 4;
                for (int r = 0; r < 2; ++r) {
                    __local const Block_hc8* block =
                        (__local const Block_hc8*)(weights + (first + r) * quads) + its / 64;
                    __local const char4* levels = (__local const char4*)(block->levels + its % 64);
                    const float scale = from_f16(block->scales[its % 64 / 32]);
                    products[r].x = add_hc8(products[r].x, levels[0], scale, x[0]);
                    products[r].y = add_hc8(products[r].y, levels[1], scale, x[1]);
                }
            }
        } else if (multiplies) {
            __local const float2* x = (__local const float2*)(columns + token * FLOAT_QUADS) + pair;
            __local const uint* w = (__local const uint*)weights + first * (FLOAT_STEP / 2) + pair;
            for (int k = 0; k < FLOAT_STEP / 32; ++k) {
                for (int r = 0; r < 2; ++r) {
                    const uint two = w[r * (FLOAT_STEP / 2) + 16 * k];
                    const float2 values = (float2)(as_float(two << 16), as_float(two & 0xFFFF0000u));
                    products[r] = fma(values, x[16 * k], products[r]);
                }
            }
        }
        // The columns the block mixes are kept from the step that norms them.
        if (warp < copies && b < parts && kept / FLOAT_STEP == col / FLOAT_STEP) {
            for (int t = 0; t < tokens; ++t) {
                normed[32 * (t * copies + warp) + lane] =
                    ((__local const float*)(columns + t * FLOAT_QUADS))[kept % FLOAT_STEP + lane];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // `up` loads while the blocks join their sums and wait for the bottleneck.
    FloatGroup held[FLOAT_GROUPS];
    const int at = threadIdx_x / 4;
    const size_t row_up = (size_t)(at / 32) * dim + 32 * b + at % 32;
    for (int k = 0; k < FLOAT_GROUPS; ++k) {
        held[k] = load_group(up, HC8, row_up, rank, k, works && b < parts);
    }
    // The sums join in warp_sum's order: 16, 8, 4 and 2 lanes apart in the row's other threads, then in the thread.
    for (int r = 0; r < 2; ++r) {
        for (int offset = 8; offset > 0; offset /= 2) {
            products[r] += (float2)(shfl_xor_f(products[r].x, offset), shfl_xor_f(products[r].y, offset));
        }
        const int row = copies * b + first + r;
        if (multiplies && pair == 0 && row < down_rows) {
            projected[(size_t)token * down_rows + row] = products[r].x + products[r].y;
        }
    }
    grid_barrier(arrived, &sense, blocks, waiter);
    if (b >= parts) {
        return;
    }
    // A token's bottleneck and gates take the place of its columns.
    for (int i = threadIdx_x; works && i < tokens * rank; i += waiter) {
        const int t = i / rank, col = i % rank;
        ((__local float*)(columns + t * FLOAT_QUADS))[col] =
            silu(ldcg_f(projected + (size_t)t * down_rows + col) / copies);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int t = 0; works && t < tokens; ++t) {
        const float gate = floats_gate(held, HC8, rank, columns + t * FLOAT_QUADS);
        if (threadIdx_x % 4 == 0) {
            ((__local float*)(columns + t * FLOAT_QUADS))[rank + at] = gate;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (warp < tokens) {
        __local const float* gates = (__local const float*)(columns + warp * FLOAT_QUADS) + rank;
        float total = 0.0f;
        for (int c = 0; c < copies; ++c) {
            total += normed[32 * (warp * copies + c) + lane] * sigmoid(gates[32 * c + lane]);
        }
        const float value = total / copies;
        mixed[(size_t)warp * dim + 32 * b + lane] = value;
        if (rows != 0) {
            round_group(value, rows + warp * int8_row_bytes(dim), dim, b, lane);
        }
    }
}

// The kernel of hyper_read_floats for up to `MOST` tokens, with its local memory; its arguments are PERSISTENT_READ's.
#define HYPER_READ_FLOATS(name, HC8, COPIES, DIM, RANK, suffix, MOST)                                              \
    KERNEL_OF(32 * FLOAT_WARPS(COPIES) + 32)                                                                       \
    void hyper_read_persistent_##name##_##name##_##COPIES##_##DIM##_##RANK##suffix(                                \
        __global const float* restrict streams, __global const float* restrict weight,                             \
        __global const uint4* restrict down, __global const uint* restrict up,                                     \
        __global const ushort* restrict inject, __global float* projected, __global float* restrict mixed,         \
        __global uchar* restrict rows, __global float* restrict injected, __global uchar* x_row,                   \
        __global float* sums, __global uint* arrived, int down_rows, int blocks, float eps, int tokens) {          \
        /* A thread's registers hold its row of `up`, and a token's columns its bottleneck and gates. */           \
        typedef char fits[RANK <= 32 * FLOAT_GROUPS && RANK + 32 * COPIES <= FLOAT_STEP ? 1 : -1];                 \
        __local uint4 weights[COPIES * FLOAT_ROW_QUADS(HC8, FLOAT_STEP)];                                          \
        __local float4 columns[MOST * FLOAT_QUADS];                                                                \
        __local float factors[MOST * COPIES], normed[MOST * COPIES * 32];                                          \
        hyper_read_floats(streams, weight, down, up, HC8, projected, mixed, rows, sums, arrived, down_rows, blocks, \
                          eps, MOST == 1 ? 1 : tokens, COPIES, DIM, RANK, weights, columns, factors, normed);      \
    }

// Both models' streams through bf16 and HC8 matrices, of a single token and of a few.
HYPER_READ_FLOATS(bf16, false, 4, 2048, 256, , 1)
HYPER_READ_FLOATS(bf16, false, 4, 2560, 320, , 1)
HYPER_READ_FLOATS(bf16, false, 4, 2048, 256, _few, PERSIST_TOKENS)
HYPER_READ_FLOATS(bf16, false, 4, 2560, 320, _few, PERSIST_TOKENS)
HYPER_READ_FLOATS(hc8, true, 4, 2048, 256, , 1)
HYPER_READ_FLOATS(hc8, true, 4, 2560, 320, , 1)
HYPER_READ_FLOATS(hc8, true, 4, 2048, 256, _few, PERSIST_TOKENS)
HYPER_READ_FLOATS(hc8, true, 4, 2560, 320, _few, PERSIST_TOKENS)

// Rows of the router a block of the routed read multiplies, a warp a row, and the threads of the block that
// routes.
#define ROUTE_ROWS 4
#define ROUTE_THREADS 256

// Qwen4-35B-A3B's routed read: a token's hyper_read_persistent of 4 streams of 2048 through 256, then its route
// over the rows of `router`, of float for f32 or ushort for bf16 and read by `value`: 256 experts of which it picks 8,
// the bits of matrix_f32 or matrix_bf16 and route.
#define HYPER_READ_ROUTED(down_name, DOWN, up_name, UP, router_name, Router, value)                                \
    KERNEL_OF(32 * PERSIST_WARPS(4, 256) + 32)                                                                     \
    void hyper_read_routed_##down_name##_##up_name##_4_2048_256_256_8_##router_name(                               \
        __global const float* restrict streams, __global const float* restrict weight,                             \
        __global const Block_##down_name* restrict down, __global const Block_##up_name* restrict up,              \
        __global float* projected, __global float* restrict mixed, __global uchar* restrict rows,                  \
        __global uchar* x_row, __global float* sums, __global uint* arrived,                                       \
        __global const Router* restrict router, __global const float* restrict bias, __global float* logits,       \
        __global uint* ids, __global float* weights, int down_rows, int blocks, float eps) {                       \
        const int DIM = 2048, EXPERTS = 256, USED = 8, ROUTERS = EXPERTS / ROUTE_ROWS;                             \
        const int WAITER = 32 * PERSIST_WARPS(4, 256);                                                             \
        __local struct PersistOne_##down_name##_4_2048_256 shared;                                                 \
        __local float x[2048];                                                                                     \
        __local struct RouteShared route;                                                                          \
        __local bool last;                                                                                         \
        const int b = blockIdx_x, warp = threadIdx_x / 32, lane = LANE;                                            \
        /* The spare blocks warm the router after the read's weights; the read then finds no spare block. */       \
        if (b >= blocks) {                                                                                         \
            __global const uint4* regions[3] = {(__global const uint4*)down, (__global const uint4*)up,            \
                                                (__global const uint4*)router};                                    \
            const size_t quads[3] = {(size_t)down_rows * (4 * DIM / DOWN##_VALUES) * sizeof(Block_##down_name) / 16,\
                                     (size_t)(4 * DIM) * (256 / UP##_VALUES) * sizeof(Block_##up_name) / 16,       \
                                     (size_t)EXPERTS * DIM * sizeof(Router) / 16};                                 \
            warm_l2(regions, quads, 3, blocks, arrived + 1);                                                       \
            return;                                                                                                \
        }                                                                                                          \
        uint sense =                                                                                               \
            read_one_##down_name##_##up_name##_2048(streams, weight, down, up, 0, projected, mixed, rows, 0, x_row,\
                                                    sums, arrived, down_rows, blocks, eps, 1, &shared);            \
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
                logits[ROUTE_ROWS * b + warp] = sum;                                                               \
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
            route_token(logits, bias, ids, weights, EXPERTS, USED, 1, 1.0f, SCORE_SOFTMAX, ROUTE_THREADS, &route); \
        }                                                                                                          \
    }

HYPER_READ_ROUTED(q8_0, Q8_0, q4_k, Q4_K, f32, float, (float))
HYPER_READ_ROUTED(q8_0, Q8_0, q4_k, Q4_K, bf16, ushort, from_bf16)
HYPER_READ_ROUTED(q8_0, Q8_0, q6_k, Q6_K, f32, float, (float))
HYPER_READ_ROUTED(q8_0, Q8_0, q6_k, Q6_K, bf16, ushort, from_bf16)
HYPER_READ_ROUTED(q8_0, Q8_0, q8_0, Q8_0, f32, float, (float))
HYPER_READ_ROUTED(q8_0, Q8_0, q8_0, Q8_0, bf16, ushort, from_bf16)
HYPER_READ_ROUTED(q4_k, Q4_K, q4_k, Q4_K, f32, float, (float))
HYPER_READ_ROUTED(q4_k, Q4_K, q4_k, Q4_K, bf16, ushort, from_bf16)
HYPER_READ_ROUTED(q6_k, Q6_K, q4_k, Q4_K, f32, float, (float))
HYPER_READ_ROUTED(q6_k, Q6_K, q4_k, Q4_K, bf16, ushort, from_bf16)
HYPER_READ_ROUTED(q6_k, Q6_K, q6_k, Q6_K, f32, float, (float))
HYPER_READ_ROUTED(q6_k, Q6_K, q6_k, Q6_K, bf16, ushort, from_bf16)

// Block `blockIdx.x` of `NAME_ROWS` warps, `single_lanes` lanes a row: a single token's products of the rows of
// `w` with its int8 row `x`, as single_products gives them, each added to the token's `copies` streams as
// hyper_write adds a block's output, weighted by 2 sigmoid of the stream's injection, from `rank` on in
// `projected`, over `copies`. The row's lanes, which all hold its sum, share out the streams.
#define HYPER_WRITE_OUT(name, NAME)                                                                                \
    KERNEL void hyper_write_out_##name(__global float* restrict streams, __global const Block_##name* w,           \
                                       __global const uchar* x, __global const float* restrict projected,          \
                                       int rows, int cols, int copies, int rank) {                                 \
        __local int4 staged[1];                                                                                    \
        const int lanes = single_lanes(cols), lane = threadIdx_x % lanes;                                          \
        const int own = (blockIdx_x * NAME##_ROWS + threadIdx_x / 32) * (32 / lanes) + threadIdx_x % 32 / lanes;   \
        const bool writes = own < rows && lane < copies;                                                           \
        /* A lane's first stream and injection load while the product sums. */                                     \
        float before = writes ? streams[(size_t)lane * rows + own] : 0.0f;                                         \
        float injection = writes ? projected[rank + lane] : 0.0f;                                                  \
        int row;                                                                                                   \
        const float sum = single_product_##name(w, x, rows, cols, blockIdx_x, &row, staged);                       \
        for (int copy = lane; writes && copy < copies; copy += lanes) {                                            \
            if (copy != lane) {                                                                                    \
                before = streams[(size_t)copy * rows + own];                                                       \
                injection = projected[rank + copy];                                                                \
            }                                                                                                      \
            const float weight = 2.0f * sigmoid(injection / copies);                                               \
            streams[(size_t)copy * rows + own] = before + sum * weight;                                            \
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

// Values of each sum a thread of a write in parts loads before it sums them.
#define PARTS_LOADS 8

// Adds token `blockIdx.y`'s MoE output to its `copies` streams as hyper_write does, a thread a value: `shared` times
// its gate of `gates`, then its `count` rows of `picked` in order, as add_gated and add_picks sum them.
KERNEL void hyper_write_parts(__global float* restrict streams, __global const float* restrict shared,
                              __global const float* restrict gates, __global const float* restrict picked, int count,
                              __global const float* restrict projected, int dim, int copies, int rank) {
    const size_t token = blockIdx_y;
    const int i = blockIdx_x * blockDim_x + threadIdx_x, j = i % dim, copy = i / dim;
    if (i >= copies * dim) {
        return;
    }
    streams += token * copies * dim;
    picked += token * count * dim;
    // Every load the sums take, up to PARTS_LOADS picks, goes out before the first sum waits on one.
    float picks[PARTS_LOADS];
    for (int k = 0; k < PARTS_LOADS; ++k) {
        picks[k] = k < count ? picked[(size_t)k * dim + j] : 0.0f;
    }
    const float own = shared[token * dim + j], gate = gates[token], before = streams[i];
    const float injection = projected[token * (rank + copies) + rank + copy];
    float out = 0.0f;
    out = fma(gate, own, out);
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

// hyper_write_parts with the token's gate made as shared_gates makes it, from its row of `x` and the weight `gate`, by
// every block of 256 threads.
KERNEL void hyper_write_parts_gating(__global float* restrict streams, __global const float* restrict shared,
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

// Block (token): the gate of the token's shared expert, the sigmoid of its row of `x`, `dim` floats, dotted with
// `weight`, into `gates`; the threads sum as add_gated's do.
KERNEL void shared_gates(__global const float* restrict x, __global const float* restrict weight,
                         __global float* restrict gates, int dim) {
    __local float partial[32];
    const size_t row = (size_t)blockIdx_x * dim;
    float dot = 0.0f;
    for (int j = threadIdx_x; j < dim; j += blockDim_x) {
        dot = fma(x[row + j], weight[j], dot);
    }
    const float gate = sigmoid(block_sum(dot, partial));
    if (threadIdx_x == 0) {
        gates[blockIdx_x] = gate;
    }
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
