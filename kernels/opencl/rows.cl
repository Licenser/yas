// Kernels over rows of floats that any model runs: norms, gathers and sums of rows, and the routing
// and activation of experts.

#include "common.h"
#include "given.h"
#include "route.h"
#include "stream_parts.h"

// A work-item's sum of the squares of its share of the `n` floats at `from`, each once, in order.
inline float own_squares(__global const float* from, int n) {
    float squares = 0.0f;
    for (int at = threadIdx_x; at < n; at += NORM_LOADS * blockDim_x) {
        float ahead[NORM_LOADS];
        for (int k = 0; k < NORM_LOADS; ++k) {
            const int j = at + k * blockDim_x;
            ahead[k] = j < n ? from[j] : 0.0f;
        }
        for (int k = 0; k < NORM_LOADS; ++k) {
            if (at + k * blockDim_x >= n) {
                break;
            }
            squares = fma(ahead[k], ahead[k], squares);
        }
    }
    return squares;
}

// own_squares in a wide sum, in which a float's square is exact.
inline wide own_squares_wide(__global const float* from, int n) {
    wide squares = WIDE_ZERO;
    for (int at = threadIdx_x; at < n; at += NORM_LOADS * blockDim_x) {
        float ahead[NORM_LOADS];
        for (int k = 0; k < NORM_LOADS; ++k) {
            const int j = at + k * blockDim_x;
            ahead[k] = j < n ? from[j] : 0.0f;
        }
        for (int k = 0; k < NORM_LOADS; ++k) {
            if (at + k * blockDim_x >= n) {
                break;
            }
            squares = wide_add(squares, ahead[k]);
        }
    }
    return squares;
}

// Block (row, part): scales the row at `x`, `n` floats, to a root mean square of one, then by its `n`
// floats of `weight`, which the rows take `groups` parts of in turn, into the rows at `out`. Where
// `as_host` the squares are summed wider than a float and rounded as the host does. Unless `rows`
// is null, each `groups` rows also go there as one int8 row, `n` a multiple of 32. A block writes
// every gridDim.y-th stretch of blockDim.x values from its part on, having summed the whole row, so
// a row's values are the same in any number of parts; `out` may be `x` where a row is one part.
KERNEL void norm_rows(ulong x, ulong out, __global const float* weight, int n, int groups, float eps,
                      int as_host, __global uchar* rows) {
    __local float partial[32];
    __local wide wide_partial[32];
    __local float shared_factor;
    const size_t row = blockIdx_x;
    __global const float* from = (__global const float*)x + row * n;
    __global float* to = (__global float*)out;
    __global const float* by = weight + (row % groups) * n;
    const int first = blockIdx_y * blockDim_x + threadIdx_x;
    float value = 0.0f, scale = 0.0f;
    if (first < n) {
        value = from[first];
        scale = by[first];
    }
    // Each kind of sum has a loop without the other's.
    float factor;
    if (as_host) {
        factor = host_factor(own_squares_wide(from, n), n, eps, wide_partial, &shared_factor);
    } else {
        factor = rsqrt(last_sum(own_squares(from, n), partial) / n + eps);
    }
    const int cols = groups * n;
    __global uchar* int8_row = rows == 0 ? 0 : rows + row / groups * int8_row_bytes(cols);
    for (int j = first; j < n; j += gridDim_y * blockDim_x) {
        if (j > first) {
            value = from[j];
            scale = by[j];
        }
        const float scaled = fmul_rn(scale, fmul_rn(value, factor));
        to[row * n + j] = scaled;
        if (int8_row != 0) {
            round_group(scaled, int8_row, cols, ((int)(row % groups) * n + j) / 32, threadIdx_x % 32);
        }
    }
}

// Block (row, part): moves the row of `x`, `n` floats, to a mean of zero, scales it to a variance of one, then by
// its `n` floats of `weight`, and adds those of `bias`, into `out`; the int8 rows and the parts are as in norm_rows.
KERNEL void layer_norm_rows(__global const float* x, __global float* out, __global const float* weight,
                            __global const float* bias, int n, float eps, __global uchar* rows) {
    __local float partial[32];
    const size_t row = blockIdx_x;
    __global const float* from = x + row * n;
    float sum = 0.0f;
    for (int j = threadIdx_x; j < n; j += blockDim_x) {
        sum += from[j];
    }
    const float mean = block_sum(sum, partial) / n;
    float squares = 0.0f;
    for (int j = threadIdx_x; j < n; j += blockDim_x) {
        const float value = from[j] - mean;
        squares = fma(value, value, squares);
    }
    const float factor = rsqrt(block_sum(squares, partial) / n + eps);
    for (int j = blockIdx_y * blockDim_x + threadIdx_x; j < n; j += gridDim_y * blockDim_x) {
        const float value = (from[j] - mean) * factor * weight[j] + bias[j];
        out[row * n + j] = value;
        if (rows != 0) {
            round_group(value, rows + row * int8_row_bytes(n), n, j / 32, threadIdx_x % 32);
        }
    }
}

// Block (row): takes the row of `x`, `n` floats, back towards its row of `before`. Of what lies between them it keeps the
// sigmoid of `bias` and the product of `weight` with the row before, scaled to a root mean square of one.
KERNEL void keep_shares(__global const float* before, __global float* x, __global const float* weight, float bias, int n,
                        float eps) {
    __local float partial[32];
    const size_t row = blockIdx_x;
    __global const float* from = before + row * n;
    float squares = 0.0f, product = 0.0f;
    for (int j = threadIdx_x; j < n; j += blockDim_x) {
        const float value = from[j];
        squares = fma(value, value, squares);
        product = fma(value, weight[j], product);
    }
    const float factor = rsqrt(block_sum(squares, partial) / n + eps);
    const float share = 1.0f / (1.0f + exp(-(block_sum(product, partial) * factor + bias)));
    for (int j = threadIdx_x; j < n; j += blockDim_x) {
        __global float* to = x + row * n + j;
        *to = fma(share, *to - from[j], from[j]);
    }
}

// Writes the `values` of `row`, a thread's neighbours from value `at` of its `width` on, a warp a run of 128, to each
// place that is not null: as floats, as f16, and as int8 rows rounded plainly and rotated. Where `taken` is given, a
// row is rounded only by the Rounding it names there.
inline void write_row(float4 values, size_t row, int at, int width, __global float* floats, __global ushort* halves,
                      __global uchar* plain, __global uchar* rotated, __global const uint* taken) {
    const size_t first = row * width + at;
    if (floats != 0 && at < width) {
        vstore4(values, 0, floats + first);
    }
    if (halves != 0 && at < width) {
        vstore4((ushort4)(f2h(values.x), f2h(values.y), f2h(values.z), f2h(values.w)), 0, halves + first);
    }
    const size_t bytes = row * int8_row_bytes(width);
    if (plain != 0 && (taken == 0 || taken[row] == PLAIN)) {
        round_groups(values, plain + bytes, width, at, LANE);
    }
    if (rotated != 0 && (taken == 0 || taken[row] == ROTATED)) {
        round_groups(rotate_run(values, LANE), rotated + bytes, width, at, LANE);
    }
}

// The most residual streams a token has.
#define MOST_STREAMS 8

// The sums of the four floats from `j` on of `count` streams of `n` floats in `from`, each times its float of `by`.
// TODO: time bodies made for each count of streams on an Arc card, as the CUDA kernels have them.
inline float4 stream_sums(__global const float* from, const float* by, int count, int n, int j) {
    float4 sums = (float4)(0.0f);
    for (int c = 0; c < count; ++c) {
        sums = fma((float4)(by[c]), vload4(0, from + (size_t)c * n + j), sums);
    }
    return sums;
}

// Steps through its token's row whose sums a thread keeps from their norm to their write.
#define KEPT_SUMS 4

// A read of a token's `count` streams of `n` floats, a multiple of 4, on a block of whole warps, a thread four
// neighbours a step: their sums, each stream times its float of `by`.
struct Reading {
    float by[MOST_STREAMS];
    float4 kept[KEPT_SUMS];
    float squares;
};

inline void begin_reading(struct Reading* read, __global const float* weights, int count) {
    #pragma unroll
    for (int c = 0; c < MOST_STREAMS; ++c) {
        read->by[c] = c < count ? weights[c] : 0.0f;
    }
    read->squares = 0.0f;
}

// Takes in the thread's `sums` at step `step`.
inline void take_sums(struct Reading* read, float4 sums, int step) {
    read->squares += dot(sums, sums);
    if (step < KEPT_SUMS) {
        read->kept[step] = sums;
    }
}

// Norms the sums by the `n` floats of `norm` and writes the token's row where write_row does, in every `parts`-th step
// from step `part` on; those past the steps kept are summed again from the token's streams at `from`.
inline void write_reading(const struct Reading* read, __global const float* from, __global const float* norm,
                          size_t token, int count, int n, float eps, int part, int parts, __local float* partial,
                          __global float* floats, __global ushort* halves, __global uchar* plain,
                          __global uchar* rotated) {
    const int first = threadIdx_x * NEIGHBOURS, stretch = blockDim_x * NEIGHBOURS;
    const float factor = rsqrt(block_sum(read->squares, partial) / n + eps);
    for (int step = part; step * stretch < n; step += parts) {
        const int j = first + step * stretch;
        float4 values = (float4)(0.0f);
        if (j < n) {
            values = step < KEPT_SUMS ? read->kept[step] : stream_sums(from, read->by, count, n, j);
            values = fmul4_rn(fmul4_rn(values, factor), vload4(0, norm + j));
        }
        write_row(values, token, j, n, floats, halves, plain, rotated, 0);
    }
}

// Block (token, part), a thread four neighbours of the row: sums the token's `count` streams of `n` floats, a multiple
// of 4, which lie one after another in `streams`, each times its float of `weights`, and norms the sum by the `n` floats
// of `norm` as norm_rows does, its squares summed in float; the row goes where write_row writes it, the parts are as
// there.
KERNEL void read_streams(__global const float* streams, __global const float* weights, __global const float* norm,
                         int count, int n, float eps, __global float* floats, __global ushort* halves,
                         __global uchar* plain, __global uchar* rotated) {
    __local float partial[32];
    const size_t token = blockIdx_x;
    const int first = threadIdx_x * NEIGHBOURS, stretch = blockDim_x * NEIGHBOURS;
    __global const float* from = streams + token * count * n;
    struct Reading read;
    begin_reading(&read, weights, count);
    for (int step = 0; first + step * stretch < n; ++step) {
        take_sums(&read, stream_sums(from, read.by, count, n, first + step * stretch), step);
    }
    write_reading(&read, from, norm, token, count, n, eps, blockIdx_y, gridDim_y, partial, floats, halves, plain,
                  rotated);
}

// The most streams that read_few_streams takes, which it loads three steps of at once, and the most steps it keeps.
#define FEW_STREAMS 3
#define STEPS_AT_ONCE 3
#define MOST_STEPS 6

// Block (token, part): the row of read_streams from up to FEW_STREAMS streams, its first `steps` steps and their norm
// loaded before the block's sum.
inline void read_few_streams(const int steps, __global const float* streams, __global const float* weights,
                             __global const float* norm, int count, int n, float eps, __local float* partial,
                             __global float* floats, __global ushort* halves, __global uchar* plain,
                             __global uchar* rotated) {
    const size_t token = blockIdx_x;
    const int first = threadIdx_x * NEIGHBOURS, stretch = blockDim_x * NEIGHBOURS;
    const int part = blockIdx_y, parts = gridDim_y;
    __global const float* from = streams + token * count * n;
    float by[FEW_STREAMS], squares = 0.0f;
    float4 kept[MOST_STEPS], scales[MOST_STEPS];
    #pragma unroll
    for (int c = 0; c < FEW_STREAMS; ++c) {
        by[c] = c < count ? weights[c] : 0.0f;
    }
    #pragma unroll
    for (int step = 0; step < steps; step += STEPS_AT_ONCE) {
        float4 held[STEPS_AT_ONCE][FEW_STREAMS];
        #pragma unroll
        for (int i = 0; i < STEPS_AT_ONCE; ++i) {
            const int j = first + (step + i) * stretch;
            #pragma unroll
            for (int c = 0; c < FEW_STREAMS; ++c) {
                held[i][c] = c < count && j < n ? vload4(0, from + (size_t)c * n + j) : (float4)(0.0f);
            }
            scales[step + i] = (step + i) % parts == part && j < n ? vload4(0, norm + j) : (float4)(0.0f);
        }
        #pragma unroll
        for (int i = 0; i < STEPS_AT_ONCE; ++i) {
            float4 sums = (float4)(0.0f);
            #pragma unroll
            for (int c = 0; c < FEW_STREAMS; ++c) {
                if (c < count) {
                    sums = fma((float4)(by[c]), held[i][c], sums);
                }
            }
            squares += dot(sums, sums);
            kept[step + i] = sums;
        }
    }
    for (int j = first + steps * stretch; j < n; j += stretch) {
        const float4 sums = stream_sums(from, by, count, n, j);
        squares += dot(sums, sums);
    }
    const float factor = rsqrt(block_sum(squares, partial) / n + eps);
    #pragma unroll
    for (int step = 0; step < steps; ++step) {
        if (step % parts == part && step * stretch < n) {
            const float4 values = fmul4_rn(fmul4_rn(kept[step], factor), scales[step]);
            write_row(values, token, first + step * stretch, n, floats, halves, plain, rotated, 0);
        }
    }
    for (int step = steps; step * stretch < n; ++step) {
        const int j = first + step * stretch;
        if (step % parts == part) {
            const float4 sums = j < n ? stream_sums(from, by, count, n, j) : (float4)(0.0f);
            const float4 scale = j < n ? vload4(0, norm + j) : (float4)(0.0f);
            write_row(fmul4_rn(fmul4_rn(sums, factor), scale), token, j, n, floats, halves, plain, rotated, 0);
        }
    }
}

// read_few_streams into each form, and into floats alone.
#define FEW_STREAMS_READS(STEPS)                                                                                 \
    KERNEL void read_few_streams_##STEPS(__global const float* streams, __global const float* weights,           \
                                         __global const float* norm, int count, int n, float eps,                \
                                         __global float* floats, __global ushort* halves, __global uchar* plain, \
                                         __global uchar* rotated) {                                              \
        __local float partial[32];                                                                               \
        read_few_streams(STEPS, streams, weights, norm, count, n, eps, partial, floats, halves, plain, rotated); \
    }                                                                                                            \
    KERNEL void read_few_streams_floats_##STEPS(__global const float* streams, __global const float* weights,    \
                                                __global const float* norm, int count, int n, float eps,         \
                                                __global float* floats) {                                        \
        __local float partial[32];                                                                               \
        read_few_streams(STEPS, streams, weights, norm, count, n, eps, partial, floats, 0, 0, 0);                \
    }
FEW_STREAMS_READS(3)
FEW_STREAMS_READS(6)

// Replaces each of a token's `count` streams of `n` floats, an even number, which lie one after another in `streams`, by
// the sum of them all and of the token's row of `update`, by the stream's `count + 1` floats of `weights`. A thread two
// neighbours of the `floats` of `update`.
KERNEL void write_streams(__global float* streams, __global const float* update, __global const float* weights,
                          int count, int n, ulong floats) {
    const size_t i = ((size_t)blockIdx_x * blockDim_x + threadIdx_x) * 2;
    if (i >= floats) {
        return;
    }
    __global float* at = streams + i / n * count * n + i % n;
    float2 held[MOST_STREAMS];
    #pragma unroll
    for (int c = 0; c < MOST_STREAMS; ++c) {
        held[c] = c < count ? vload2(0, at + (size_t)c * n) : (float2)(0.0f);
    }
    const float2 added = vload2(0, update + i);
    for (int to = 0; to < count; ++to) {
        __global const float* by = weights + to * (count + 1);
        float2 sum = by[count] * added;
        for (int c = 0; c < count; ++c) {
            sum = fma((float2)(by[c]), held[c], sum);
        }
        vstore2(sum, 0, at + (size_t)to * n);
    }
}

// Block (token, part): as write_streams of `update`, a token's `rows` of `beside` added in order, into `written`, and
// read_streams there once or twice. A block stores every gridDim.y-th step, so `written` is `streams` only where a token
// is one block.
KERNEL void write_and_read_streams(ulong streams, ulong written, __global const float* update,
                                   __global const float* beside, int rows, __global const float* turns, int count, int n,
                                   __global const float* weights, __global const float* norm, float eps,
                                   __global float* floats, __global ushort* halves, __global uchar* plain,
                                   __global uchar* rotated, __global const float* other_weights,
                                   __global const float* other_norm, float other_eps, __global float* other_floats,
                                   __global ushort* other_halves, __global uchar* other_plain,
                                   __global uchar* other_rotated) {
    __local float partial[32];
    const size_t token = blockIdx_x;
    const int part = blockIdx_y, parts = gridDim_y;
    const int first = threadIdx_x * NEIGHBOURS, stretch = blockDim_x * NEIGHBOURS;
    __global const float* from = (__global const float*)streams + token * count * n;
    __global float* into = (__global float*)written + token * count * n;
    struct Reading read, other;
    begin_reading(&read, weights, count);
    begin_reading(&other, other_weights, other_weights == 0 ? 0 : count);
    for (int step = 0; first + step * stretch < n; ++step) {
        const int j = first + step * stretch;
        float4 held[MOST_STREAMS];
        #pragma unroll
        for (int c = 0; c < MOST_STREAMS; ++c) {
            held[c] = c < count ? vload4(0, from + (size_t)c * n + j) : (float4)(0.0f);
        }
        float4 added = vload4(0, update + token * n + j);
        // TODO: load several rows at once, as the CUDA kernel does, timed on an Arc card.
        for (int row = 0; row < rows; ++row) {
            added = fadd4_rn(added, vload4(0, beside + (token * rows + row) * n + j));
        }
        float4 sums = (float4)(0.0f), other_sums = (float4)(0.0f);
        // TODO: load a write's weights once before the steps, as the CUDA kernel does, timed on an Arc card.
        for (int to = 0; to < count; ++to) {
            __global const float* by = turns + to * (count + 1);
            float4 turned = fmul4_rn((float4)(by[count]), added);
            for (int c = 0; c < count; ++c) {
                turned = fma((float4)(by[c]), held[c], turned);
            }
            if (step % parts == part) {
                vstore4(turned, 0, into + (size_t)to * n + j);
            }
            sums = fma((float4)(read.by[to]), turned, sums);
            other_sums = fma((float4)(other.by[to]), turned, other_sums);
        }
        take_sums(&read, sums, step);
        take_sums(&other, other_sums, step);
    }
    write_reading(&read, into, norm, token, count, n, eps, part, parts, partial, floats, halves, plain, rotated);
    if (other_weights != 0) {
        write_reading(&other, into, other_norm, token, count, n, other_eps, part, parts, partial, other_floats,
                      other_halves, other_plain, other_rotated);
    }
}

// Copies the `count` rows of `from` that `rows` names, `width` words of 4 bytes each, into `to` in
// the list's order. A thread a word.
KERNEL void gather_rows(__global const uint* from, __global const uint* rows, __global uint* to, int count,
                        int width) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < (size_t)count * width) {
        to[i] = from[(size_t)rows[i / width] * width + i % width];
    }
}

// Copies the `picks` words of `ids`, those of `weights` and the `n` of `rows` one after another to `to`, which may lie in
// the host's memory. A thread a word.
KERNEL void picks_and_rows(__global const uint* ids, __global const uint* weights, __global const uint* rows, int picks,
                           int n, __global uint* to) {
    const int i = blockIdx_x * blockDim_x + threadIdx_x, row = i - 2 * picks;
    if (row < n) {
        to[i] = row >= 0 ? rows[row] : i < picks ? ids[i] : weights[i - picks];
    }
}

// Copies each row of `from`, `width` floats, to `copies` rows of `to` one after another, `n` floats
// in all. A thread a float of `to`.
KERNEL void repeat_rows(__global const float* from, __global float* to, int width, int copies, ulong n) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < n) {
        to[i] = from[i / width / copies * width + i % width];
    }
}

// Adds each of the `count` rows of `from` to the row of `to` that `rows` names; no two name the
// same row. A thread a float.
KERNEL void scatter_add_rows(__global const float* from, __global const uint* rows, __global float* to,
                             int count, int width) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < (size_t)count * width) {
        __global float* at = to + (size_t)rows[i / width] * width + i % width;
        *at = fadd_rn(*at, from[i]);
    }
}

// Block (token), a thread an expert, `experts` at most blockDim.x: writes the token's `used` experts
// of the highest biased score, the lower index first on ties, highest first, each weighed by its
// score, normalized to sum to one when `normalize` and more than one is used, times `scale`.
// `score_by` is a Score.
KERNEL void route(__global const float* logits, __global const float* bias, __global uint* ids,
                  __global float* weights, int experts, int used, int normalize, float scale, int score_by) {
    __local struct RouteShared shared;
    const size_t token = blockIdx_x;
    route_token(logits + token * experts, bias, ids + token * used, weights + token * used, experts, used,
                normalize, scale, score_by, blockDim_x, &shared);
}

// As `route`, under a bonus that lifts the experts `on` cards by `share` of the range of a token's values.
KERNEL void route_steered(__global const float* logits, __global const float* bias, __global uint* ids,
                          __global float* weights, int experts, int used, int normalize, float scale, int score_by,
                          float share, struct OnCards on) {
    __local struct SteeredShared shared;
    const size_t token = blockIdx_x;
    route_steered_token(logits + token * experts, bias, ids + token * used, weights + token * used, experts, used,
                        normalize, scale, score_by, share, on, blockDim_x, &shared);
}

// Picks a thread of `add_picks` loads at once.
#define PICKS_AHEAD 8

// Adds a token's rows of `from` in order to its row of `to`: those that `PICK` gives for each of
// `per_token` places a token; one past `count` ends them.
#define ADD_PICKED(PICK)                                                                                           \
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;                                                \
    if (i >= (size_t)tokens * width) {                                                                             \
        return;                                                                                                    \
    }                                                                                                              \
    const size_t token = i / width, column = i % width;                                                            \
    float sum = to[i];                                                                                             \
    bool more = true;                                                                                              \
    for (int first = 0; first < per_token && more; first += PICKS_AHEAD) {                                         \
        uint rows[PICKS_AHEAD];                                                                                    \
        float ahead[PICKS_AHEAD];                                                                                  \
        for (int k = 0; k < PICKS_AHEAD; ++k) {                                                                    \
            rows[k] = first + k < per_token ? PICK(token * per_token + first + k) : ~0u;                           \
        }                                                                                                          \
        for (int k = 0; k < PICKS_AHEAD; ++k) {                                                                    \
            const bool in = rows[k] < (uint)count;                                                                 \
            ahead[k] = in ? from[(size_t)rows[k] * width + column] : 0.0f;                                         \
        }                                                                                                          \
        for (int k = 0; k < PICKS_AHEAD; ++k) {                                                                    \
            more = more && rows[k] < (uint)count;                                                                  \
            if (more) {                                                                                            \
                sum = fadd_rn(sum, ahead[k]);                                                                      \
            }                                                                                                      \
        }                                                                                                          \
    }                                                                                                              \
    to[i] = sum;

// ADD_PICKED by `picks`, which lie in memory.
KERNEL void add_picks(__global const float* from, __global const uint* picks, __global float* to,
                      int per_token, int count, int width, int tokens) {
#define SENT_PICK(at) picks[at]
    ADD_PICKED(SENT_PICK)
#undef SENT_PICK
}

// ADD_PICKED by the picks of `given`.
KERNEL void add_given_picks(__global const float* from, GivenOrder given, __global float* to, int per_token,
                            int count, int width, int tokens) {
#define GIVEN_PICK(at) (given.picks[at] == NO_PICK ? ~0u : (uint)given.picks[at])
    ADD_PICKED(GIVEN_PICK)
#undef GIVEN_PICK
}
#undef ADD_PICKED

// Block (token): adds up the token's `each` rows of `from`, `n` floats each, one after another's, norms the sum by the `n`
// floats of `weight` as norm_rows does, its squares summed in float, and writes it as write_row does. `n` a multiple of 4.
KERNEL void norm_sums(__global const float* from, int each, __global const float* weight, int n, float eps,
                      __global float* floats, __global ushort* halves, __global uchar* plain, __global uchar* rotated,
                      __local float* sums) {
    __local float partial[32];
    const size_t token = blockIdx_x;
    const int first = threadIdx_x * NEIGHBOURS, step = blockDim_x * NEIGHBOURS;
    from += token * each * n;
    for (int at = first; at < n; at += step) {
        float4 sum = (float4)(0.0f);
        for (int row = 0; row < each; ++row) {
            sum += load_neighbours(from + (size_t)row * n, n, at);
        }
        vstore4(sum, 0, sums + at);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float squares = 0.0f;
    for (int at = threadIdx_x; at < n; at += blockDim_x) {
        squares = fma(sums[at], sums[at], squares);
    }
    const float factor = rsqrt(block_sum(squares, partial) / n + eps);
    // Past the row's end too, as each warp rounds together.
    for (int at = first; at / step * step < n; at += step) {
        const float4 values = at < n ? load_neighbours(weight, n, at) * (vload4(0, sums + at) * factor) : (float4)(0.0f);
        write_row(values, token, at, n, floats, halves, plain, rotated, 0);
    }
}

// The first of its four values that a thread of an activation takes of its row.
inline int activated_at(void) {
    return (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
}

// A thread's values of `row`: `weight` times silu(gate) * up, the two clamped to `limit` when it is positive.
inline float4 gated_values(__global const float* gate, __global const float* up, size_t row, float weight, int hidden,
                           float limit) {
    const float4 gates = load_neighbours(gate + row * hidden, hidden, activated_at());
    const float4 ups = load_neighbours(up + row * hidden, hidden, activated_at());
    return gate_neighbours(gates, ups, weight, limit);
}

// A thread's values of `row`: `weight` times the square of `limit * tanh(x / limit)` where it is positive, else zero.
inline float4 squared_values(__global const float* x, size_t row, float weight, int hidden, float limit) {
    float values[NEIGHBOURS];
    vstore4(load_neighbours(x + row * hidden, hidden, activated_at()), 0, values);
    for (int k = 0; k < NEIGHBOURS; ++k) {
        const float kept = values[k] > 0.0f ? fmul_rn(limit, tanh(fdiv_rn(values[k], limit))) : 0.0f;
        values[k] = fmul_rn(weight, fmul_rn(kept, kept));
    }
    return vload4(0, values);
}

// Block (row, 1,024 values): each of a row's `hidden` values, a multiple of 4, becomes its row's weight times
// silu(gate) * up, the two clamped to `limit` when it is positive, written as write_row does, the floats in
// place of the gate where `in_place`. Unless `named` is null, the rows are those it names.
// TODO: activate in the launch of a prompt's expert products, as `int8_grouped_<type>_128_squared` does on CUDA.
KERNEL void activate(__global float* gate, __global const float* up, __global const float* weights, int hidden,
                     float limit, int in_place, __global ushort* halves, __global uchar* plain,
                     __global uchar* rotated, __global const uint* taken, __global const uint* named) {
    const size_t row = named != 0 ? named[blockIdx_x] : blockIdx_x;
    const float4 values = gated_values(gate, up, row, weights[row], hidden, limit);
    write_row(values, row, activated_at(), hidden, in_place ? gate : 0, halves, plain, rotated, taken);
}

// As activate, each row's weight and Rounding those of `given`.
KERNEL void activate_given(__global float* gate, __global const float* up, GivenRows given, int hidden, float limit,
                           int in_place, __global ushort* halves, __global uchar* plain, __global uchar* rotated) {
    const size_t row = blockIdx_x;
    const uint taken = given.taken[row];
    const float4 values = gated_values(gate, up, row, given.weights[row], hidden, limit);
    write_row(values, row, activated_at(), hidden, in_place ? gate : 0, halves, taken == ROTATED ? 0 : plain,
              taken == PLAIN ? 0 : rotated, 0);
}

// As activate, each value x becoming its row's weight times the square of `limit * tanh(x / limit)` where it is
// positive, else zero.
KERNEL void activate_squared(__global float* x, __global const float* weights, int hidden, float limit,
                             int in_place, __global ushort* halves, __global uchar* plain,
                             __global uchar* rotated, __global const uint* taken, __global const uint* named) {
    const size_t row = named != 0 ? named[blockIdx_x] : blockIdx_x;
    const float4 values = squared_values(x, row, weights[row], hidden, limit);
    write_row(values, row, activated_at(), hidden, in_place ? x : 0, halves, plain, rotated, taken);
}

// As activate_squared, each row's weight and Rounding those of `given`.
KERNEL void activate_squared_given(__global float* x, GivenRows given, int hidden, float limit, int in_place,
                                   __global ushort* halves, __global uchar* plain, __global uchar* rotated) {
    const size_t row = blockIdx_x;
    const uint taken = given.taken[row];
    const float4 values = squared_values(x, row, given.weights[row], hidden, limit);
    write_row(values, row, activated_at(), hidden, in_place ? x : 0, halves, taken == ROTATED ? 0 : plain,
              taken == PLAIN ? 0 : rotated, 0);
}

// Adds `from` to `to`, `n` floats, in place.
KERNEL void add(__global float* to, __global const float* from, ulong n) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < n) {
        to[i] = fadd_rn(to[i], from[i]);
    }
}

// A logit's key for the largest of a row, the lowest index among equals: its value's order in the
// high half, the index's complement in the low; zero, which every key beats, for a NaN and minus
// infinity, which never win.
inline ulong likeliest_key(float value, uint index) {
    if (!(value > -INFINITY)) {
        return 0ul;
    }
    const uint bits = value == 0.0f ? 0u : as_uint(value);
    const uint order = (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
    return ((ulong)order << 32) | ~index;
}

// Block (part, row): adds `bias`, unless it is null, to the row's logits its part holds, `n` a row,
// in place, and raises the row's `best`, which starts at zero, to the largest of their keys, as
// likeliest_key makes them. Blocks of 256 threads.
KERNEL void likeliest(__global float* restrict logits, __global const float* restrict bias, int n,
                      __global ulong* best) {
    __local ulong most[256];
    __global float* row = logits + (size_t)blockIdx_y * n;
    ulong key = 0ul;
    for (int i = blockIdx_x * blockDim_x + threadIdx_x; i < n; i += gridDim_x * blockDim_x) {
        float value = row[i];
        if (bias != 0) {
            value = fadd_rn(value, bias[i]);
            row[i] = value;
        }
        key = max(key, likeliest_key(value, (uint)i));
    }
    most[threadIdx_x] = key;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = blockDim_x / 2; step > 0; step /= 2) {
        if (threadIdx_x < step) {
            most[threadIdx_x] = max(most[threadIdx_x], most[threadIdx_x + step]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (threadIdx_x == 0 && most[0] != 0ul) {
        atom_max((volatile __global ulong*)(best + blockIdx_y), most[0]);
    }
}

// The logits a thread of find_likeliest holds at most, the warps that call it, and the most tokens they pick of a part.
#define LIKELIEST_HELD 16
#define LIKELIEST_WARPS 8
#define MOST_LIKELIEST 128

// The highest key of the logits `order` of a thread, the j-th at `first + step * j` of its row, and in `at` which.
inline ulong own_highest(const uint* order, int first, int step, int* at) {
    uint own = 0u;
    *at = 0;
    for (int j = 0; j < LIKELIEST_HELD; ++j) {
        *at = order[j] > own ? j : *at;
        own = max(own, order[j]);
    }
    return own == 0u ? 0ul : (ulong)own << 32 | ~(uint)(first + step * *at);
}

// Has a block of LIKELIEST_WARPS warps write the keys of the `most` likeliest of the logits its part of
// `row` holds, `n` in all, to `found`, highest first and zeros past the last; as likeliest_key makes
// them. A round finds one key. `highest_of` holds two rounds' keys of the warps.
inline void find_likeliest(__global const float* row, int n, int most, __local ulong* highest_of,
                           __local ulong* found) {
    const int thread = threadIdx_x;
    const int first = blockIdx_x * blockDim_x + thread, step = gridDim_x * blockDim_x;
    uint order[LIKELIEST_HELD];
    for (int j = 0; j < LIKELIEST_HELD; ++j) {
        const int i = first + step * j;
        order[j] = (uint)(likeliest_key(i < n ? row[i] : -INFINITY, 0u) >> 32);
    }
    int own_at;
    ulong own = own_highest(order, first, step, &own_at);
    for (int round = 0; round < most; ++round) {
        const ulong highest = warp_max_ul(own);
        // This round's lie beside those of the round before, which slower threads may still read.
        __local ulong* round_of = highest_of + round % 2 * LIKELIEST_WARPS;
        if (LANE == 0) {
            round_of[WARP] = highest;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        ulong top = 0ul;
        for (int w = 0; w < LIKELIEST_WARPS; ++w) {
            top = max(top, round_of[w]);
        }
        if (thread == 0) {
            found[round] = top;
        }
        if (own == top) {
            for (int j = 0; j < LIKELIEST_HELD; ++j) {
                order[j] = j == own_at ? 0u : order[j];
            }
            own = own_highest(order, first, step, &own_at);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Block (part, row): the keys of the `most` likeliest of the logits its part of the row holds, `n` a
// row, as find_likeliest gives them, into its place in `keys`. Blocks of 256 threads.
KERNEL void part_likeliest(__global const float* restrict logits, int n, int most,
                           __global ulong* restrict keys) {
    __local ulong highest_of[2 * LIKELIEST_WARPS];
    __local ulong found[MOST_LIKELIEST];
    find_likeliest(logits + (size_t)blockIdx_y * n, n, most, highest_of, found);
    if (threadIdx_x < most) {
        keys[((size_t)blockIdx_y * gridDim_x + blockIdx_x) * most + threadIdx_x] = found[threadIdx_x];
    }
}

// The ids that a block of candidate_rows picks.
#define CANDIDATES 8

// Block of 256 threads: the keys of the CANDIDATES likeliest of the `n` logits its part holds, as
// find_likeliest gives them, into its place in `keys`, and their rows of `from`, `width` bytes each, an
// even count, into its place in `to`, a zero key's from the first row.
KERNEL void candidate_rows(__global const float* restrict logits, int n, __global const ushort* restrict from,
                           __global ushort* restrict to, int width, __global ulong* restrict keys) {
    __local ulong highest_of[2 * LIKELIEST_WARPS];
    __local ulong found[CANDIDATES];
    find_likeliest(logits, n, CANDIDATES, highest_of, found);
    const size_t place = (size_t)blockIdx_x * CANDIDATES;
    if (threadIdx_x < CANDIDATES) {
        keys[place + threadIdx_x] = found[threadIdx_x];
    }
    width /= 2;
    for (int c = 0; c < CANDIDATES; ++c) {
        __global const ushort* row = from + (found[c] == 0ul ? 0u : ~(uint)found[c]) * (size_t)width;
        for (int i = threadIdx_x; i < width; i += blockDim_x) {
            to[(place + c) * width + i] = row[i];
        }
    }
}

// The logit of a key that likeliest_key made, but for zero.
inline float likeliest_value(ulong key) {
    const uint order = (uint)(key >> 32);
    return as_float((order & 0x80000000u) != 0u ? order ^ 0x80000000u : ~order);
}

// Blocks of 256 threads: the first writes to `pick` which is the likeliest of the `later` ids after the
// first `n` and of the candidates that candidate_rows named in `keys`, by their logits in `exact` in that
// order, all ones where none is finite; each writes behind it its part of sum exp(logit - that one's) over
// all the ids, the others' logits in `logits`.
KERNEL void likeliest_candidate(__global const float* restrict logits, int n, __global const ulong* restrict keys,
                                __global const float* restrict exact, int later, __global uint* restrict pick) {
    __local ulong highest_of[LIKELIEST_WARPS];
    __local float partial[32];
    const int thread = threadIdx_x, named = later + gridDim_x * CANDIDATES;
    ulong top = 0ul;
    for (int i = thread; i < named; i += blockDim_x) {
        const ulong key = i < later ? ~0ul - (ulong)(n + i) : keys[i - later];
        top = key == 0ul ? top : max(top, likeliest_key(exact[i], ~(uint)key));
    }
    top = warp_max_ul(top);
    if (LANE == 0) {
        highest_of[WARP] = top;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int w = 0; w < LIKELIEST_WARPS; ++w) {
        top = max(top, highest_of[w]);
    }
    const float highest = top == 0ul ? 0.0f : likeliest_value(top);
    const int place = blockIdx_x * CANDIDATES;
    float sum = 0.0f;
    for (int i = blockIdx_x * blockDim_x + thread; i < n + later; i += gridDim_x * blockDim_x) {
        float value = i < n ? logits[i] : exact[i - n];
        for (int c = 0; c < CANDIDATES; ++c) {
            value = ~(uint)keys[place + c] == (uint)i ? exact[later + place + c] : value;
        }
        if (value > -INFINITY) {
            sum += exp(value - highest);
        }
    }
    sum = block_sum(sum, partial);
    if (thread == 0) {
        pick[1 + blockIdx_x] = as_uint(sum);
        if (blockIdx_x == 0) {
            pick[0] = top == 0ul ? ~0u : ~(uint)top;
        }
    }
}

// Block (part, row), 256 threads: its part of sum exp(logit - logit[best]) into `shares`, summed in
// order on the host.
KERNEL void likeliest_shares(__global const float* restrict logits, int n, __global const ulong* restrict best,
                             __global float* restrict shares) {
    __local float partial[32];
    __global const float* row = logits + (size_t)blockIdx_y * n;
    const ulong key = best[blockIdx_y];
    const float top = key == 0ul ? 0.0f : row[~(uint)key];
    float sum = 0.0f;
    for (int i = blockIdx_x * blockDim_x + threadIdx_x; i < n; i += gridDim_x * blockDim_x) {
        const float value = row[i];
        if (value > -INFINITY) {
            sum += exp(value - top);
        }
    }
    sum = block_sum(sum, partial);
    if (threadIdx_x == 0) {
        shares[(size_t)blockIdx_y * gridDim_x + blockIdx_x] = sum;
    }
}

// The score of row `s` of the group whose value lies at `at`, with that of its place where `places` gives one.
inline float score_at(__global const float* scores, __global const float* places, size_t at, int s, int width) {
    const float own = scores[at + (size_t)s * width];
    return places != 0 ? own + places[(size_t)s * width + at % width] : own;
}

// Pools each group of `ratio` rows of `keys`, `width` floats a row, into a row of `out`, value by value: weighed
// by a softmax of the group's `scores` for that value, to which `places`, where given, adds a row for each place in a
// group, as the host pools. A thread a value.
KERNEL void pool_groups(__global const float* keys, __global const float* scores, __global const float* places,
                        __global float* out, int width, int groups, int ratio) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= (size_t)groups * width) {
        return;
    }
    const size_t at = i / width * ratio * width + i % width;
    float most = -INFINITY;
    for (int s = 0; s < ratio; ++s) {
        most = fmax(most, score_at(scores, places, at, s, width));
    }
    float total = 0.0f;
    for (int s = 0; s < ratio; ++s) {
        total += exp(score_at(scores, places, at, s, width) - most);
    }
    float pooled = 0.0f;
    for (int s = 0; s < ratio; ++s) {
        pooled += keys[at + (size_t)s * width] * (exp(score_at(scores, places, at, s, width) - most) / total);
    }
    out[i] = pooled;
}

// Block (stream, token): the gate of an n-gram embedding on one of a token's `copies` streams, `dim`
// values each, from how far the stream's key, rows of `key_stride` floats a token, matches it, both
// scaled to a root mean square of one. Where `key_weight` is null, `weight` weighs each product and
// `scale` the sum; else the two norm the stream and its key and the sum is over the root of `dim`.
// Adds the token's row of `values`, `value_stride` floats apart, times the gate to the stream, or
// where `gated` is given writes it there, and that normed by `norm` to `normed`.
KERNEL void ngram_gate(__global const float* restrict keys, int key_stride, __global const float* restrict values,
                       int value_stride, __global float* restrict streams, __global const float* restrict weight,
                       __global const float* restrict key_weight, float scale, __global const float* restrict norm,
                       __global float* restrict gated, __global float* restrict normed, int dim, int copies,
                       float eps) {
    __local float partial[32];
    const size_t copy = blockIdx_x, token = blockIdx_y;
    const size_t row = (token * copies + copy) * dim;
    __global const float* key = keys + token * key_stride + copy * dim;
    __global const float* value = values + token * value_stride;
    __global const float* stream = streams + row;
    __global const float* w = weight + copy * dim;
    __global const float* kw = key_weight == 0 ? 0 : key_weight + copy * dim;
    float stream_squares = 0.0f, key_squares = 0.0f, value_squares = 0.0f, matched = 0.0f;
    for (int j = threadIdx_x; j < dim; j += blockDim_x) {
        const float s = stream[j], k = key[j];
        stream_squares += s * s;
        key_squares += k * k;
        if (kw == 0) {
            matched += s * w[j] * k;
        } else {
            matched += k * kw[j] * s * w[j];
        }
        if (gated != 0) {
            value_squares += value[j] * value[j];
        }
    }
    stream_squares = block_sum(stream_squares, partial);
    key_squares = block_sum(key_squares, partial);
    matched = block_sum(matched, partial);
    const float by_stream = rsqrt(stream_squares / dim + eps), by_key = rsqrt(key_squares / dim + eps);
    const float similarity =
        kw == 0 ? matched * by_stream * by_key * scale : matched * by_key * by_stream / sqrt((float)dim);
    const float gate = sigmoid(copysign(sqrt(fmax(fabs(similarity), 1e-6f)), similarity));
    if (gated == 0) {
        for (int j = threadIdx_x; j < dim; j += blockDim_x) {
            streams[row + j] += gate * value[j];
        }
        return;
    }
    const float factor = rsqrt(gate * gate * block_sum(value_squares, partial) / dim + eps);
    for (int j = threadIdx_x; j < dim; j += blockDim_x) {
        const float g = value[j] * gate;
        gated[row + j] = g;
        normed[row + j] = g * factor * norm[copy * dim + j];
    }
}

// Block (stream, token): adds to one of a token's `copies` streams, `dim` values each, the value that its n-grams looked
// up times a gate and the stream's floats of `offsets`. The token's row of `rows` holds a key for each stream and then the
// value, `bias` added to them all; `norm` norms the value, and the gate is ngram_gate's by `weight` and `scale`. A token
// whose byte of `apart` is set is left as it is, none where that is null.
KERNEL void ngram_signal(__global const float* restrict rows, __global const float* restrict bias,
                         __global float* restrict streams, __global const float* restrict weight, float scale,
                         __global const float* restrict norm, __global const float* restrict offsets,
                         __global const uchar* restrict apart, int dim, int copies, float eps) {
    __local float partial[32];
    const size_t copy = blockIdx_x, token = blockIdx_y;
    if (apart != 0 && apart[token] != 0) {
        return;
    }
    __global const float* row = rows + token * (copies + 1) * dim;
    __global const float *key = row + copy * dim, *value = row + (size_t)copies * dim;
    __global const float *key_bias = bias + copy * dim, *value_bias = bias + (size_t)copies * dim;
    __global float* stream = streams + (token * copies + copy) * dim;
    __global const float *w = weight + copy * dim, *offset = offsets + copy * dim;
    float stream_squares = 0.0f, key_squares = 0.0f, value_squares = 0.0f, matched = 0.0f;
    for (int j = threadIdx_x; j < dim; j += blockDim_x) {
        const float s = stream[j], k = key[j] + key_bias[j], v = value[j] + value_bias[j];
        stream_squares = fma(s, s, stream_squares);
        key_squares = fma(k, k, key_squares);
        value_squares = fma(v, v, value_squares);
        matched = fma(s * w[j], k, matched);
    }
    stream_squares = block_sum(stream_squares, partial);
    key_squares = block_sum(key_squares, partial);
    value_squares = block_sum(value_squares, partial);
    matched = block_sum(matched, partial);
    const float similarity = matched * rsqrt(stream_squares / dim + eps) * rsqrt(key_squares / dim + eps) * scale;
    const float gate = sigmoid(copysign(sqrt(fmax(fabs(similarity), 1e-6f)), similarity));
    const float factor = rsqrt(value_squares / dim + eps);
    for (int j = threadIdx_x; j < dim; j += blockDim_x) {
        stream[j] = fma(gate + offset[j], (value[j] + value_bias[j]) * factor * norm[j], stream[j]);
    }
}

// Block (copy, token, part), a thread four neighbours: the next-token layer's input, in the even parts the embedding
// normed by `enorm`, in the odd ones behind it stream `copy` normed by `hnorm`, and its int8 row in `rows` unless null.
KERNEL void next_rows(__global const float* restrict embedded, __global const float* restrict streams,
                      __global const float* restrict enorm, __global const float* restrict hnorm,
                      __global float* restrict out, int dim, float eps, __global uchar* rows) {
    __local float partial[32];
    const size_t copy = blockIdx_x, token = blockIdx_y, row = token * gridDim_x + copy;
    const int half_at = blockIdx_z % 2 * dim, parts = gridDim_z / 2, cols = 2 * dim;
    __global const float* from = half_at == 0 ? embedded + token * dim : streams + row * dim;
    __global const float* by = half_at == 0 ? enorm : hnorm + copy * dim;
    float squares = 0.0f;
    for (int j = threadIdx_x; j < dim; j += blockDim_x) {
        squares += from[j] * from[j];
    }
    const float factor = rsqrt(block_sum(squares, partial) / dim + eps);
    __global uchar* int8_row = rows == 0 ? 0 : rows + row * int8_row_bytes(cols);
    const int first = (blockIdx_z / 2 * blockDim_x + threadIdx_x) * NEIGHBOURS;
    for (int j = first; j - LANE * NEIGHBOURS < dim; j += parts * blockDim_x * NEIGHBOURS) {
        const float4 values = load_neighbours(from, dim, j) * factor * load_neighbours(by, dim, j);
        const int at = j < dim ? half_at + j : cols;
        if (at < cols) {
            vstore4(values, 0, out + row * cols + at);
        }
        if (int8_row != 0) {
            round_groups(values, int8_row, cols, at, LANE);
        }
    }
}

// Block (row, 1,024 values), a thread four neighbours: each of the `dim` values of a row of `x` times its weight in the
// first row of `base` plus its group's gate, and that of the row before, which the first has none of, times those of the
// second; into `out`, or added to it where `adds`. A row's gates, `dim / group` for each of the two, lie `stride` apart.
KERNEL void convolve_rows(__global const float* restrict x, __global const float* restrict base,
                          __global const float* restrict gates, __global float* restrict out, int dim, int group,
                          int stride, int adds) {
    const size_t row = blockIdx_x;
    const int at = (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
    if (at >= dim) {
        return;
    }
    __global const float* gate = gates + row * stride + at / group;
    __global float* to = out + row * dim;
    float4 sums = adds ? load_neighbours(to, dim, at) : (float4)(0.0f);
    for (int back = 0; back < 2 && back <= (int)row; ++back) {
        const float4 values = load_neighbours(x + (row - back) * dim, dim, at);
        const float4 weights = load_neighbours(base + back * dim, dim, at);
        sums = fma(weights + gate[back * (dim / group)], values, sums);
    }
    vstore4(sums, 0, to + at);
}

// Block (part, token): the mean of a token's `copies` streams of `dim` values, at the start of its row of `out`, rows of
// `stride` values.
KERNEL void mean_streams(__global const float* restrict streams, __global float* restrict out, int copies, int dim,
                         int stride) {
    const size_t token = blockIdx_y;
    __global const float* from = streams + token * copies * dim;
    for (int i = blockIdx_x * blockDim_x + threadIdx_x; i < dim; i += gridDim_x * blockDim_x) {
        float sum = from[i];
        for (int copy = 1; copy < copies; ++copy) {
            sum = fadd_rn(sum, from[copy * dim + i]);
        }
        out[token * stride + i] = fdiv_rn(sum, (float)copies);
    }
}

// A connection's gates: COPIES that read, then COPIES that write.
#define GATES (2 * COPIES)

// The sums a part of a token's columns gives: the products of each stream with itself, then with each one after it, then
// of the streams with each row of the projection.
#define STREAM_PRODUCTS (COPIES * (COPIES + 1) / 2)
#define GATE_SUMS (STREAM_PRODUCTS + GATES)

// What turns a connection's projected values into its gates: a scale for those that read and those that write, a base
// for each, the most that a stream takes of an output, and what is added to each gate.
typedef struct {
    float scale[2];
    float base[GATES];
    float magnitude, least;
} StreamGates;

// For the `run` tokens from token blockIdx.y * run on, up to `tokens`, a column a thread from column blockIdx.x *
// blockDim.x on: adds each token's row of `f`, unless null, to its streams `x` by its COPIES gates of `writes`, and
// leaves their GATE_SUMS sums in `parts` for gate_streams, by the `rows` rows of `project`: GATES, or COPIES where
// nothing is written; without `project` it only writes the streams. A token's sums are the same bits whatever run of
// tokens its block takes.
KERNEL void gate_parts(__global const float* restrict f, __global float* restrict x,
                       __global const float* restrict writes, __global const float* restrict project, int rows,
                       __global float* restrict parts, int n, int tokens, int run) {
    __local float partial[STREAM_WARPS][32];
    const int begin = blockIdx_y * run, end = min(tokens, begin + run);
    const int j = blockIdx_x * blockDim_x + threadIdx_x;
    const bool on = j < n;
    const int at = on ? j : 0;
    float w[GATES][COPIES];
    for (int i = 0; i < GATES; ++i) {
        for (int s = 0; s < COPIES; ++s) {
            w[i][s] = project != 0 && i < rows ? project[((size_t)i * COPIES + s) * n + at] : 0.0f;
        }
    }
    const int warp = threadIdx_x / 32, lane = LANE;
    for (int token = begin; token < end; ++token) {
        float r[COPIES];
        for (int s = 0; s < COPIES; ++s) {
            __global float* stream = x + ((size_t)token * COPIES + s) * n;
            r[s] = on ? stream[j] : 0.0f;
            if (on && f != 0) {
                r[s] = fma(writes[(size_t)token * COPIES + s], f[(size_t)token * n + j], r[s]);
                stream[j] = r[s];
            }
        }
        if (project == 0) {
            continue;
        }
        float v[32];
        int product = COPIES;
        for (int a = 0; a < COPIES; ++a) {
            v[a] = r[a] * r[a];
            for (int b = a + 1; b < COPIES; ++b) {
                v[product++] = r[a] * r[b];
            }
        }
        for (int i = 0; i < 32 - STREAM_PRODUCTS; ++i) {
            float sum = 0.0f;
            for (int s = 0; s < COPIES && i < GATES; ++s) {
                sum += w[i][s] * r[s];
            }
            v[STREAM_PRODUCTS + i] = sum;
        }
        partial[warp][lane] = warp_sums(v);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (warp == 0 && lane < GATE_SUMS) {
            float total = 0.0f;
            for (int from = 0; from < STREAM_WARPS; ++from) {
                total += partial[from][lane];
            }
            parts[((size_t)token * gridDim_x + blockIdx_x) * GATE_SUMS + lane] = total;
        }
        // The next token's sums may overwrite these only once they are added up.
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Block (stretch, token) of 256 threads, a thread four neighbours of the row: turns the token's `count` parts in `parts`
// into its connection's gates, sums its streams of `n` floats in `x` by those that read, and norms the sum by the `n`
// floats of `norm` as norm_rows does; the row goes where write_row writes it, the gates that write into `writes`, unless
// null. The sum's squares follow from the streams' products, so that a block needs no other's.
KERNEL void gate_streams(__global const float* restrict parts, int count, __global const float* restrict x,
                         StreamGates by, float streams_eps, __global const float* restrict norm, float eps, int n,
                         __global float* restrict writes, __global float* floats, __global ushort* halves,
                         __global uchar* plain, __global uchar* rotated) {
    __local float sums[GATE_SUMS], gates[GATES];
    const size_t token = blockIdx_y;
    const int j = (blockIdx_x * blockDim_x + threadIdx_x) * NEIGHBOURS;
    const float total = parts_sum(parts + token * count * GATE_SUMS, count, GATE_SUMS, GATE_SUMS);
    if (threadIdx_x < 8 * GATE_SUMS && threadIdx_x % 8 == 0) {
        sums[threadIdx_x / 8] = total;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (threadIdx_x < GATES) {
        const int i = threadIdx_x, kind = i / COPIES;
        const float all = sums[0] + sums[1] + sums[2] + sums[3];
        const float factor = rsqrt(all / (float)(COPIES * n) + streams_eps);
        const float open = sigmoid(sums[STREAM_PRODUCTS + i] * factor * by.scale[kind] + by.base[i]);
        gates[i] = (kind == 0 ? open : by.magnitude * open) + by.least;
        if (writes != 0 && kind == 1 && blockIdx_x == 0) {
            writes[token * COPIES + i - COPIES] = gates[i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float reads[COPIES], squares = 0.0f;
    int product = COPIES;
    for (int s = 0; s < COPIES; ++s) {
        reads[s] = gates[s];
        squares = fma(reads[s] * reads[s], sums[s], squares);
    }
    for (int a = 0; a < COPIES; ++a) {
        for (int b = a + 1; b < COPIES; ++b) {
            squares = fma(2.0f * reads[a] * reads[b], sums[product++], squares);
        }
    }
    const float factor = rsqrt(fmax(squares, 0.0f) / n + eps);
    float4 values = (float4)(0.0f);
    if (j < n) {
        values = stream_sums(x + token * COPIES * n, reads, COPIES, n, j);
        values = fmul4_rn(fmul4_rn(values, factor), vload4(0, norm + j));
    }
    write_row(values, token, j, n, floats, halves, plain, rotated, 0);
}
