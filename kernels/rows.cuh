// Kernels over rows of floats that any model runs: norms, gathers and sums of rows, and the routing and
// activation of experts.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <utility>

#include "given.cuh"
#include "int8.cuh"
#include "reduce.cuh"
#include "route.cuh"
#include "route_near.cuh"

// TODO: load all weights ahead of the sum in rows of one or two blocks: 128 of 2,048 in 3.56 us for 4.69 on an A40, 5.53 for 6.13 on an RTX 2080 Ti.
// Block (row, part): scales the row of `x`, `n` floats, to a root mean square of one, then by its `n` floats of
// `weight`, which the rows take `groups` parts of in turn, into `out`. Where `as_host` the squares sum to the bits of a
// sum in double, rounded as the host does, else in float. Unless `rows` is null, each `groups` rows also go there as one
// int8 row, `n` a multiple of 32. A block writes every gridDim.y-th stretch of blockDim.x values from its part on,
// having summed the whole row, so a row's values are the same in any number of parts; `out` may be `x` where a row is
// one part.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    norm_rows(const float* x, float* out, const float* weight, int n, int groups, float eps, int as_host,
              uint8_t* rows) {
    const size_t row = blockIdx.x;
    const unsigned part = blockIdx.x % groups;
    const float* from = x + row * n;
    const float* by = weight + static_cast<size_t>(part) * n;
    const int first = blockIdx.y * blockDim.x + threadIdx.x;
    float value = 0.0f, scale = 0.0f;
    if (first < n) {
        value = from[first];
        scale = by[first];
    }
    const auto at = [&](int j) { return from[j]; };
    float factor;
    if (as_host) {
        const auto in_double = [&] { return own_squares_together<double>(n, at); };
        factor = host_factor(own_squares_together<FloatPair>(n, at), n, eps, in_double);
    } else {
        // Tests for the rows' end pay off from more than 4 MB of them.
        const bool many = static_cast<size_t>(gridDim.x) * n > 1 << 20;
        const float own = many ? own_squares_together<float>(n, at) : own_squares_together<float>(n, at, false);
        factor = rsqrtf(last_sum(own) / n + eps);
    }
    const int cols = groups * n;
    uint8_t* int8_row = rows == nullptr ? nullptr : rows + blockIdx.x / groups * int8_row_bytes(cols);
    for (int j = first; j < n; j += gridDim.y * blockDim.x) {
        if (j > first) {
            value = from[j];
            scale = by[j];
        }
        const float scaled = __fmul_rn(scale, __fmul_rn(value, factor));
        out[row * n + j] = scaled;
        if (int8_row != nullptr) {
            round_group(scaled, int8_row, cols, (static_cast<int>(part) * n + j) / 32, threadIdx.x % 32);
        }
    }
}

// TODO: the same for its weights and bias: 128 rows of 2,048 in 4.63 us for 7.19 on an A40, 4.41 for 5.99 on an RTX 2080 Ti.
// Block (row, part): moves the row of `x`, `n` floats, to a mean of zero, scales it to a variance of one, then by its
// `n` floats of `weight`, and adds those of `bias`, into `out`; the int8 rows and the parts are as in norm_rows.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    layer_norm_rows(const float* x, float* out, const float* weight, const float* bias, int n, float eps,
                    uint8_t* rows) {
    const size_t row = blockIdx.x;
    const float* from = x + row * n;
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sum += from[j];
    }
    const float mean = block_sum(sum) / n;
    const float variance = last_sum(own_squares_of<float>(n, [&](int j) { return from[j] - mean; })) / n;
    const float factor = rsqrtf(variance + eps);
    for (int j = blockIdx.y * blockDim.x + threadIdx.x; j < n; j += gridDim.y * blockDim.x) {
        const float value = (from[j] - mean) * factor * weight[j] + bias[j];
        out[row * n + j] = value;
        if (rows != nullptr) {
            round_group(value, rows + row * int8_row_bytes(n), n, j / 32, threadIdx.x % 32);
        }
    }
}

// Block (row): takes the row of `x`, `n` floats, back towards its row of `before`. Of what lies between them it keeps the
// sigmoid of `bias` and the product of `weight` with the row before, scaled to a root mean square of one.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    keep_shares(const float* before, float* x, const float* weight, float bias, int n, float eps) {
    const size_t row = blockIdx.x;
    const float* from = before + row * n;
    float squares = 0.0f, product = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float value = from[j];
        squares = fmaf(value, value, squares);
        product = fmaf(value, weight[j], product);
    }
    const float factor = rsqrtf(block_sum(squares) / n + eps);
    const float share = sigmoid(block_sum(product) * factor + bias);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float* to = x + row * n + j;
        *to = fmaf(share, *to - from[j], from[j]);
    }
}

// Writes the `values` of `row`, a thread's neighbours from value `at` of its `width` on, a warp a run of 128, to each
// place that is not null: as floats, as f16, and as int8 rows rounded plainly and rotated. Where `taken` is given, a
// row is rounded only by the Rounding it names there.
__device__ __forceinline__ void write_row(float (&values)[NEIGHBOURS], size_t row, int at, int width, float* floats,
                                          __half* halves, uint8_t* plain, uint8_t* rotated, const unsigned* taken) {
    const int lane = threadIdx.x % 32;
    const size_t first = row * width + at;
    if (floats != nullptr && at < width) {
        *reinterpret_cast<float4*>(floats + first) = {values[0], values[1], values[2], values[3]};
    }
    if (halves != nullptr && at < width) {
        const __half2 pairs[2] = {__floats2half2_rn(values[0], values[1]), __floats2half2_rn(values[2], values[3])};
        *reinterpret_cast<uint2*>(halves + first) = *reinterpret_cast<const uint2*>(pairs);
    }
    const size_t bytes = row * int8_row_bytes(width);
    if (plain != nullptr && (taken == nullptr || taken[row] == PLAIN)) {
        round_groups(values, plain + bytes, width, at, lane);
    }
    if (rotated != nullptr && (taken == nullptr || taken[row] == ROTATED)) {
        rotate_run(values, lane);
        round_groups(values, rotated + bytes, width, at, lane);
    }
}

// The most residual streams a token has.
constexpr int MOST_STREAMS = 8;

// Runs `body` with loops of `count` streams where that count has a body of its own, else of the most.
__device__ __forceinline__ void by_streams(int count, const auto& body) {
    switch (count) {
    case 1:
        return body.template operator()<1>(1);
    case 2:
        return body.template operator()<2>(2);
    case 3:
        return body.template operator()<3>(3);
    case 4:
        return body.template operator()<4>(4);
    default:
        // TODO: time bodies of their own for 5 to 8 streams on a model that has as many.
        return body.template operator()<MOST_STREAMS>(count);
    }
}

// The `count` floats of `from`, zeros past them.
template <int MOST>
__device__ __forceinline__ void load_weights(const float* from, int count, float (&weights)[MOST]) {
#pragma unroll
    for (int c = 0; c < MOST; ++c) {
        weights[c] = c < count ? from[c] : 0.0f;
    }
}

// The thread's values from value `j` on of the `count` streams of `n` floats which lie one after another in `from`.
template <int MOST>
__device__ __forceinline__ void load_streams(const float* from, int count, int n, int j,
                                             float (&held)[MOST][NEIGHBOURS]) {
#pragma unroll
    for (int c = 0; c < MOST; ++c) {
        load_neighbours(from + static_cast<size_t>(c) * n, c < count ? n : 0, j, held[c]);
    }
}

// Adds to `sums` the values of the `count` streams in `held`, each times its float of `by`.
template <int MOST>
__device__ __forceinline__ void add_streams(const float (&held)[MOST][NEIGHBOURS], const auto& by, int count,
                                            float (&sums)[NEIGHBOURS]) {
#pragma unroll
    for (int k = 0; k < NEIGHBOURS; ++k) {
#pragma unroll
        for (int c = 0; c < MOST; ++c) {
            sums[k] = c < count ? fmaf(by[c], held[c][k], sums[k]) : sums[k];
        }
    }
}

// Steps through its token's row whose sums a thread keeps from their norm to their write.
constexpr int KEPT_SUMS = 4;

// A thread's read of a token's streams, MOST at most: the sums of four neighbours a step by the weights `by`.
template <int MOST>
struct StreamRead {
    float by[MOST];
    float kept[KEPT_SUMS][NEIGHBOURS];
    float squares;

    __device__ __forceinline__ StreamRead(const float* weights, int count) : squares(0.0f) {
        load_weights<MOST>(weights, count, by);
#pragma unroll
        for (int step = 0; step < KEPT_SUMS; ++step) {
#pragma unroll
            for (int k = 0; k < NEIGHBOURS; ++k) {
                kept[step][k] = 0.0f;
            }
        }
    }

    // Takes in the thread's values of the streams, `held`, at step `STEP`, one past those kept where none is.
    template <int STEP>
    __device__ __forceinline__ void take(const float (&held)[MOST][NEIGHBOURS], int count) {
        float sums[NEIGHBOURS] = {0.0f, 0.0f, 0.0f, 0.0f};
        add_streams<MOST>(held, by, count, sums);
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            squares = fmaf(sums[k], sums[k], squares);
            if constexpr (STEP < KEPT_SUMS) {
                kept[STEP][k] = sums[k];
            }
        }
    }

    // Writes the token's row where write_row does, in every `parts`-th step from step `part` on; the sums past the
    // steps kept are made again from the token's streams at `from`.
    __device__ __forceinline__ void write(const float* from, const float* norm, size_t token, int count, int n,
                                          float eps, int part, int parts, float* floats, __half* halves,
                                          uint8_t* plain, uint8_t* rotated) {
        const int first = threadIdx.x * NEIGHBOURS, stretch = blockDim.x * NEIGHBOURS;
        const float factor = rsqrtf(block_sum(squares) / n + eps);
        const auto put = [&](int j, float(&values)[NEIGHBOURS]) {
            float scales[NEIGHBOURS];
            load_neighbours(norm, n, j, scales);
#pragma unroll
            for (int k = 0; k < NEIGHBOURS; ++k) {
                values[k] = __fmul_rn(__fmul_rn(values[k], factor), scales[k]);
            }
            write_row(values, token, j, n, floats, halves, plain, rotated, nullptr);
        };
#pragma unroll
        for (int step = 0; step < KEPT_SUMS; ++step) {
            if (step % parts == part && step * stretch < n) {
                put(first + step * stretch, kept[step]);
            }
        }
        for (int step = KEPT_SUMS; step * stretch < n; ++step) {
            if (step % parts == part) {
                float held[MOST][NEIGHBOURS], sums[NEIGHBOURS] = {0.0f, 0.0f, 0.0f, 0.0f};
                load_streams<MOST>(from, count, n, first + step * stretch, held);
                add_streams<MOST>(held, by, count, sums);
                put(first + step * stretch, sums);
            }
        }
    }
};

// Runs `at` for each of the steps in which a block's threads take four neighbours each of a row of `n` floats, those
// whose sums are kept by their number.
__device__ __forceinline__ void each_step(int n, const auto& at) {
    const int first = threadIdx.x * NEIGHBOURS, stretch = blockDim.x * NEIGHBOURS;
    [&]<int... STEP>(std::integer_sequence<int, STEP...>) {
        ((first + STEP * stretch < n ? at.template operator()<STEP>(first + STEP * stretch) : void()), ...);
    }(std::make_integer_sequence<int, KEPT_SUMS>{});
    for (int j = first + KEPT_SUMS * stretch; j < n; j += stretch) {
        at.template operator()<KEPT_SUMS>(j);
    }
}

// Block (token, part), a thread four neighbours of the row: sums the token's `count` streams of `n` floats, a multiple
// of 4, which lie one after another in `streams`, each times its float of `weights`, and norms the sum by the `n` floats
// of `norm` as norm_rows does, its squares summed in float; the row goes where write_row writes it, the parts are as
// there.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    read_streams(const float* streams, const float* weights, const float* norm, int count, int n, float eps,
                 float* floats, __half* halves, uint8_t* plain, uint8_t* rotated) {
    by_streams(count, [&]<int MOST>(int count) {
        const size_t token = blockIdx.x;
        const float* from = streams + token * count * n;
        StreamRead<MOST> read(weights, count);
        each_step(n, [&]<int STEP>(int j) {
            float held[MOST][NEIGHBOURS];
            load_streams<MOST>(from, count, n, j, held);
            read.template take<STEP>(held, count);
        });
        read.write(from, norm, token, count, n, eps, blockIdx.y, gridDim.y, floats, halves, plain, rotated);
    });
}

// The most streams that read_few_streams takes, which it loads three steps of at once.
constexpr int FEW_STREAMS = 3, STEPS_AT_ONCE = 3;

// Block (token, part): the row of read_streams from up to FEW_STREAMS streams, its first STEPS steps and their norm
// loaded before the block's sum; `put` takes four values from value `j` of the row on.
template <int STEPS>
__device__ __forceinline__ void read_few_streams(const float* streams, const float* weights, const float* norm,
                                                 int count, int n, float eps, const auto& put) {
    const float* from = streams + static_cast<size_t>(blockIdx.x) * count * n;
    const int first = threadIdx.x * NEIGHBOURS, stretch = blockDim.x * NEIGHBOURS;
    const int part = blockIdx.y, parts = gridDim.y;
    float by[FEW_STREAMS], kept[STEPS][NEIGHBOURS] = {}, scales[STEPS][NEIGHBOURS], squares = 0.0f;
    load_weights<FEW_STREAMS>(weights, count, by);
    const auto add = [&](const float(&held)[FEW_STREAMS][NEIGHBOURS], float(&sums)[NEIGHBOURS]) {
        add_streams<FEW_STREAMS>(held, by, count, sums);
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            squares = fmaf(sums[k], sums[k], squares);
        }
    };
#pragma unroll
    for (int step = 0; step < STEPS; step += STEPS_AT_ONCE) {
        float held[STEPS_AT_ONCE][FEW_STREAMS][NEIGHBOURS];
#pragma unroll
        for (int i = 0; i < STEPS_AT_ONCE; ++i) {
            load_streams<FEW_STREAMS>(from, count, n, first + (step + i) * stretch, held[i]);
        }
#pragma unroll
        for (int i = 0; i < STEPS_AT_ONCE; ++i) {
            const int at = step + i;
            load_neighbours(norm, at % parts == part ? n : 0, first + at * stretch, scales[at]);
        }
#pragma unroll
        for (int i = 0; i < STEPS_AT_ONCE; ++i) {
            add(held[i], kept[step + i]);
        }
    }
    for (int j = first + STEPS * stretch; j < n; j += stretch) {
        float held[FEW_STREAMS][NEIGHBOURS], sums[NEIGHBOURS] = {};
        load_streams<FEW_STREAMS>(from, count, n, j, held);
        add(held, sums);
    }
    const float factor = rsqrtf(block_sum(squares) / n + eps);
    const auto finish = [&](int j, float(&values)[NEIGHBOURS], const float(&scales)[NEIGHBOURS]) {
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            values[k] = __fmul_rn(__fmul_rn(values[k], factor), scales[k]);
        }
        put(j, values);
    };
#pragma unroll
    for (int step = 0; step < STEPS; ++step) {
        if (step % parts == part && step * stretch < n) {
            finish(first + step * stretch, kept[step], scales[step]);
        }
    }
    for (int step = STEPS; step * stretch < n; ++step) {
        if (step % parts == part) {
            const int j = first + step * stretch;
            float held[FEW_STREAMS][NEIGHBOURS], sums[NEIGHBOURS] = {}, scales[NEIGHBOURS];
            load_streams<FEW_STREAMS>(from, count, n, j, held);
            load_neighbours(norm, n, j, scales);
            add_streams<FEW_STREAMS>(held, by, count, sums);
            finish(j, sums, scales);
        }
    }
}

// read_few_streams into each form, and into floats alone in registers that let BLOCKS blocks run on a multiprocessor.
#define FEW_STREAMS_READS(STEPS, BLOCKS)                                                                              \
    extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)                                                     \
        read_few_streams_##STEPS(const float* streams, const float* weights, const float* norm, int count, int n,     \
                                 float eps, float* floats, __half* halves, uint8_t* plain, uint8_t* rotated) {        \
        read_few_streams<STEPS>(streams, weights, norm, count, n, eps, [&](int j, float(&values)[NEIGHBOURS]) {       \
            write_row(values, blockIdx.x, j, n, floats, halves, plain, rotated, nullptr);                             \
        });                                                                                                           \
    }                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS, BLOCKS)                                             \
        read_few_streams_floats_##STEPS(const float* streams, const float* weights, const float* norm, int count,     \
                                        int n, float eps, float* floats) {                                            \
        float* row = floats + static_cast<size_t>(blockIdx.x) * n;                                                    \
        read_few_streams<STEPS>(streams, weights, norm, count, n, eps, [&](int j, const float(&values)[NEIGHBOURS]) { \
            if (j < n) {                                                                                              \
                *reinterpret_cast<float4*>(row + j) = {values[0], values[1], values[2], values[3]};                   \
            }                                                                                                         \
        });                                                                                                           \
    }
FEW_STREAMS_READS(3, 4)
FEW_STREAMS_READS(6, 3)

// Replaces each of a token's `count` streams of `n` floats, an even number, which lie one after another in `streams`, by
// the sum of them all and of the token's row of `update`, by the stream's `count + 1` floats of `weights`. A thread two
// neighbours of the `floats` of `update`.
extern "C" __global__ void write_streams(float* streams, const float* update, const float* weights, int count, int n,
                                         size_t floats) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    if (i >= floats) {
        return;
    }
    by_streams(count, [&]<int MOST>(int count) {
        float2* at = reinterpret_cast<float2*>(streams + i / n * count * n + i % n);
        const size_t apart = n / 2;
        float2 held[MOST];
#pragma unroll
        for (int c = 0; c < MOST; ++c) {
            held[c] = c < count ? at[c * apart] : float2{};
        }
        const float2 added = *reinterpret_cast<const float2*>(update + i);
#pragma unroll
        for (int to = 0; to < MOST; ++to) {
            if (to < count) {
                const float* by = weights + to * (count + 1);
                float2 sum = {by[count] * added.x, by[count] * added.y};
#pragma unroll
                for (int c = 0; c < MOST; ++c) {
                    if (c < count) {
                        sum = {fmaf(by[c], held[c].x, sum.x), fmaf(by[c], held[c].y, sum.y)};
                    }
                }
                at[to * apart] = sum;
            }
        }
    });
}

// Each of the `count` streams' weights in `turns`, those of all the streams and then that of the update, zeros past them.
template <int MOST>
__device__ __forceinline__ void load_turns(const float* turns, int count, float (&by)[MOST][MOST + 1]) {
#pragma unroll
    for (int c = 0; c < MOST; ++c) {
#pragma unroll
        for (int k = 0; k <= MOST; ++k) {
            by[c][k] = c < count && k <= count ? turns[c * (count + 1) + k] : 0.0f;
        }
    }
}

// Rows that a thread of `add_rows` loads at once.
constexpr int SUMMED_AHEAD = 8;

// Adds to `sums` the thread's values from value `at` on of the `each` rows of `n` floats at `from`, in order.
__device__ __forceinline__ void add_rows(const float* from, int each, int n, int at, float (&sums)[NEIGHBOURS]) {
    for (int row = 0; row < each; row += SUMMED_AHEAD) {
        float ahead[SUMMED_AHEAD][NEIGHBOURS];
#pragma unroll
        for (int k = 0; k < SUMMED_AHEAD; ++k) {
            load_neighbours(from + static_cast<size_t>(row + k) * n, row + k < each ? n : 0, at, ahead[k]);
        }
#pragma unroll
        for (int k = 0; k < SUMMED_AHEAD * NEIGHBOURS; ++k) {
            if (row + k / NEIGHBOURS < each) {
                sums[k % NEIGHBOURS] = __fadd_rn(sums[k % NEIGHBOURS], ahead[k / NEIGHBOURS][k % NEIGHBOURS]);
            }
        }
    }
}

// The thread's values from value `j` on of a token's streams at `from` after the write of the sum of its row `update` and
// the `rows` at `beside` by the weights `by`, stored at `to` where `own` says so.
template <int MOST>
__device__ __forceinline__ void turn_streams(const float* from, float* to, const float* update, const float* beside,
                                             int rows, const float (&by)[MOST][MOST + 1], int count, int n, int j,
                                             bool own, float (&turned)[MOST][NEIGHBOURS]) {
    float held[MOST][NEIGHBOURS], added[NEIGHBOURS];
    load_streams<MOST>(from, count, n, j, held);
    load_neighbours(update, n, j, added);
    if (rows == 1) {
        float more[NEIGHBOURS];
        load_neighbours(beside, n, j, more);
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            added[k] = __fadd_rn(added[k], more[k]);
        }
    } else {
        add_rows(beside, rows, n, j, added);
    }
#pragma unroll
    for (int c = 0; c < MOST; ++c) {
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            turned[c][k] = c < count ? __fmul_rn(by[c][count], added[k]) : 0.0f;
        }
        if (c < count) {
            add_streams<MOST>(held, by[c], count, turned[c]);
            if (own) {
                *reinterpret_cast<float4*>(to + static_cast<size_t>(c) * n + j) = {turned[c][0], turned[c][1],
                                                                                 turned[c][2], turned[c][3]};
            }
        }
    }
}

// Block (token, part): as write_streams of `update`, a token's `rows` of `beside` added in order, into `written`, and
// read_streams there once or twice. A block stores every gridDim.y-th step, so `written` is `streams` only where a token
// is one block.
// TODO: load ahead as read_few_streams does, for yas to time: 5,632 floats 7 to 12% less on an A40, 15% less to 10% more on an RTX 2080 Ti.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    write_and_read_streams(const float* streams, float* written, const float* update, const float* beside, int rows,
                           const float* turns, int count, int n, const float* weights, const float* norm, float eps,
                           float* floats, __half* halves, uint8_t* plain, uint8_t* rotated,
                           const float* other_weights, const float* other_norm, float other_eps, float* other_floats,
                           __half* other_halves, uint8_t* other_plain, uint8_t* other_rotated) {
    by_streams(count, [&]<int MOST>(int count) {
        const size_t token = blockIdx.x;
        const int part = blockIdx.y, parts = gridDim.y, stretch = blockDim.x * NEIGHBOURS;
        const float* from = streams + token * count * n;
        float* to = written + token * count * n;
        StreamRead<MOST> read(weights, count), other(other_weights, other_weights == nullptr ? 0 : count);
        float by[MOST][MOST + 1];
        load_turns<MOST>(turns, count, by);
        const float* more = beside + token * rows * n;
        each_step(n, [&]<int STEP>(int j) {
            float turned[MOST][NEIGHBOURS];
            const bool own = j / stretch % parts == part;
            turn_streams<MOST>(from, to, update + token * n, more, rows, by, count, n, j, own, turned);
            read.template take<STEP>(turned, count);
            if (other_weights != nullptr) {
                other.template take<STEP>(turned, count);
            }
        });
        read.write(to, norm, token, count, n, eps, part, parts, floats, halves, plain, rotated);
        if (other_weights != nullptr) {
            other.write(to, other_norm, token, count, n, other_eps, part, parts, other_floats, other_halves,
                        other_plain, other_rotated);
        }
    });
}

// Copies the `count` rows of `from` that `rows` names, `width` words of 4 bytes each, into `to` in
// the list's order. A thread a word.
extern "C" __global__ void gather_rows(const uint32_t* from, const unsigned* rows, uint32_t* to, int count,
                                       int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(count) * width) {
        to[i] = from[static_cast<size_t>(rows[i / width]) * width + i % width];
    }
}

// Copies the `picks` words of `ids`, those of `weights` and the `n` of `rows` one after another to `to`, which may lie in
// the host's memory. A thread a word.
extern "C" __global__ void picks_and_rows(const uint32_t* ids, const uint32_t* weights, const uint32_t* rows, int picks,
                                          int n, uint32_t* to) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, row = i - 2 * picks;
    if (row < n) {
        to[i] = row >= 0 ? rows[row] : i < picks ? ids[i] : weights[i - picks];
    }
}

// Copies each row of `from`, `width` floats, to `copies` rows of `to` one after another, `n` floats
// in all. A thread a float of `to`.
extern "C" __global__ void repeat_rows(const float* from, float* to, int width, int copies, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        to[i] = from[i / width / copies * width + i % width];
    }
}

// Adds each of the `count` rows of `from` to the row of `to` that `rows` names; no two name the
// same row. A thread a float.
extern "C" __global__ void scatter_add_rows(const float* from, const unsigned* rows, float* to, int count,
                                            int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(count) * width) {
        float* at = to + static_cast<size_t>(rows[i / width]) * width + i % width;
        *at = __fadd_rn(*at, from[i]);
    }
}

// Block (token), a thread an expert, `experts` at most blockDim.x: writes the token's `used` experts of the highest
// biased score, the lower index first on ties, highest first, each weighed by its score, normalized to sum to one when
// `normalize` and more than one is used, times `scale`. `score_by` is a Score. An expert's place is the count of experts that beat it.
extern "C" __global__ void route(const float* logits, const float* bias, unsigned* ids, float* weights, int experts,
                                 int used, int normalize, float scale, int score_by) {
    const size_t token = blockIdx.x;
    route_token([=](int e) { return logits[token * experts + e]; }, bias, ids + token * used, weights + token * used,
                experts, used, normalize, scale, score_by, blockDim.x, [] { __syncthreads(); });
}

// As `route`, under a bonus that lifts the experts `on` cards by `share` of the range of a token's values.
extern "C" __global__ void route_steered(const float* logits, const float* bias, unsigned* ids, float* weights,
                                         int experts, int used, int normalize, float scale, int score_by, float share,
                                         OnCards on) {
    const size_t token = blockIdx.x;
    route_steered_token([=](int e) { return logits[token * experts + e]; }, bias, ids + token * used,
                        weights + token * used, experts, used, normalize, scale, score_by, share, on, blockDim.x,
                        [] { __syncthreads(); });
}

// Picks a thread of `add_picks` loads at once.
constexpr int PICKS_AHEAD = 8;

// Adds a token's rows of `from` in order to its row of `to`: those that `pick` gives for each of `per_token` places a
// token; one past `count` ends them.
__device__ __forceinline__ void add_picked(const float* from, const auto& pick, float* to, int per_token, int count,
                                           int width, int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(tokens) * width) {
        return;
    }
    const size_t token = i / width, column = i % width;
    float sum = to[i];
    bool more = true;
    for (int first = 0; first < per_token && more; first += PICKS_AHEAD) {
        unsigned rows[PICKS_AHEAD];
        float ahead[PICKS_AHEAD];
#pragma unroll
        for (int k = 0; k < PICKS_AHEAD; ++k) {
            rows[k] = first + k < per_token ? pick(token * per_token + first + k) : ~0u;
        }
#pragma unroll
        for (int k = 0; k < PICKS_AHEAD; ++k) {
            const bool in = rows[k] < static_cast<unsigned>(count);
            ahead[k] = in ? from[static_cast<size_t>(rows[k]) * width + column] : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < PICKS_AHEAD; ++k) {
            more = more && rows[k] < static_cast<unsigned>(count);
            if (more) {
                sum = __fadd_rn(sum, ahead[k]);
            }
        }
    }
    to[i] = sum;
}

// add_picked by `picks`, which lie in memory.
extern "C" __global__ void add_picks(const float* from, const unsigned* picks, float* to, int per_token, int count,
                                     int width, int tokens) {
    add_picked(from, [=](size_t at) { return picks[at]; }, to, per_token, count, width, tokens);
}

// add_picked by the picks of `given`.
extern "C" __global__ void add_given_picks(const float* from, const __grid_constant__ GivenOrder given, float* to,
                                           int per_token, int count, int width, int tokens) {
    const auto pick = [&](size_t at) -> unsigned { return given.picks[at] == NO_PICK ? ~0u : given.picks[at]; };
    add_picked(from, pick, to, per_token, count, width, tokens);
}

// TODO: join the warps' sums behind one barrier: norm_rows gained 0.32 us a launch by that and loads begun together, for Mistral 5's sum (A40).
// Block (token): adds up the token's `each` rows of `from`, `n` floats each, one after another's, norms the sum by the `n`
// floats of `weight` as norm_rows does, its squares summed in float, and writes it as write_row does. `n` a multiple of 4.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    norm_sums(const float* from, int each, const float* weight, int n, float eps, float* floats, __half* halves,
              uint8_t* plain, uint8_t* rotated) {
    extern __shared__ __align__(16) float sums[];
    const size_t token = blockIdx.x;
    const int first = threadIdx.x * NEIGHBOURS, step = blockDim.x * NEIGHBOURS;
    from += token * each * n;
    for (int at = first; at < n; at += step) {
        float sum[NEIGHBOURS] = {};
        add_rows(from, each, n, at, sum);
        *reinterpret_cast<float4*>(sums + at) = {sum[0], sum[1], sum[2], sum[3]};
    }
    float values[NEIGHBOURS];
    load_neighbours(weight, n, first, values);
    __syncthreads();
    float squares = 0.0f;
    for (int at = threadIdx.x; at < n; at += blockDim.x) {
        squares = fma(sums[at], sums[at], squares);
    }
    const float factor = rsqrtf(block_sum(squares) / n + eps);
    // Past the row's end too, as each warp rounds together.
    for (int at = first; at / step * step < n; at += step) {
        if (at != first) {
            load_neighbours(weight, n, at, values);
        }
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            values[k] = at < n ? __fmul_rn(values[k], __fmul_rn(sums[at + k], factor)) : 0.0f;
        }
        write_row(values, token, at, n, floats, halves, plain, rotated, nullptr);
    }
}

// The first of its four values that a thread of an activation takes of its row.
__device__ __forceinline__ int activated_at() {
    return (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS;
}

// A thread's `values` of `row`: `weight` times silu(gate) * up, the two clamped to `limit` when it is positive.
__device__ __forceinline__ void gated_values(const float* gate, const float* up, size_t row, float weight, int hidden,
                                             float limit, float (&values)[NEIGHBOURS]) {
    float gates[NEIGHBOURS];
    load_neighbours(gate + row * hidden, hidden, activated_at(), gates);
    load_neighbours(up + row * hidden, hidden, activated_at(), values);
    gate_neighbours(gates, values, weight, limit);
}

// Block (row, 1,024 values): each of a row's `hidden` values, a multiple of 4, becomes its row's weight times
// silu(gate) * up, the two clamped to `limit` when it is positive, written as write_row does, the floats in
// place of the gate where `in_place`. Unless `named` is null, the rows are those it names.
extern "C" __global__ void __launch_bounds__(256)
    activate(float* gate, const float* up, const float* weights, int hidden, float limit, int in_place,
             __half* halves, uint8_t* plain, uint8_t* rotated, const unsigned* taken, const unsigned* named) {
    const size_t row = named != nullptr ? named[blockIdx.x] : blockIdx.x;
    float values[NEIGHBOURS];
    gated_values(gate, up, row, weights[row], hidden, limit, values);
    write_row(values, row, activated_at(), hidden, in_place ? gate : nullptr, halves, plain, rotated, taken);
}

// As activate, each row's weight and Rounding those of `given`.
extern "C" __global__ void __launch_bounds__(256)
    activate_given(float* gate, const float* up, const __grid_constant__ GivenRows given, int hidden, float limit,
                   int in_place, __half* halves, uint8_t* plain, uint8_t* rotated) {
    const unsigned row = blockIdx.x, taken = given.taken[row];
    float values[NEIGHBOURS];
    gated_values(gate, up, row, given.weights[row], hidden, limit, values);
    write_row(values, row, activated_at(), hidden, in_place ? gate : nullptr, halves,
              taken == ROTATED ? nullptr : plain, taken == PLAIN ? nullptr : rotated, nullptr);
}

// As activate, each value x becoming its row's weight times the square of `limit * tanh(x / limit)` where it is
// positive, else zero.
extern "C" __global__ void __launch_bounds__(256)
    activate_squared(float* x, const float* weights, int hidden, float limit, int in_place, __half* halves,
                     uint8_t* plain, uint8_t* rotated, const unsigned* taken, const unsigned* named) {
    const size_t row = named != nullptr ? named[blockIdx.x] : blockIdx.x;
    float values[NEIGHBOURS];
    load_neighbours(x + row * hidden, hidden, activated_at(), values);
    square_values(values, weights[row], Divisor(limit));
    write_row(values, row, activated_at(), hidden, in_place ? x : nullptr, halves, plain, rotated, taken);
}

// As activate_squared, each row's weight and Rounding those of `given`.
extern "C" __global__ void __launch_bounds__(256)
    activate_squared_given(float* x, const __grid_constant__ GivenRows given, int hidden, float limit, int in_place,
                           __half* halves, uint8_t* plain, uint8_t* rotated) {
    const unsigned row = blockIdx.x, taken = given.taken[row];
    float values[NEIGHBOURS];
    load_neighbours(x + static_cast<size_t>(row) * hidden, hidden, activated_at(), values);
    square_values(values, given.weights[row], Divisor(limit));
    write_row(values, row, activated_at(), hidden, in_place ? x : nullptr, halves,
              taken == ROTATED ? nullptr : plain, taken == PLAIN ? nullptr : rotated, nullptr);
}

// Adds `from` to `to`, `n` floats, in place.
extern "C" __global__ void add(float* to, const float* from, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        to[i] = __fadd_rn(to[i], from[i]);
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

// Block (part, row): adds `bias`, unless it is null, to the row's logits its part holds, `n` a row, in place, and raises
// the row's `best`, which starts at zero, to the largest of their keys, as likeliest_key makes them. Blocks of 256
// threads.
extern "C" __global__ void __launch_bounds__(256) likeliest(float* __restrict__ logits, const float* __restrict__ bias,
                                                            int n, unsigned long long* best) {
    __shared__ unsigned long long most[256];
    float* row = logits + static_cast<size_t>(blockIdx.y) * n;
    unsigned long long key = 0ull;
    // TODO: load 8 at once: 5 rows of 248,320 in 7.01 us for 8.33 on an A40, 6.88 for 8.82 on an RTX 2080 Ti.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float value = row[i];
        if (bias != nullptr) {
            value = __fadd_rn(value, bias[i]);
            row[i] = value;
        }
        key = max(key, likeliest_key(value, static_cast<unsigned>(i)));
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

// The logits a thread of find_likeliest holds at most, the warps that call it, and the most tokens they pick of a part.
constexpr int LIKELIEST_HELD = 16, LIKELIEST_WARPS = 8, MOST_LIKELIEST = 128;

// Has a block of LIKELIEST_WARPS warps write the keys of the `most` likeliest of the logits its part of `row` holds, `n` in
// all, to `found`, highest first and zeros past the last; as likeliest_key makes them. A round finds one key.
__device__ __forceinline__ void find_likeliest(const float* row, int n, int most,
                                               unsigned long long (&highest_of)[2][LIKELIEST_WARPS],
                                               unsigned long long* found) {
    const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    const int first = blockIdx.x * blockDim.x + thread, step = gridDim.x * blockDim.x;
    unsigned order[LIKELIEST_HELD];
    float value[LIKELIEST_HELD];
#pragma unroll
    for (int j = 0; j < LIKELIEST_HELD; ++j) {
        const int i = first + step * j;
        value[j] = i < n ? row[i] : -INFINITY;
    }
#pragma unroll
    for (int j = 0; j < LIKELIEST_HELD; ++j) {
        order[j] = static_cast<unsigned>(likeliest_key(value[j], 0u) >> 32);
    }
    // The highest of the thread's own keys, and where it holds it.
    int own_at = 0;
    const auto own_highest = [&]() {
        unsigned own = 0u;
#pragma unroll
        for (int j = 0; j < LIKELIEST_HELD; ++j) {
            own_at = order[j] > own ? j : own_at;
            own = max(own, order[j]);
        }
        const unsigned at = static_cast<unsigned>(first + step * own_at);
        return own == 0u ? 0ull : static_cast<unsigned long long>(own) << 32 | ~at;
    };
    unsigned long long own = own_highest();
    for (int round = 0; round < most; ++round) {
        const unsigned long long highest = warp_max(own);
        // The warps' highest in this round lie beside those of the round before, which slower threads may still read.
        if (lane == 0) {
            highest_of[round % 2][warp] = highest;
        }
        __syncthreads();
        unsigned long long top = 0ull;
#pragma unroll
        for (int w = 0; w < LIKELIEST_WARPS; ++w) {
            top = max(top, highest_of[round % 2][w]);
        }
        if (thread == 0) {
            found[round] = top;
        }
        if (own == top) {
#pragma unroll
            for (int j = 0; j < LIKELIEST_HELD; ++j) {
                order[j] = j == own_at ? 0u : order[j];
            }
            own = own_highest();
        }
    }
    __syncthreads();
}

// Block (part, row): the keys of the `most` likeliest of the logits its part of the row holds, `n` a row, as
// find_likeliest gives them, into its place in `keys`. Blocks of 256 threads.
extern "C" __global__ void __launch_bounds__(256) part_likeliest(const float* __restrict__ logits, int n, int most,
                                                                 unsigned long long* __restrict__ keys) {
    __shared__ unsigned long long highest_of[2][LIKELIEST_WARPS], found[MOST_LIKELIEST];
    find_likeliest(logits + static_cast<size_t>(blockIdx.y) * n, n, most, highest_of, found);
    if (threadIdx.x < most) {
        keys[(static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * most + threadIdx.x] = found[threadIdx.x];
    }
}

// The ids that a block of candidate_rows picks.
constexpr int CANDIDATES = 8;

// Copies the rows of `from` that `keys` name to those of `to`, `width` values each, a zero key's from the first row.
template <typename T>
__device__ __forceinline__ void copy_candidates(const T* __restrict__ from, T* __restrict__ to, int width,
                                                const unsigned long long* keys) {
    for (int c = 0; c < CANDIDATES; ++c) {
        const T* row = from + (keys[c] == 0ull ? 0u : ~static_cast<unsigned>(keys[c])) * static_cast<size_t>(width);
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            to[c * width + i] = row[i];
        }
    }
}

// Block of 256 threads: the keys of the CANDIDATES likeliest of the `n` logits its part holds, as find_likeliest gives
// them, into its place in `keys`, and their rows of `from`, `width` bytes each, an even count, into its place in `to`.
extern "C" __global__ void __launch_bounds__(256)
    candidate_rows(const float* __restrict__ logits, int n, const uint8_t* __restrict__ from, uint8_t* __restrict__ to,
                   int width, unsigned long long* __restrict__ keys) {
    __shared__ unsigned long long highest_of[2][LIKELIEST_WARPS], found[CANDIDATES];
    find_likeliest(logits, n, CANDIDATES, highest_of, found);
    const size_t place = static_cast<size_t>(blockIdx.x) * CANDIDATES;
    if (threadIdx.x < CANDIDATES) {
        keys[place + threadIdx.x] = found[threadIdx.x];
    }
    to += place * width;
    if (width % 4 == 0) {
        copy_candidates(reinterpret_cast<const unsigned*>(from), reinterpret_cast<unsigned*>(to), width / 4, found);
    } else {
        copy_candidates(reinterpret_cast<const uint16_t*>(from), reinterpret_cast<uint16_t*>(to), width / 2, found);
    }
}

// The logit of a key that likeliest_key made, but for zero.
__device__ __forceinline__ float likeliest_value(unsigned long long key) {
    const unsigned order = static_cast<unsigned>(key >> 32);
    return __uint_as_float((order & 0x80000000u) != 0u ? order ^ 0x80000000u : ~order);
}

// Blocks of 256 threads: the first writes to `pick` which is the likeliest of the `later` ids after the first `n` and of the
// candidates that candidate_rows named in `keys`, by their logits in `exact` in that order, all ones where none is finite;
// each writes behind it its part of sum exp(logit - that one's) over all the ids, the others' logits in `logits`.
extern "C" __global__ void __launch_bounds__(256)
    likeliest_candidate(const float* __restrict__ logits, int n, const unsigned long long* __restrict__ keys,
                        const float* __restrict__ exact, int later, unsigned* __restrict__ pick) {
    __shared__ unsigned long long highest_of[LIKELIEST_WARPS];
    const int thread = threadIdx.x, named = later + gridDim.x * CANDIDATES;
    unsigned long long top = 0ull;
    for (int i = thread; i < named; i += blockDim.x) {
        const unsigned long long key = i < later ? ~0ull - (n + i) : keys[i - later];
        top = key == 0ull ? top : max(top, likeliest_key(exact[i], ~static_cast<unsigned>(key)));
    }
    top = warp_max(top);
    if (thread % 32 == 0) {
        highest_of[thread / 32] = top;
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < LIKELIEST_WARPS; ++w) {
        top = max(top, highest_of[w]);
    }
    const float highest = top == 0ull ? 0.0f : likeliest_value(top);
    const int place = blockIdx.x * CANDIDATES;
    unsigned id[CANDIDATES];
    float own[CANDIDATES];
#pragma unroll
    for (int c = 0; c < CANDIDATES; ++c) {
        id[c] = ~static_cast<unsigned>(keys[place + c]);
        own[c] = exact[later + place + c];
    }
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + thread; i < n + later; i += gridDim.x * blockDim.x) {
        float value = i < n ? logits[i] : exact[i - n];
#pragma unroll
        for (int c = 0; c < CANDIDATES; ++c) {
            value = id[c] == static_cast<unsigned>(i) ? own[c] : value;
        }
        if (value > -INFINITY) {
            sum += expf(value - highest);
        }
    }
    sum = block_sum(sum);
    if (thread == 0) {
        pick[1 + blockIdx.x] = __float_as_uint(sum);
        if (blockIdx.x == 0) {
            pick[0] = top == 0ull ? ~0u : ~static_cast<unsigned>(top);
        }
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

// Pools each group of `ratio` rows of `keys`, `width` floats a row, into a row of `out`, value by value:
// weighed by a softmax of the group's `scores` for that value, to which `places`, where given, adds a row for each place in
// a group, as the host pools. A thread a value.
extern "C" __global__ void pool_groups(const float* keys, const float* scores, const float* places, float* out,
                                       int width, int groups, int ratio) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(groups) * width) {
        return;
    }
    const size_t at = i / width * ratio * width + i % width;
    const auto score = [&](int s) {
        const float own = scores[at + static_cast<size_t>(s) * width];
        return places != nullptr ? own + places[static_cast<size_t>(s) * width + i % width] : own;
    };
    float most = -INFINITY;
    for (int s = 0; s < ratio; ++s) {
        most = fmaxf(most, score(s));
    }
    float total = 0.0f;
    for (int s = 0; s < ratio; ++s) {
        total += expf(score(s) - most);
    }
    float pooled = 0.0f;
    for (int s = 0; s < ratio; ++s) {
        pooled += keys[at + static_cast<size_t>(s) * width] * (expf(score(s) - most) / total);
    }
    out[i] = pooled;
}

// Block (stream, token): the gate of an n-gram embedding on one of a token's `copies` streams, `dim` values each, from
// how far the stream's key, rows of `key_stride` floats a token, matches it, both scaled to a root mean square of one.
// Where `key_weight` is null, `weight` weighs each product and `scale` the sum; else the two norm the stream and its key
// and the sum is over the root of `dim`. Adds the token's row of `values`, `value_stride` floats apart, times the gate
// to the stream, or where `gated` is given writes it there, and that normed by `norm` to `normed`.
extern "C" __global__ void ngram_gate(const float* __restrict__ keys, int key_stride, const float* __restrict__ values,
                                      int value_stride, float* __restrict__ streams, const float* __restrict__ weight,
                                      const float* __restrict__ key_weight, float scale,
                                      const float* __restrict__ norm, float* __restrict__ gated,
                                      float* __restrict__ normed, int dim, int copies, float eps) {
    const size_t copy = blockIdx.x, token = blockIdx.y;
    const size_t row = (token * copies + copy) * dim;
    const float* key = keys + token * key_stride + copy * dim;
    const float* value = values + token * value_stride;
    const float* stream = streams + row;
    const float* w = weight + copy * dim;
    const float* kw = key_weight == nullptr ? nullptr : key_weight + copy * dim;
    float stream_squares = 0.0f, key_squares = 0.0f, value_squares = 0.0f, matched = 0.0f;
    // TODO: load several steps before their sums: at most 0.02 ms a token less on DeepSeek (A40).
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float s = stream[j], k = key[j];
        stream_squares += s * s;
        key_squares += k * k;
        if (kw == nullptr) {
            matched += s * w[j] * k;
        } else {
            matched += k * kw[j] * s * w[j];
        }
        if (gated != nullptr) {
            value_squares += value[j] * value[j];
        }
    }
    // TODO: join the sums and gate once a block: Qwen4 in 4.3 us for 4.6 on an A40, 6.0 for 6.7 on an RTX 2080 Ti.
    stream_squares = block_sum(stream_squares);
    key_squares = block_sum(key_squares);
    matched = block_sum(matched);
    const float by_stream = rsqrtf(stream_squares / dim + eps), by_key = rsqrtf(key_squares / dim + eps);
    const float similarity =
        kw == nullptr ? matched * by_stream * by_key * scale : matched * by_key * by_stream / sqrtf(dim);
    const float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(similarity), 1e-6f)), similarity));
    if (gated == nullptr) {
        for (int j = threadIdx.x; j < dim; j += blockDim.x) {
            streams[row + j] += gate * value[j];
        }
        return;
    }
    const float factor = rsqrtf(gate * gate * block_sum(value_squares) / dim + eps);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float g = value[j] * gate;
        gated[row + j] = g;
        normed[row + j] = g * factor * norm[copy * dim + j];
    }
}

// Block (stream, token): adds to one of a token's `copies` streams, `dim` values each, the value that its n-grams looked
// up times a gate and the stream's floats of `offsets`. The token's row of `rows` holds a key for each stream and then the
// value, `bias` added to them all; `norm` norms the value, and the gate is ngram_gate's by `weight` and `scale`. A token
// whose byte of `apart` is set is left as it is, none where that is null.
extern "C" __global__ void __launch_bounds__(256)
    ngram_signal(const float* __restrict__ rows, const float* __restrict__ bias, float* __restrict__ streams,
                 const float* __restrict__ weight, float scale, const float* __restrict__ norm,
                 const float* __restrict__ offsets, const uint8_t* __restrict__ apart, int dim, int copies, float eps) {
    constexpr int SUMS = 4, WARPS = 8;
    __shared__ float partial[SUMS][WARPS];
    const size_t copy = blockIdx.x, token = blockIdx.y;
    if (apart != nullptr && apart[token] != 0) {
        return;
    }
    const float* row = rows + token * (copies + 1) * dim;
    const float *key = row + copy * dim, *value = row + static_cast<size_t>(copies) * dim;
    const float *key_bias = bias + copy * dim, *value_bias = bias + static_cast<size_t>(copies) * dim;
    float* stream = streams + (token * copies + copy) * dim;
    const float *w = weight + copy * dim, *offset = offsets + copy * dim;
    // The squares of the stream, its key and the value, and how far the first two match.
    float own[SUMS] = {};
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float s = stream[j], k = key[j] + key_bias[j], v = value[j] + value_bias[j];
        own[0] = fmaf(s, s, own[0]);
        own[1] = fmaf(k, k, own[1]);
        own[2] = fmaf(v, v, own[2]);
        own[3] = fmaf(s * w[j], k, own[3]);
    }
#pragma unroll
    for (int i = 0; i < SUMS; ++i) {
        own[i] = warp_sum(own[i]);
        if (threadIdx.x % 32 == 0) {
            partial[i][threadIdx.x / 32] = own[i];
        }
    }
    __syncthreads();
    float sums[SUMS] = {};
#pragma unroll
    for (int i = 0; i < SUMS; ++i) {
#pragma unroll
        for (int warp = 0; warp < WARPS; ++warp) {
            sums[i] += partial[i][warp];
        }
    }
    const float similarity = sums[3] * rsqrtf(sums[0] / dim + eps) * rsqrtf(sums[1] / dim + eps) * scale;
    const float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(similarity), 1e-6f)), similarity));
    const float factor = rsqrtf(sums[2] / dim + eps);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        stream[j] = fmaf(gate + offset[j], (value[j] + value_bias[j]) * factor * norm[j], stream[j]);
    }
}

// Block (copy, token, part), a thread four neighbours: the next-token layer's input, in the even parts the embedding
// normed by `enorm`, in the odd ones behind it stream `copy` normed by `hnorm`, and its int8 row in `rows` unless null.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    next_rows(const float* __restrict__ embedded, const float* __restrict__ streams, const float* __restrict__ enorm,
              const float* __restrict__ hnorm, float* __restrict__ out, int dim, float eps, uint8_t* rows) {
    const size_t copy = blockIdx.x, token = blockIdx.y, row = token * gridDim.x + copy;
    const int half = blockIdx.z % 2, parts = gridDim.z / 2, lane = threadIdx.x % 32, cols = 2 * dim;
    const float* from = half == 0 ? embedded + token * dim : streams + row * dim;
    const float* by = half == 0 ? enorm : hnorm + copy * dim;
    const int first = (blockIdx.z / 2 * blockDim.x + threadIdx.x) * NEIGHBOURS;
    // Loaded ahead of the sum, which waits for its own loads.
    float values[NEIGHBOURS], scales[NEIGHBOURS];
    load_neighbours(from, dim, first, values);
    load_neighbours(by, dim, first, scales);
    // TODO: sum long passes without tests for a row's end: 1,024 tokens in 156 us for 164 on an A40, but 64 in 6.1 for 5.7.
    const float factor = rsqrtf(norm_squares<float>(from, dim) / dim + eps);
    uint8_t* int8_row = rows == nullptr ? nullptr : rows + row * int8_row_bytes(cols);
    for (int j = first; j - lane * NEIGHBOURS < dim; j += parts * blockDim.x * NEIGHBOURS) {
        if (j > first) {
            load_neighbours(from, dim, j, values);
            load_neighbours(by, dim, j, scales);
        }
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            values[k] = __fmul_rn(__fmul_rn(values[k], factor), scales[k]);
        }
        const int at = j < dim ? half * dim + j : cols;
        if (at < cols) {
            *reinterpret_cast<float4*>(out + row * cols + at) = {values[0], values[1], values[2], values[3]};
        }
        if (int8_row != nullptr) {
            round_groups(values, int8_row, cols, at, lane);
        }
    }
}

// Block (row, 1,024 values), a thread four neighbours: each of the `dim` values of a row of `x` times its weight in the
// first row of `base` plus its group's gate, and that of the row before, which the first has none of, times those of the
// second; into `out`, or added to it where `adds`. A row's gates, `dim / group` for each of the two, lie `stride` apart.
extern "C" __global__ void __launch_bounds__(256)
    convolve_rows(const float* __restrict__ x, const float* __restrict__ base, const float* __restrict__ gates,
                  float* __restrict__ out, int dim, int group, int stride, int adds) {
    const size_t row = blockIdx.x;
    const int at = (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS;
    if (at >= dim) {
        return;
    }
    const float* gate = gates + row * stride + at / group;
    float sums[NEIGHBOURS] = {};
    float* to = out + row * dim;
    if (adds) {
        load_neighbours(to, dim, at, sums);
    }
    for (int back = 0; back < 2 && back <= static_cast<int>(row); ++back) {
        float values[NEIGHBOURS], weights[NEIGHBOURS];
        load_neighbours(x + (row - back) * dim, dim, at, values);
        load_neighbours(base + back * dim, dim, at, weights);
        const float gated = gate[back * (dim / group)];
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            sums[k] = fmaf(__fadd_rn(weights[k], gated), values[k], sums[k]);
        }
    }
    *reinterpret_cast<float4*>(to + at) = {sums[0], sums[1], sums[2], sums[3]};
}

// Block (part, token): the mean of a token's `copies` streams of `dim` values, at the start of its row of `out`, rows of
// `stride` values.
extern "C" __global__ void __launch_bounds__(256) mean_streams(const float* __restrict__ streams,
                                                               float* __restrict__ out, int copies, int dim,
                                                               int stride) {
    const size_t token = blockIdx.y;
    const float* from = streams + token * copies * dim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x) {
        float sum = from[i];
        for (int copy = 1; copy < copies; ++copy) {
            sum = __fadd_rn(sum, from[copy * dim + i]);
        }
        out[token * stride + i] = __fdiv_rn(sum, static_cast<float>(copies));
    }
}
