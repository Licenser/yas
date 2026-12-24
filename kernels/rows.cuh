// Kernels over rows of floats that any model runs: norms, gathers and sums of rows, and the routing and
// activation of experts.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "int8.cuh"
#include "reduce.cuh"
#include "route.cuh"

// Block (row, part): scales the row of `x`, `n` floats, to a root mean square of one, then by its `n` floats of
// `weight`, which the rows take `groups` parts of in turn, into `out`. Where `as_host` the squares are summed in double
// and rounded as the host does, else in float. Unless `rows` is null, each `groups` rows also go there as one int8 row,
// `n` a multiple of 32. A block writes every gridDim.y-th stretch of blockDim.x values from its part on, having summed
// the whole row, so a row's values are the same in any number of parts; `out` may be `x` where a row is one part.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    norm_rows(const float* x, float* out, const float* weight, int n, int groups, float eps, int as_host,
              uint8_t* rows) {
    const size_t row = blockIdx.x;
    const float* from = x + row * n;
    const float* by = weight + (row % groups) * n;
    const int first = blockIdx.y * blockDim.x + threadIdx.x;
    float value = 0.0f, scale = 0.0f;
    if (first < n) {
        value = from[first];
        scale = by[first];
    }
    // A float's square is exact in double, so there the sum alone rounds.
    const float factor = as_host ? 1.0f / sqrtf(static_cast<float>(norm_squares<double>(from, n) / n) + eps)
                                 : rsqrtf(norm_squares<float>(from, n) / n + eps);
    const int cols = groups * n;
    uint8_t* int8_row = rows == nullptr ? nullptr : rows + row / groups * int8_row_bytes(cols);
    for (int j = first; j < n; j += gridDim.y * blockDim.x) {
        if (j > first) {
            value = from[j];
            scale = by[j];
        }
        const float scaled = __fmul_rn(scale, __fmul_rn(value, factor));
        out[row * n + j] = scaled;
        if (int8_row != nullptr) {
            round_group(scaled, int8_row, cols, (static_cast<int>(row % groups) * n + j) / 32, threadIdx.x % 32);
        }
    }
}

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
    const float variance = norm_squares_of<float>(n, [&](int j) { return from[j] - mean; }) / n;
    const float factor = rsqrtf(variance + eps);
    for (int j = blockIdx.y * blockDim.x + threadIdx.x; j < n; j += gridDim.y * blockDim.x) {
        const float value = (from[j] - mean) * factor * weight[j] + bias[j];
        out[row * n + j] = value;
        if (rows != nullptr) {
            round_group(value, rows + row * int8_row_bytes(n), n, j / 32, threadIdx.x % 32);
        }
    }
}

// The most residual streams a token has.
constexpr int MOST_STREAMS = 8;

// Steps through its token's row whose sums a thread of read_streams keeps from its norm to its write.
constexpr int KEPT_SUMS = 4;

// Block (token, part), a thread four neighbours of the row: sums the token's `count` streams of `n` floats, a multiple
// of 4, which lie one after another in `streams`, each times its float of `weights`, and norms the sum by the `n` floats
// of `norm` as norm_rows does, its squares summed in float, into `out`; the int8 rows and the parts are as there.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    read_streams(const float* streams, const float* weights, const float* norm, float* out, int count, int n,
                 float eps, uint8_t* rows) {
    const size_t token = blockIdx.x;
    const float* from = streams + token * count * n;
    float by[MOST_STREAMS];
#pragma unroll
    for (int c = 0; c < MOST_STREAMS; ++c) {
        by[c] = c < count ? weights[c] : 0.0f;
    }
    const auto sum = [&](int j, float(&sums)[NEIGHBOURS]) {
        float held[MOST_STREAMS][NEIGHBOURS];
#pragma unroll
        for (int c = 0; c < MOST_STREAMS; ++c) {
            load_neighbours(from + static_cast<size_t>(c) * n, c < count ? n : 0, j, held[c]);
        }
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            sums[k] = 0.0f;
#pragma unroll
            for (int c = 0; c < MOST_STREAMS; ++c) {
                sums[k] = c < count ? fmaf(by[c], held[c][k], sums[k]) : sums[k];
            }
        }
    };
    const int first = threadIdx.x * NEIGHBOURS, stretch = blockDim.x * NEIGHBOURS;
    float kept[KEPT_SUMS][NEIGHBOURS];
    float squares = 0.0f;
#pragma unroll
    for (int step = 0; step < KEPT_SUMS; ++step) {
        const int j = first + step * stretch;
        if (j < n) {
            sum(j, kept[step]);
#pragma unroll
            for (int k = 0; k < NEIGHBOURS; ++k) {
                squares = fmaf(kept[step][k], kept[step][k], squares);
            }
        }
    }
    for (int j = first + KEPT_SUMS * stretch; j < n; j += stretch) {
        float sums[NEIGHBOURS];
        sum(j, sums);
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            squares = fmaf(sums[k], sums[k], squares);
        }
    }
    const float factor = rsqrtf(block_sum(squares) / n + eps);
    const auto write = [&](int j, float(&values)[NEIGHBOURS]) {
        float scales[NEIGHBOURS];
        load_neighbours(norm, n, j, scales);
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            values[k] = values[k] * factor * scales[k];
        }
        if (j < n) {
            *reinterpret_cast<float4*>(out + token * n + j) = {values[0], values[1], values[2], values[3]};
        }
        if (rows != nullptr) {
            round_groups(values, rows + token * int8_row_bytes(n), n, j, threadIdx.x % 32);
        }
    };
    const int parts = gridDim.y, part = blockIdx.y;
#pragma unroll
    for (int step = 0; step < KEPT_SUMS; ++step) {
        if (step % parts == part && step * stretch < n) {
            write(first + step * stretch, kept[step]);
        }
    }
    for (int step = KEPT_SUMS; step * stretch < n; ++step) {
        if (step % parts == part) {
            float sums[NEIGHBOURS];
            sum(first + step * stretch, sums);
            write(first + step * stretch, sums);
        }
    }
}

// Replaces each of a token's `count` streams of `n` floats, an even number, which lie one after another in `streams`, by
// the sum of them all and of the token's row of `update`, by the stream's `count + 1` floats of `weights`. A thread two
// neighbours of the `floats` of `update`.
extern "C" __global__ void write_streams(float* streams, const float* update, const float* weights, int count, int n,
                                         size_t floats) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    if (i >= floats) {
        return;
    }
    float2* at = reinterpret_cast<float2*>(streams + i / n * count * n + i % n);
    const size_t apart = n / 2;
    float2 held[MOST_STREAMS];
#pragma unroll
    for (int c = 0; c < MOST_STREAMS; ++c) {
        held[c] = c < count ? at[c * apart] : float2{};
    }
    const float2 added = *reinterpret_cast<const float2*>(update + i);
    for (int to = 0; to < count; ++to) {
        const float* by = weights + to * (count + 1);
        float2 sum = {by[count] * added.x, by[count] * added.y};
#pragma unroll
        for (int c = 0; c < MOST_STREAMS; ++c) {
            if (c < count) {
                sum = {fmaf(by[c], held[c].x, sum.x), fmaf(by[c], held[c].y, sum.y)};
            }
        }
        at[to * apart] = sum;
    }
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

// Picks a thread of `add_picks` loads at once.
constexpr int PICKS_AHEAD = 8;

// Adds a token's `picks` rows of `from` in order to its row of `to`, `from_zero` to zeros; one past `count` ends them.
extern "C" __global__ void add_picks(const float* from, const unsigned* picks, float* to, int per_token, int count,
                                     int width, int tokens, int from_zero) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(tokens) * width) {
        return;
    }
    const size_t token = i / width, column = i % width;
    float sum = from_zero ? 0.0f : to[i];
    bool more = true;
    for (int first = 0; first < per_token && more; first += PICKS_AHEAD) {
        unsigned rows[PICKS_AHEAD];
        float ahead[PICKS_AHEAD];
#pragma unroll
        for (int k = 0; k < PICKS_AHEAD; ++k) {
            rows[k] = first + k < per_token ? picks[token * per_token + first + k] : ~0u;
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

// Writes the activated `values` of `row`, a thread's neighbours from value `at` of its `hidden` on, a warp a run of 128,
// to each place that is not null: as floats, as f16, and as int8 rows rounded plainly and rotated. Where `taken` is
// given, a row is rounded only by the Rounding it names there.
__device__ __forceinline__ void write_activated(float (&values)[NEIGHBOURS], size_t row, int at, int hidden, float* floats,
                                                __half* halves, uint8_t* plain, uint8_t* rotated,
                                                const unsigned* taken) {
    const int lane = threadIdx.x % 32;
    const size_t first = row * hidden + at;
    if (floats != nullptr && at < hidden) {
        *reinterpret_cast<float4*>(floats + first) = {values[0], values[1], values[2], values[3]};
    }
    if (halves != nullptr && at < hidden) {
        const __half2 pairs[2] = {__floats2half2_rn(values[0], values[1]), __floats2half2_rn(values[2], values[3])};
        *reinterpret_cast<uint2*>(halves + first) = *reinterpret_cast<const uint2*>(pairs);
    }
    const size_t bytes = row * int8_row_bytes(hidden);
    if (plain != nullptr && (taken == nullptr || taken[row] == PLAIN)) {
        round_groups(values, plain + bytes, hidden, at, lane);
    }
    if (rotated != nullptr && (taken == nullptr || taken[row] == ROTATED)) {
        rotate_run(values, lane);
        round_groups(values, rotated + bytes, hidden, at, lane);
    }
}

// Block (row, 1,024 values): each of a row's `hidden` values, a multiple of 4, becomes its row's weight times
// silu(gate) * up, the two clamped to `limit` when it is positive, written as write_activated does, the floats in
// place of the gate where `in_place`.
extern "C" __global__ void __launch_bounds__(256)
    activate(float* gate, const float* up, const float* weights, int hidden, float limit, int in_place,
             __half* halves, uint8_t* plain, uint8_t* rotated, const unsigned* taken) {
    const size_t row = blockIdx.x;
    const int at = (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS;
    const float weight = weights[row];
    float gates[NEIGHBOURS], values[NEIGHBOURS];
    load_neighbours(gate + row * hidden, hidden, at, gates);
    load_neighbours(up + row * hidden, hidden, at, values);
#pragma unroll
    for (int k = 0; k < NEIGHBOURS; ++k) {
        float g = gates[k], u = values[k];
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float silu = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
        values[k] = __fmul_rn(weight, __fmul_rn(silu, u));
    }
    write_activated(values, row, at, hidden, in_place ? gate : nullptr, halves, plain, rotated, taken);
}

// As activate, each value x becoming its row's weight times the square of `limit * tanh(x / limit)` where it is
// positive, else zero.
extern "C" __global__ void __launch_bounds__(256)
    activate_squared(float* x, const float* weights, int hidden, float limit, int in_place, __half* halves,
                     uint8_t* plain, uint8_t* rotated, const unsigned* taken) {
    const size_t row = blockIdx.x;
    const int at = (blockIdx.y * blockDim.x + threadIdx.x) * NEIGHBOURS;
    const float weight = weights[row];
    float values[NEIGHBOURS];
    load_neighbours(x + row * hidden, hidden, at, values);
#pragma unroll
    for (int k = 0; k < NEIGHBOURS; ++k) {
        const float kept = values[k] > 0.0f ? __fmul_rn(limit, tanhf(__fdiv_rn(values[k], limit))) : 0.0f;
        values[k] = __fmul_rn(weight, __fmul_rn(kept, kept));
    }
    write_activated(values, row, at, hidden, in_place ? x : nullptr, halves, plain, rotated, taken);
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

// The logits a thread of part_likeliest holds at most, and the most tokens the kernel picks of a part.
constexpr int LIKELIEST_HELD = 16, MOST_LIKELIEST = 128;

// Block (part, row): the keys of the `most` likeliest of the logits its part of the row holds, `n` a row, highest first
// and zeros past the last, into its place in `keys`; as likeliest_key makes them. A round finds one key. Blocks of 256
// threads.
extern "C" __global__ void __launch_bounds__(256) part_likeliest(const float* __restrict__ logits, int n, int most,
                                                                 unsigned long long* __restrict__ keys) {
    constexpr int WARPS = 8;
    // The warps' highest in this round, beside those of the round before, which slower threads may still read.
    __shared__ unsigned long long highest_of[2][WARPS], found[MOST_LIKELIEST];
    const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    const float* row = logits + static_cast<size_t>(blockIdx.y) * n;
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
        if (lane == 0) {
            highest_of[round % 2][warp] = highest;
        }
        __syncthreads();
        unsigned long long top = 0ull;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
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
    if (thread < most) {
        keys[(static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * most + thread] = found[thread];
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
