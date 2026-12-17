// DeepSeek-V4.1's own kernels: the hyper-connections that carry its residual streams, and the Engram. The kernels
// every architecture runs, and the templates of those on the tensor cores, which each architecture's file instantiates.

#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cstdint>

#include "architecture.cuh"
#include "int8.cuh"
#include "reduce.cuh"
#include "select.cuh"

// The copies of a token's residual stream.
constexpr int COPIES = 4;
// A token's coefficients: COPIES pre, COPIES post, then comb by source copy and target copy.
constexpr int COEFFICIENTS = (2 + COPIES) * COPIES;

// What a hyper-connection adds to its projected values: a scale for pre, post and comb, and a base
// value for each coefficient.
struct HyperConstants {
    float scale[3];
    float base[COEFFICIENTS];
};

// The sums a part of a token's columns gives before any projection: the squares of its collapse
// and of its streams.
constexpr int PART_SQUARES = 2;

// The sums a part of a token's columns gives with a projection.
constexpr int PART_SUMS = PART_SQUARES + COEFFICIENTS;

// Most tokens a block of `hyper_post_parts` takes, and the warps of its blocks.
constexpr int PART_RUN = 96, PART_WARPS = 4;

// Lanes HALF apart give each other the half of their first 2 HALF values that the other keeps, and
// add what they get to the half they keep.
template <int HALF>
__device__ __forceinline__ void swap_halves(float (&v)[32], int lane) {
    const bool upper = (lane & HALF) != 0;
#pragma unroll
    for (int k = 0; k < HALF; ++k) {
        const float send = upper ? v[k] : v[k + HALF];
        const float keep = upper ? v[k + HALF] : v[k];
        v[k] = keep + __shfl_xor_sync(0xffffffffu, send, HALF);
    }
}

// The sum over the warp of value `lane` of each lane's 32, in lane `lane`: each step adds the
// partial sums `warp_sum` adds at that step, so every sum has its bits.
__device__ __forceinline__ float warp_sums(float (&v)[32]) {
    const int lane = threadIdx.x % 32;
    swap_halves<16>(v, lane);
    swap_halves<8>(v, lane);
    swap_halves<4>(v, lane);
    swap_halves<2>(v, lane);
    swap_halves<1>(v, lane);
    return v[0];
}

// For the `run` tokens from token blockIdx.y * run on, up to `tokens`, a column a thread from column
// blockIdx.x * blockDim.x on: adds its sublayer output `f` to its streams `x` as its coefficients `c`
// give, unless `f` is null; writes the streams' collapse by `c`'s pre into `out`, not yet
// normalized; and writes the part's sums into `parts`: the squares of the collapse and of the
// streams, then, unless `project` is null, the streams' product with each of its COEFFICIENTS rows
// of COPIES * n floats. A token's sums are the same bits whatever run of tokens its block takes.
extern "C" __global__ void __launch_bounds__(PART_WARPS * 32, 3)
    hyper_post_parts(const float* __restrict__ f, float* __restrict__ x, const float* __restrict__ c,
                     const float* __restrict__ project, float* __restrict__ out, float* __restrict__ parts,
                     int n, int tokens, int run) {
    // A token's sums by warp, in one of two halves, so that the warps write a token's sums while
    // others still read the token's before.
    __shared__ float partial[2][PART_WARPS][32];
    __shared__ float ks[PART_RUN][COEFFICIENTS];
    const int begin = blockIdx.y * run, end = min(tokens, begin + run);
    for (int i = threadIdx.x; i < (end - begin) * COEFFICIENTS; i += blockDim.x) {
        ks[i / COEFFICIENTS][i % COEFFICIENTS] = c[static_cast<size_t>(begin) * COEFFICIENTS + i];
    }
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const bool on = j < n;
    // The projection's rows go out first, so their reads overlap the streams'; a column past `n`
    // reads column 0 and weighs it by its zero streams.
    const int at = on ? j : 0;
    float w[COEFFICIENTS][COPIES] = {};
    if (project != nullptr) {
#pragma unroll
        for (int i = 0; i < COEFFICIENTS; ++i) {
#pragma unroll
            for (int s = 0; s < COPIES; ++s) {
                w[i][s] = project[(static_cast<size_t>(i) * COPIES + s) * n + at];
            }
        }
    }
    // The next token's streams and output load while the block sums this one's.
    float r_next[COPIES] = {}, f_next = 0.0f;
    const auto fetch = [&](int token) {
        if (on) {
            const float* streams = x + static_cast<size_t>(token) * COPIES * n;
#pragma unroll
            for (int s = 0; s < COPIES; ++s) {
                r_next[s] = streams[s * n + j];
            }
            if (f != nullptr) {
                f_next = f[static_cast<size_t>(token) * n + j];
            }
        }
    };
    fetch(begin);
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int sums = project != nullptr ? PART_SUMS : PART_SQUARES;
    for (int token = begin, half = 0; token < end; ++token, half ^= 1) {
        const float* k = ks[token - begin];
        float* streams = x + static_cast<size_t>(token) * COPIES * n;
        float r[COPIES];
#pragma unroll
        for (int s = 0; s < COPIES; ++s) {
            r[s] = r_next[s];
        }
        const float out_j = f_next;
        if (token + 1 < end) {
            fetch(token + 1);
        }
        if (on && f != nullptr) {
            float mixed[COPIES];
#pragma unroll
            for (int target = 0; target < COPIES; ++target) {
                mixed[target] = out_j * k[COPIES + target];
#pragma unroll
                for (int source = 0; source < COPIES; ++source) {
                    mixed[target] += r[source] * k[2 * COPIES + COPIES * source + target];
                }
            }
#pragma unroll
            for (int s = 0; s < COPIES; ++s) {
                r[s] = mixed[s];
                streams[s * n + j] = r[s];
            }
        }
        float a = 0.0f, squares = 0.0f;
#pragma unroll
        for (int s = 0; s < COPIES; ++s) {
            a += r[s] * k[s];
            squares += r[s] * r[s];
        }
        if (on) {
            out[static_cast<size_t>(token) * n + j] = a;
        }
        if (project != nullptr) {
            float v[32] = {a * a, squares};
#pragma unroll
            for (int i = 0; i < COEFFICIENTS; ++i) {
                float product = 0.0f;
#pragma unroll
                for (int s = 0; s < COPIES; ++s) {
                    product += w[i][s] * r[s];
                }
                v[PART_SQUARES + i] = product;
            }
            partial[half][warp][lane] = warp_sums(v);
        } else {
            const float collapsed = warp_sum(a * a), all = warp_sum(squares);
            if (lane < PART_SQUARES) {
                partial[half][warp][lane] = lane == 0 ? collapsed : all;
            }
        }
        __syncthreads();
        // Each warp adds up its share of the sums over the warps.
        const int each = (sums + PART_WARPS - 1) / PART_WARPS, i = warp * each + lane;
        if (lane < each && i < sums) {
            float total = 0.0f;
#pragma unroll
            for (int from = 0; from < PART_WARPS; ++from) {
                total += partial[half][from][i];
            }
            parts[(static_cast<size_t>(token) * gridDim.x + blockIdx.x) * sums + i] = total;
        }
    }
}

// Parts a thread of `hyper_finish` and `hyper_mix` loads at once.
constexpr int PARTS_AHEAD = 8;

// Sum `i` of the `count` parts of `stride` sums each, in eight neighbouring lanes, each adding every eighth part; the
// threads past the first `wanted` sums add nothing.
__device__ __forceinline__ float parts_sum(const float* parts, int count, int stride, int wanted) {
    const int i = threadIdx.x / 8, eighth = threadIdx.x % 8;
    float total = 0.0f;
    if (i < wanted) {
        // Several parts load at once, then add up in order.
        for (int first = eighth; first < count; first += 8 * PARTS_AHEAD) {
            float ahead[PARTS_AHEAD];
#pragma unroll
            for (int j = 0; j < PARTS_AHEAD; ++j) {
                const int p = first + 8 * j;
                ahead[j] = p < count ? parts[p * stride + i] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < PARTS_AHEAD; ++j) {
                total += ahead[j];
            }
        }
    }
    total += __shfl_xor_sync(0xffffffffu, total, 1);
    total += __shfl_xor_sync(0xffffffffu, total, 2);
    total += __shfl_xor_sync(0xffffffffu, total, 4);
    return total;
}

// For token blockIdx.y, a column a thread from column blockIdx.x * blockDim.x on: normalizes its collapse in `out`
// and scales it by `weight`, from the first of each of the `count` parts of `stride` sums `hyper_post_parts` wrote;
// its int8 row goes to `rows` unless null, `n` a multiple of 32.
extern "C" __global__ void hyper_finish(const float* parts, int count, int stride, float* out, const float* weight,
                                        float eps, int n, uint8_t* rows) {
    __shared__ float squares;
    const size_t token = blockIdx.y;
    const float total = parts_sum(parts + token * count * stride, count, stride, 1);
    if (threadIdx.x == 0) {
        squares = total;
    }
    __syncthreads();
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column < n) {
        const float scale = rsqrtf(squares / static_cast<float>(n) + eps);
        const float value = weight[column] * (out[token * n + column] * scale);
        out[token * n + column] = value;
        if (rows != nullptr) {
            round_group(value, rows + token * int8_row_bytes(n), n, column / 32, threadIdx.x % 32);
        }
    }
}

// Block (token), 8 threads a sum of a part: turns the projection of the token's streams of `n` columns, in the
// `count` parts `hyper_post_parts` wrote with one, into the token's coefficients in `m`, after scaling it by one over
// the streams' root mean square. Gates for pre and post, and comb made doubly stochastic by Sinkhorn's
// normalizations; lane `target + COPIES * source` of the first warp holds that comb value, and so does the lane 16 on.
extern "C" __global__ void hyper_mix(const float* parts, int count, float* m, const __grid_constant__ HyperConstants k,
                                     float norm_eps, float mix_eps, int iterations, int n) {
    __shared__ float sums[PART_SUMS];
    const size_t token = blockIdx.x;
    const float total = parts_sum(parts + token * count * PART_SUMS, count, PART_SUMS, PART_SUMS);
    if (threadIdx.x < 8 * PART_SUMS && threadIdx.x % 8 == 0) {
        sums[threadIdx.x / 8] = total;
    }
    __syncthreads();
    if (threadIdx.x >= 32) {
        return;
    }
    const float r = rsqrtf(sums[1] / static_cast<float>(COPIES * n) + norm_eps);
    float* x = m + token * COEFFICIENTS;
    const auto value = [&](int i) { return sums[PART_SQUARES + i]; };
    const int j = threadIdx.x % 16;
    const bool lead = threadIdx.x < 16;
    const int at = 2 * COPIES + j;
    float c = value(at) * r * k.scale[2] + k.base[at];
    if (lead && j < COPIES) {
        x[j] = sigmoid(value(j) * r * k.scale[0] + k.base[j]) + mix_eps;
    } else if (lead && j < 2 * COPIES) {
        x[j] = 2.0f * sigmoid(value(j) * r * k.scale[1] + k.base[j]);
    }
    // Lanes 1 and 2 apart share a source, lanes 4 and 8 apart a target.
    auto sum = [](float v, int near, int far) {
        v += __shfl_xor_sync(0xffffffffu, v, near);
        return v + __shfl_xor_sync(0xffffffffu, v, far);
    };
    float most = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
    c = expf(c - most);
    c = c / sum(c, 1, 2) + mix_eps;
    for (int round = 0; round < iterations; ++round) {
        if (round > 0) {
            c /= sum(c, 1, 2) + mix_eps;
        }
        c /= sum(c, 4, 8) + mix_eps;
    }
    if (lead) {
        x[at] = c;
    }
}

// Block (copy, token): adds the token's Engram value, the last `n` of its `(COPIES + 1) n` floats
// in `kv`, to that copy of its streams `x`, gated by how far the copy matches the copy's key.
extern "C" __global__ void engram_gate(float* x, const float* kv, const float* weight, int n, float eps,
                                       float scale) {
    const int copy = blockIdx.x;
    const size_t token = blockIdx.y;
    float* stream = x + (token * COPIES + copy) * n;
    const float* key = kv + token * (COPIES + 1) * n + static_cast<size_t>(copy) * n;
    const float* w = weight + static_cast<size_t>(copy) * n;
    float stream_squares = 0.0f, key_squares = 0.0f, matched = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float s = stream[j], k = key[j];
        stream_squares += s * s;
        key_squares += k * k;
        matched += s * w[j] * k;
    }
    stream_squares = block_sum(stream_squares);
    key_squares = block_sum(key_squares);
    matched = block_sum(matched);
    const float similarity = matched * rsqrtf(stream_squares / n + eps) * rsqrtf(key_squares / n + eps) * scale;
    const float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(similarity), 1e-6f)), similarity));
    const float* value = kv + token * (COPIES + 1) * n + static_cast<size_t>(COPIES) * n;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        stream[j] += gate * value[j];
    }
}

// The pair `a`, `b` turned by `cos` and `sin`, back when `direction` is -1, as the host turns it.
__device__ __forceinline__ float2 turn(float a, float b, float cos, float sin, float direction) {
    sin *= direction;
    return make_float2(__fsub_rn(__fmul_rn(a, cos), __fmul_rn(b, sin)),
                       __fadd_rn(__fmul_rn(a, sin), __fmul_rn(b, cos)));
}

// Turns the last `rope` floats of each head of each row of `x`, `heads` heads of `head_dim` a row, by
// the row's cosines and sines in `rotations`, `rope / 2` pairs of them a row; back when `direction`
// is -1. A thread a pair.
extern "C" __global__ void rope_rows(float* x, const float* rotations, int rows, int heads, int head_dim, int rope,
                                     float direction) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int pairs = rope / 2;
    if (i >= static_cast<size_t>(rows) * heads * pairs) {
        return;
    }
    const size_t row = i / (static_cast<size_t>(heads) * pairs);
    const int pair = static_cast<int>(i % pairs);
    const size_t head = i / pairs;
    float* at = x + head * head_dim + (head_dim - rope) + 2 * pair;
    const float* rotation = rotations + (row * pairs + pair) * 2;
    const float2 turned = turn(at[0], at[1], rotation[0], rotation[1], direction);
    at[0] = turned.x;
    at[1] = turned.y;
}

constexpr float FP8_MAX = 448.0f;

// 2 to the power of the ceiling of the logarithm of a positive normal `x`, read off its bits.
__device__ __forceinline__ float pow2_ceil(float x) {
    const unsigned bits = __float_as_uint(x);
    const unsigned up = (bits & 0x7fffffu) != 0 ? 1u : 0u;
    return __uint_as_float((((bits >> 23) & 0xffu) + up) << 23);
}

// The e4m3 value nearest `x`, ties to even; magnitudes past 448 saturate. Each case is computed and one picked,
// so that a warp does not diverge.
__device__ __forceinline__ float e4m3(float x) {
    const float magnitude = fabsf(x);
    const unsigned bits = __float_as_uint(magnitude);
    const float normal = __uint_as_float((bits + 0x7ffffu + ((bits >> 20) & 1u)) & ~0xfffffu);
    // Below 2^-6 the steps are 2^-9, the spacing of floats from 2^14.
    const float subnormal = (magnitude + 16384.0f) - 16384.0f;
    const float rounded = magnitude >= FP8_MAX ? FP8_MAX : magnitude < 1.0f / 64.0f ? subnormal : normal;
    return copysignf(rounded, x);
}

// One over a power of two `x`, read off its bits.
__device__ __forceinline__ float pow2_inverse(float x) { return __uint_as_float((254u << 23) - __float_as_uint(x)); }

// `value`, one of a block of 32 held one a lane, rounded to e4m3 by the power of two that fits the
// block's largest magnitude under 448.
__device__ __forceinline__ float fp8(float value) {
    const float scale = pow2_ceil(fmaxf(warp_max(fabsf(value)), 1e-4f) * (1.0f / FP8_MAX));
    return e4m3(fminf(fmaxf(value / scale, -FP8_MAX), FP8_MAX)) * scale;
}

// Keys' floats a thread of `finish_keys` holds.
constexpr int KEYS_HELD = 2;

// Block (token): finishes the token's key row of `n` floats, at most KEYS_HELD a thread and a multiple of 32, in
// `keys`: normed by `weight` as `norm_rows` does, its last `rope` floats turned by the token's row of `rotations` as
// `rope_rows` does, rounded as `fp8_rows` does; also in f16 into the token's row of `halves`, unless null.
extern "C" __global__ void __launch_bounds__(256)
    finish_keys(float* __restrict__ keys, const float* __restrict__ weight, const float* __restrict__ rotations,
                uint16_t* __restrict__ halves, int n, int rope, float eps) {
    const int tail = n - rope;
    const size_t token = blockIdx.x;
    float* row = keys + token * n;
    const float2* turns = reinterpret_cast<const float2*>(rotations + token * rope);
    float value[KEYS_HELD], by[KEYS_HELD];
    float2 rotation[KEYS_HELD];
#pragma unroll
    for (int k = 0; k < KEYS_HELD; ++k) {
        const int d = threadIdx.x + k * blockDim.x;
        value[k] = d < n ? row[d] : 0.0f;
        by[k] = d < n ? weight[d] : 0.0f;
        rotation[k] = d < n && d >= tail ? turns[(d - tail) / 2] : make_float2(1.0f, 0.0f);
    }
    double squares = 0.0;
#pragma unroll
    for (int k = 0; k < KEYS_HELD; ++k) {
        // A float's square is exact in double, so the sum alone rounds.
        squares = __fma_rn(static_cast<double>(value[k]), static_cast<double>(value[k]), squares);
    }
    const float mean = static_cast<float>(block_sum(squares) / n);
    const float scale = 1.0f / sqrtf(mean + eps);
#pragma unroll
    for (int k = 0; k < KEYS_HELD; ++k) {
        const int d = threadIdx.x + k * blockDim.x;
        float key = __fmul_rn(by[k], __fmul_rn(value[k], scale));
        // A rotated pair sits in neighbouring lanes, its first value in the even one.
        const float partner = __shfl_xor_sync(0xffffffffu, key, 1);
        if (d >= tail) {
            const bool first = d % 2 == 0;
            const float2 turned = first ? turn(key, partner, rotation[k].x, rotation[k].y, 1.0f)
                                        : turn(partner, key, rotation[k].x, rotation[k].y, 1.0f);
            key = first ? turned.x : turned.y;
        }
        key = fp8(key);
        if (d < n) {
            row[d] = key;
            if (halves != nullptr) {
                halves[token * n + d] = __half_as_ushort(__float2half_rn(key));
            }
        }
    }
}

// Rounds each block of 32 floats of `x`, `n` in all, to e4m3 as the host does. A warp a block.
extern "C" __global__ void fp8_rows(float* x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = fp8(x[i]);
    }
}

// Copies `width` floats of each of `rows` rows: from `from_offset` in rows of `from_width` to
// `to_offset` in rows of `to_width`.
extern "C" __global__ void copy_columns(const float* from, int from_width, int from_offset, float* to, int to_width,
                                        int to_offset, int width, int rows) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(rows) * width) {
        const size_t row = i / width, j = i % width;
        to[row * to_width + to_offset + j] = from[row * from_width + from_offset + j];
    }
}

// Row `row` of the keys a token attends to, numbered across `window` slots of a ring, then the
// chunk's `tokens` rows, then the compressed rows.
__device__ __forceinline__ const float* key_row(const float* ring, const float* chunk, const float* compressed,
                                                unsigned window, unsigned tokens, unsigned row, int head_dim) {
    return row < window            ? ring + static_cast<size_t>(row) * head_dim
           : row < window + tokens ? chunk + static_cast<size_t>(row - window) * head_dim
                                   : compressed + static_cast<size_t>(row - window - tokens) * head_dim;
}

// The widest head attention takes, and how many of its rows a block holds at once.
constexpr int MOST_DIMS = 512;
constexpr int TILE = 8;

// Floats a part leaves for a head: its running maximum, its total weight at that maximum, and its
// weighted sum of `head_dim` values.
__device__ __forceinline__ size_t part_floats(int head_dim) { return static_cast<size_t>(head_dim) + 2; }

// Block (token, eight heads, part), a warp a head: each head of the token's query in `queries`
// attends over its part of the `counts[token]` key rows its list in `lists` names, `stride` entries
// a token and `part` rows a part, each key also its value. It leaves its running maximum, total
// weight and weighted sum in `parts`, `most_parts` slots a token's head. A lane holds the dims 32
// apart from its own.
extern "C" __global__ void __launch_bounds__(256)
    attend_part(float* parts, const float* queries, const float* ring, const float* chunk, const float* compressed,
                int window, int tokens, const unsigned* lists, const int* counts, int stride, int part,
                int most_parts, int heads, int head_dim, float scale) {
    __shared__ __align__(16) float tile[TILE * MOST_DIMS];
    const int token = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int begin = blockIdx.z * part, end = min(counts[token], begin + part);
    if (begin >= end) {
        return;
    }
    const int head = blockIdx.y * 8 + warp, per_lane = head_dim / 32;
    const bool active = head < heads;
    const unsigned* list = lists + static_cast<size_t>(token) * stride;
    const float* query = queries + (static_cast<size_t>(token) * heads + (active ? head : 0)) * head_dim;
    float q[MOST_DIMS / 32], acc[MOST_DIMS / 32];
#pragma unroll
    for (int i = 0; i < MOST_DIMS / 32; ++i) {
        q[i] = i < per_lane ? query[lane + 32 * i] : 0.0f;
        acc[i] = 0.0f;
    }
    float most = -INFINITY, total = 0.0f;
    for (int first = begin; first < end; first += TILE) {
        const int here = min(TILE, end - first);
        __syncthreads();
        for (int i = threadIdx.x; i < here * head_dim / 4; i += blockDim.x) {
            const int k = i / (head_dim / 4), j = i % (head_dim / 4);
            const float* key = key_row(ring, chunk, compressed, window, tokens, list[first + k], head_dim);
            const float4* row = reinterpret_cast<const float4*>(key);
            reinterpret_cast<float4*>(tile)[k * (head_dim / 4) + j] = row[j];
        }
        __syncthreads();
        float scores[TILE];
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float partial = 0.0f;
#pragma unroll
            for (int i = 0; i < MOST_DIMS / 32; ++i) {
                if (i < per_lane) {
                    partial += q[i] * tile[k * head_dim + lane + 32 * i];
                }
            }
            scores[k] = warp_sum(partial) * scale;
        }
        float top = most;
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            if (k < here) {
                top = fmaxf(top, scores[k]);
            }
        }
        const float shrink = expf(most - top);
        total *= shrink;
#pragma unroll
        for (int i = 0; i < MOST_DIMS / 32; ++i) {
            acc[i] *= shrink;
        }
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            if (k < here) {
                const float weight = expf(scores[k] - top);
                total += weight;
#pragma unroll
                for (int i = 0; i < MOST_DIMS / 32; ++i) {
                    if (i < per_lane) {
                        acc[i] += weight * tile[k * head_dim + lane + 32 * i];
                    }
                }
            }
        }
        most = top;
    }
    if (active) {
        float* slot =
            parts + ((static_cast<size_t>(token) * heads + head) * most_parts + blockIdx.z) * part_floats(head_dim);
        if (lane == 0) {
            slot[0] = most;
            slot[1] = total;
        }
#pragma unroll
        for (int i = 0; i < MOST_DIMS / 32; ++i) {
            if (i < per_lane) {
                slot[2 + lane + 32 * i] = acc[i];
            }
        }
    }
}

// Where attend_tiles writes the heads: in groups of `heads`, each group's tokens in rows of their own, of f16 where
// `half`, else of floats.
struct HeadGroups {
    void* at[8];
    int heads;
    int half;

    // Where the row of head `head` of token `t` starts in its group's values.
    __device__ __forceinline__ size_t start(int t, int head, int dims) const {
        return (static_cast<size_t>(t) * heads + head % heads) * dims;
    }

    // Writes `value` to dim `d` of head `head` of token `t`.
    __device__ __forceinline__ void put(int t, int head, int dims, int d, float value) const {
        const size_t i = start(t, head, dims) + d;
        if (half) {
            static_cast<__half*>(at[head / heads])[i] = __float2half_rn(value);
        } else {
            static_cast<float*>(at[head / heads])[i] = value;
        }
    }

    // Writes `low` and `high` to the even dim `d` and the one after it of head `head` of token `t`.
    __device__ __forceinline__ void put_pair(int t, int head, int dims, int d, float low, float high) const {
        const size_t i = start(t, head, dims) + d;
        if (half) {
            *reinterpret_cast<__half2*>(static_cast<__half*>(at[head / heads]) + i) = __floats2half2_rn(low, high);
        } else {
            *reinterpret_cast<float2*>(static_cast<float*>(at[head / heads]) + i) = make_float2(low, high);
        }
    }
};

// Block (token, eight heads, 32 dims), a warp a head: folds the parts `attend_part` or a split `attend_tiles` left
// for each head of the token, in order, into a softmax the head's sink starts; the output is turned back by the
// token's rotation and, when `round`, rounded to e4m3, into the head's row of `out`.
extern "C" __global__ void __launch_bounds__(256)
    attend_merge(const __grid_constant__ HeadGroups out, const float* parts, const int* counts, int part,
                 int most_parts, const float* sinks, const float* rotations, int heads, int head_dim, int rope,
                 int round) {
    const int token = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int head = blockIdx.y * 8 + warp, d = 32 * blockIdx.z + lane;
    if (head >= heads) {
        return;
    }
    const int used = (counts[token] + part - 1) / part;
    const float* slots = parts + (static_cast<size_t>(token) * heads + head) * most_parts * part_floats(head_dim);
    const auto slot = [&](int p) { return slots + p * part_floats(head_dim); };
    // The largest maximum first, so that every part's weight is known before its sums are read.
    const float sink = sinks[head];
    float top = sink;
    for (int p = lane; p < used; p += 32) {
        top = fmaxf(top, slot(p)[0]);
    }
    top = warp_max(top);
    // The sink starts the softmax: its weight is one at its own score.
    float total = expf(sink - top), acc = 0.0f;
#pragma unroll 4
    for (int p = 0; p < used; ++p) {
        const float take = expf(slot(p)[0] - top);
        total += slot(p)[1] * take;
        acc += slot(p)[2 + d] * take;
    }
    float value = acc / total;
    const int tail = head_dim - rope;
    // A rotated pair sits in neighbouring lanes, its first value in the even one.
    const float partner = __shfl_xor_sync(0xffffffffu, value, 1);
    if (d >= tail) {
        const float* rotation = rotations + static_cast<size_t>(token) * rope + (d - tail) / 2 * 2;
        const float2 turned = lane % 2 == 0 ? turn(value, partner, rotation[0], rotation[1], -1.0f)
                                            : turn(partner, value, rotation[0], rotation[1], -1.0f);
        value = lane % 2 == 0 ? turned.x : turned.y;
    }
    if (round) {
        value = fp8(value);
    }
    out.put(token, head, head_dim, d, value);
}

// Writes the keys of the chunk's last tokens, up to `window` of them, to their slots of the ring. A
// thread a float.
extern "C" __global__ void store_window(float* ring, const float* chunk, int start, int tokens, int window,
                                        int head_dim) {
    const int kept = min(tokens, window), first = tokens - kept;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(kept) * head_dim) {
        const int t = first + static_cast<int>(i / head_dim), j = static_cast<int>(i % head_dim);
        ring[static_cast<size_t>((start + t) % window) * head_dim + j] = chunk[static_cast<size_t>(t) * head_dim + j];
    }
}

// A float's key for the largest of a row, the first of equals: its value's order in the high half, its index's
// complement in the low; zero, which every key beats, for a NaN and minus infinity.
__device__ __forceinline__ unsigned long long likeliest_key(float value, unsigned index) {
    if (!(value > -INFINITY)) {
        return 0ull;
    }
    const unsigned bits = value == 0.0f ? 0u : __float_as_uint(value);
    const unsigned order = (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
    return (static_cast<unsigned long long>(order) << 32) | ~index;
}

// Adds `bias` to the `n` floats of `row` in place, then writes the index of the row's largest, the first of
// equals, to `best`. Each block of 256 threads raises `most[0]` to the largest key of its part and counts itself in
// `most[1]`, both zero at the start; the last one writes the index.
extern "C" __global__ void __launch_bounds__(256) add_likeliest(float* row, const float* bias, int n,
                                                                unsigned long long* most, unsigned* best) {
    __shared__ unsigned long long keys[256];
    const int thread = threadIdx.x;
    unsigned long long key = 0ull;
    for (int i = blockIdx.x * blockDim.x + thread; i < n; i += gridDim.x * blockDim.x) {
        const float value = __fadd_rn(row[i], bias[i]);
        row[i] = value;
        key = max(key, likeliest_key(value, static_cast<unsigned>(i)));
    }
    keys[thread] = key;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (thread < half) {
            keys[thread] = max(keys[thread], keys[thread + half]);
        }
        __syncthreads();
    }
    if (thread == 0) {
        atomicMax(most, keys[0]);
        // A block counts itself only once its key is in.
        __threadfence();
        if (atomicAdd(most + 1, 1ull) + 1 == gridDim.x) {
            const unsigned long long largest = atomicMax(most, 0ull);
            *best = largest == 0ull ? 0u : ~static_cast<unsigned>(largest);
        }
    }
}

constexpr float FP4_MAX = 6.0f;

// The e2m1 value nearest `x`, ties to even, for magnitudes up to 6.
__device__ __forceinline__ float e2m1(float x) {
    const float magnitude = fabsf(x);
    const float step = magnitude < 2.0f ? 0.5f : (magnitude < 4.0f ? 1.0f : 2.0f);
    return copysignf(rintf(magnitude / step) * step, x);
}

// The largest `value` over each 16 lanes of the warp, in each of them.
__device__ __forceinline__ float half_warp_max(float value) {
    for (int offset = 8; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// Rounds each block of 32 floats of `x`, `n` in all, to e2m1 by a power of two, as `rounding::fp4` does;
// with `fine`, each block of 16 by an e4m3 scale, as `rounding::fp4_fine` does. A thread a float.
extern "C" __global__ void fp4_rows(float* x, size_t n, int fine) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool inside = i < n;
    const float value = inside ? x[i] : 0.0f;
    float scale;
    if (fine) {
        scale = e4m3(fmaxf(half_warp_max(fabsf(value)), FP4_MAX / 512.0f) / FP4_MAX);
    } else {
        scale = pow2_ceil(fmaxf(warp_max(fabsf(value)), FP4_MAX * 1.17549435e-38f) * (1.0f / FP4_MAX));
    }
    if (inside) {
        x[i] = e2m1(fminf(fmaxf(value / scale, -FP4_MAX), FP4_MAX)) * scale;
    }
}

// Pools each group of `ratio` rows of `keys`, `width` floats a row, into a row of `out`, value by value:
// weighed by a softmax of the group's `scores` for that value, as the host pools. A thread a value.
extern "C" __global__ void pool_groups(const float* keys, const float* scores, float* out, int width, int groups,
                                       int ratio) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(groups) * width) {
        return;
    }
    const size_t at = i / width * ratio * width + i % width;
    float most = -INFINITY;
    for (int s = 0; s < ratio; ++s) {
        most = fmaxf(most, scores[at + static_cast<size_t>(s) * width]);
    }
    float total = 0.0f;
    for (int s = 0; s < ratio; ++s) {
        total += expf(scores[at + static_cast<size_t>(s) * width] - most);
    }
    float pooled = 0.0f;
    for (int s = 0; s < ratio; ++s) {
        const size_t slot = at + static_cast<size_t>(s) * width;
        pooled += keys[slot] * (expf(scores[slot] - most) / total);
    }
    out[i] = pooled;
}

// The rows of a token's candidate blocks, in order: row i is in its (i / block)-th block.
struct InBlocks {
    const unsigned* blocks;
    int block;
    __device__ unsigned operator()(int i) const { return blocks[i / block] * block + i % block; }
};

// As the shared `index_pick`, among the rows of the token's `candidate_counts[t]` blocks of `block` rows in its `keep`
// slots of `candidates` alone.
extern "C" __global__ void __launch_bounds__(256)
    candidate_pick(const float* scores, int stride, const unsigned* candidates, const int* candidate_counts, int keep,
                   int block, unsigned* picks, int* counts, int k, int key_count, int start, int ratio) {
    const int token = blockIdx.x, visible = seen(start + token, ratio, key_count);
    const unsigned* blocks = candidates + static_cast<size_t>(token) * keep;
    const int held = candidate_counts[token];
    const int n = held == 0 ? 0 : (held - 1) * block + min(block, visible - static_cast<int>(blocks[held - 1]) * block);
    highest(scores + static_cast<size_t>(token) * stride, n, InBlocks{blocks, block},
            picks + static_cast<size_t>(token) * k, k);
    if (threadIdx.x == 0) {
        counts[token] = min(n, k);
    }
}

// The highest score of each block of `block` keys a token sees, into its row of `best`. A thread a block.
extern "C" __global__ void block_best(const float* scores, int stride, float* best, int best_stride, int block,
                                      int tokens, int key_count, int start, int ratio) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(tokens) * best_stride) {
        return;
    }
    const int token = static_cast<int>(i / best_stride), at = static_cast<int>(i % best_stride);
    const int visible = seen(start + token, ratio, key_count);
    const int from = at * block, to = min(visible, from + block);
    if (from >= visible) {
        return;
    }
    float most = -INFINITY;
    for (int key = from; key < to; ++key) {
        most = fmaxf(most, scores[static_cast<size_t>(token) * stride + key]);
    }
    best[i] = most;
}

// Block t, 256 threads: the blocks a later indexer may pick from for token t, in order, into its `keep` slots
// of `candidates`, and how many into `counts`: every block the token sees when they are at most `keep`, else
// the newest and the `keep - 1` others with the highest best scores.
extern "C" __global__ void __launch_bounds__(256)
    candidate_blocks(const float* best, int best_stride, unsigned* candidates, int* counts, int keep, int block,
                     int key_count, int start, int ratio) {
    const int token = blockIdx.x, blocks = (seen(start + token, ratio, key_count) + block - 1) / block;
    unsigned* out = candidates + static_cast<size_t>(token) * keep;
    if (blocks <= keep) {
        for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
            out[i] = static_cast<unsigned>(i);
        }
    } else {
        highest(best + static_cast<size_t>(token) * best_stride, blocks - 1, Plain{}, out, keep - 1);
        if (threadIdx.x == 0) {
            out[keep - 1] = static_cast<unsigned>(blocks - 1);
        }
    }
    if (threadIdx.x == 0) {
        counts[token] = min(blocks, keep);
    }
}

// Each of `tokens` tokens' key rows as `attend_part` numbers them, the first token at `start`: its window's
// oldest first, from the ring's `window` slots or the chunk's keys, then the compressed rows of its picks,
// `k` slots a token; `stride` entries a token, and how many it reads. A thread an entry.
extern "C" __global__ void key_lists(unsigned* lists, int* counts, const unsigned* picks, const int* pick_counts, int k,
                                     int tokens, int stride, int start, int window) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(tokens) * stride) {
        return;
    }
    const int token = static_cast<int>(i / stride), entry = static_cast<int>(i % stride);
    const int position = start + token, first = max(position + 1 - window, 0), in_window = position - first + 1;
    const int picked = pick_counts == nullptr ? 0 : pick_counts[token];
    if (entry == 0) {
        counts[token] = in_window + picked;
    }
    unsigned row = 0;
    if (entry < in_window) {
        const int p = first + entry;
        row = static_cast<unsigned>(p >= start ? window + p - start : p % window);
    } else if (entry < in_window + picked) {
        row = static_cast<unsigned>(window + tokens) + picks[static_cast<size_t>(token) * k + entry - in_window];
    }
    lists[i] = row;
}

// Each of `n` floats of `x` as an f16 into `out`. A thread a float.
extern "C" __global__ void halves(uint16_t* out, const float* x, unsigned long long n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __half_as_ushort(__float2half_rn(x[i]));
    }
}

__device__ __forceinline__ uint16_t f2h(float x) { return __half_as_ushort(__float2half_rn(x)); }

// The cosines and sines of dims d .. d + 3, two pairs; dims before `off` stay as they are.
__device__ __forceinline__ float4 cos_sin(const float* cs, int off, int d) {
    return d >= off ? *reinterpret_cast<const float4*>(cs + d - off) : make_float4(1.f, 0.f, 1.f, 0.f);
}

__device__ __forceinline__ uint32_t pack_halves(float lo, float hi) {
    return static_cast<uint32_t>(f2h(lo)) | static_cast<uint32_t>(f2h(hi)) << 16;
}

// attend_tiles' shared memory (ATTEND_TILES_BYTES) and a thread's place in its block of a warp for 4 of its HEADS
// heads, 32 or 16.
template <Architecture Arch, int HEADS>
struct TileAttention {
    // The dims of a query, the keys of a tile, and the tiles of keys in shared memory.
    static constexpr int D = 512, T = 32, TILES = 3;
    // The halves of 16 heads, the keys of a tile a thread copies its share of, and the dims a warp sums.
    static constexpr int HALVES = HEADS / 16, EACH = T / HEADS, DIMS = D / (HEADS / 4);
    uint16_t* ks;  // [TILES][T][D] tiles of keys, 16-byte chunks swizzled by row; the queries before the first
    uint16_t* ps;  // [32][T] the softmax of a tile, swizzled likewise
    float* red;    // [4][32] each quarter of the tile's maxima of the scores, at the end of the sums
    float* al;     // [32] the factors of the sums so far
    int tid, warp, lane;
    int g, tq;     // the lane's row of 8 and pair of columns of 4 in an mma
    int half;      // the 16 heads whose scores the warp has
    int quarter;   // the 8 keys of a tile whose scores the warp has
    int r8, c8;    // the row and the chunk of 8 the lane names for ldmatrix_x4

    __device__ __forceinline__ TileAttention(float* sm) {
        ks = reinterpret_cast<uint16_t*>(sm);
        ps = ks + TILES * T * D;
        red = reinterpret_cast<float*>(ps + 32 * T);
        al = red + 4 * 32;
        tid = threadIdx.x;
        warp = tid >> 5;
        lane = tid & 31;
        g = lane >> 2;
        tq = lane & 3;
        half = warp % HALVES;
        quarter = warp / HALVES;
        r8 = (lane & 7) + 8 * ((lane >> 3) & 1);
        c8 = lane >> 4;
    }
    // Chunk c of 8 halves of row r of a tile, swizzled so that 8 rows at one chunk fall in distinct banks.
    __device__ __forceinline__ static int at(int r, int c) { return r * D + 8 * (c ^ (r & 7)); }
    // Chunk c of row r of the softmax.
    __device__ __forceinline__ static int at_p(int r, int c) { return r * T + 8 * (c ^ ((r >> 1) & 3)); }
    // The queries x times scale as f16 into qs, then the warp's 16 heads into registers as mma operands.
    __device__ __forceinline__ void load_queries(const float* x, float scale, uint16_t* qs, uint32_t (&q)[32][4]) {
        const int row = tid >> 3;
        float4 v[16];
#pragma unroll
        for (int i = 0; i < 16; i++) {
            v[i] = *reinterpret_cast<const float4*>(x + row * D + 32 * i + 4 * (tid & 7));
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const float4 a = v[i];
            *reinterpret_cast<ushort4*>(qs + at(row, 4 * i + (tid & 7) / 2) + 4 * (tid & 1)) =
                make_ushort4(f2h(a.x * scale), f2h(a.y * scale), f2h(a.z * scale), f2h(a.w * scale));
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 32; s++) {
            Arch::ldmatrix_x4(q[s], qs + at(16 * half + r8, 2 * s + c8));
        }
    }
    // The rows of the thread's keys in the tile of the list sel, which has room for n more.
    struct Rows {
        unsigned at[EACH];
    };
    __device__ __forceinline__ Rows key_rows(const unsigned* sel, int n) const {
        Rows rows;
#pragma unroll
        for (int e = 0; e < EACH; e++) {
            const int j = (tid >> 3) + HEADS * e;
            rows.at[e] = j < n ? sel[j] : 0u;
        }
        return rows;
    }
    // Starts to copy a tile of keys, the thread's the rows `rows`, of which n are left: of the `own` rows of `keys` or
    // the rows of `compressed` after them.
    __device__ __forceinline__ void load_keys(uint16_t* to, const uint16_t* keys, const uint16_t* compressed,
                                              unsigned own, const Rows& rows, int n) {
#pragma unroll
        for (int e = 0; e < EACH; e++) {
            const int j = (tid >> 3) + HEADS * e;
            const bool in = j < n;
            const unsigned row = in ? rows.at[e] : 0u;
            const uint16_t* kc =
                row < own ? keys + static_cast<size_t>(row) * D : compressed + static_cast<size_t>(row - own) * D;
            const uint16_t* from = kc + 8 * (tid & 7);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                Arch::copy_16(to + at(j, 8 * i + (tid & 7)), from + 64 * i, in ? 16 : 0);
            }
        }
    }
    // The scores of the warp's 16 heads and 8 keys over all dims, Q K^T, with those past n at minus infinity;
    // their maxima by head go to red.
    __device__ __forceinline__ void score(const uint16_t* keys, const uint32_t (&q)[32][4], int n, float (&s)[4]) {
        float c[2][4] = {};
        const int row = 8 * quarter + (lane & 7);
#pragma unroll
        for (int k = 0; k < 32; k += 2) {
            uint32_t b[4];
            Arch::ldmatrix_x4(b, keys + at(row, 2 * k + (lane >> 3)));
            Arch::mma_f16(c[0], q[k], b[0], b[1]);
            Arch::mma_f16(c[1], q[k + 1], b[2], b[3]);
        }
        const int key = 8 * quarter + 2 * tq;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            s[e] = key + (e & 1) < n ? c[0][e] + c[1][e] : -INFINITY;
        }
        float m[2] = {fmaxf(s[0], s[1]), fmaxf(s[2], s[3])};
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], o));
            }
        }
        if (tq == 0) {
            red[32 * quarter + 16 * half + g] = m[0];
            red[32 * quarter + 16 * half + g + 8] = m[1];
        }
    }
    // The softmax of the scores into ps, with the maxima mx so far and the lane's share of the sums.
    __device__ __forceinline__ void softmax(const float (&s)[4], float (&mx)[2], float (&sum)[2]) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int h = 16 * half + g + 8 * i;
            const float top = fmaxf(fmaxf(mx[i], fmaxf(red[h], red[32 + h])), fmaxf(red[64 + h], red[96 + h]));
            // The fast exponent errs far less than the f16 the softmax is rounded to.
            const float a = __expf(mx[i] - top);
            const float p0 = __expf(s[2 * i] - top), p1 = __expf(s[2 * i + 1] - top);
            mx[i] = top;
            sum[i] = sum[i] * a + (p0 + p1);
            *reinterpret_cast<uint32_t*>(ps + at_p(h, quarter) + 2 * tq) = pack_halves(p0, p1);
            if (quarter == 0 && tq == 0) {
                al[h] = a;
            }
        }
    }
    // Sums a thread keeps: of its halves' heads, by 8 of the warp's dims.
    using Sums = float[HALVES][DIMS / 8][4];
    // acc = acc rescaled + P V. A warp has the block's heads and DIMS dims.
    __device__ __forceinline__ void add_values(const uint16_t* values, Sums& acc) {
#pragma unroll
        for (int h = 0; h < HALVES; h++) {
            const float lo = al[16 * h + g], hi = al[16 * h + g + 8];
#pragma unroll
            for (int j = 0; j < DIMS / 8; j++) {
                acc[h][j][0] *= lo;
                acc[h][j][1] *= lo;
                acc[h][j][2] *= hi;
                acc[h][j][3] *= hi;
            }
        }
#pragma unroll
        for (int k = 0; k < T; k += 16) {
            uint32_t pa[HALVES][4];
#pragma unroll
            for (int h = 0; h < HALVES; h++) {
                Arch::ldmatrix_x4(pa[h], ps + at_p(16 * h + r8, k / 8 + c8));
            }
#pragma unroll
            for (int j = 0; j < DIMS / 8; j += 2) {
                uint32_t v[4];
                Arch::ldmatrix_x4_trans(v, values + at(k + r8, DIMS / 8 * warp + j + c8));
#pragma unroll
                for (int h = 0; h < HALVES; h++) {
                    Arch::mma_f16(acc[h][j], pa[h], v[0], v[1]);
                    Arch::mma_f16(acc[h][j + 1], pa[h], v[2], v[3]);
                }
            }
        }
    }
    // Leaves the running maxima mx, the sums of the softmax and acc, not yet divided by them, in the block's slot of
    // each of its heads in `parts`, as attend_part does.
    __device__ __forceinline__ void store_part(float* parts, int t, int h0, int heads, int most_parts,
                                               const float (&mx)[2], const Sums& acc) {
        const auto slot = [&](int head) {
            return parts + ((static_cast<size_t>(t) * heads + h0 + head) * most_parts + blockIdx.y) * (D + 2);
        };
#pragma unroll
        for (int h = 0; h < HALVES; h++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float* to = slot(16 * h + g + 8 * r) + 2;
#pragma unroll
                for (int j = 0; j < DIMS / 8; j++) {
                    *reinterpret_cast<float2*>(to + DIMS * warp + 8 * j + 2 * tq) =
                        make_float2(acc[h][j][2 * r], acc[h][j][2 * r + 1]);
                }
            }
        }
        if (quarter == 0 && tq == 0) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int head = 16 * half + g + 8 * r;
                float* to = slot(head);
                to[0] = mx[r];
                to[1] = (red[head] + red[32 + head]) + (red[64 + head] + red[96 + head]);
            }
        }
    }
    // Stores acc over the sums of the softmax to out, turned back by the cosines and sines cs of the dims from
    // `off`, and when `round` rounded to e4m3 in blocks of 32 dims of a head: the 8 values each of its row's 4 lanes.
    __device__ __forceinline__ void store(const HeadGroups& out, int t, int h0, const float* cs, int off, bool round,
                                          const Sums& acc) {
#pragma unroll
        for (int h = 0; h < HALVES; h++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int head = 16 * h + g + 8 * r;
                const float f = 1.f / ((red[head] + red[32 + head]) + (red[64 + head] + red[96 + head]));
#pragma unroll
                for (int b = 0; b < DIMS / 32; b++) {
                    float o[4][2];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int d = DIMS * warp + 32 * b + 8 * j + 2 * tq;
                        const float v0 = acc[h][4 * b + j][2 * r] * f, v1 = acc[h][4 * b + j][2 * r + 1] * f;
                        const float2 u =
                            d >= off ? *reinterpret_cast<const float2*>(cs + d - off) : make_float2(1.f, 0.f);
                        o[j][0] = v0 * u.x + v1 * u.y;
                        o[j][1] = v1 * u.x - v0 * u.y;
                    }
                    if (round) {
                        float amax = 0.0f;
#pragma unroll
                        for (int k = 0; k < 8; k++) {
                            amax = fmaxf(amax, fabsf(o[k / 2][k % 2]));
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        // A power of two, so that multiplying by its inverse divides exactly.
                        const float scale = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / FP8_MAX));
                        const float inverse = pow2_inverse(scale);
#pragma unroll
                        for (int k = 0; k < 8; k++) {
                            float& value = o[k / 2][k % 2];
                            value = e4m3(fminf(fmaxf(value * inverse, -FP8_MAX), FP8_MAX)) * scale;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        out.put_pair(t, h0 + head, D, DIMS * warp + 32 * b + 8 * j + 2 * tq, o[j][0], o[j][1]);
                    }
                }
            }
        }
    }
};

// Block (token, 32 heads) of 8 warps, the blocks of a token neighbours: attention on the tensor cores, f16 in, f32
// sums, after temp's ds_attn. Each head of the token's roped query in `queries` attends over the f16 rows its list
// names, numbered across the `own` rows of `keys`, the ring's and the chunk's, then the rows of `compressed`, each key
// also its value, with its sink of `sinks` taking a share; the output is turned back by the token's `rotations` of
// its last `rope` dims and, when `round`, rounded to e4m3, into its group's rows of `out`.
// With `parts`, block (token, 32 heads, split) takes the `part` keys of the list from split * part on, and leaves its
// heads' sums without the sink in their slots of `parts`, `most_parts` a head, for attend_merge.
template <Architecture Arch, int HEADS>
__device__ __forceinline__ void attend_tiles_block(const HeadGroups& out, const float* queries, const uint16_t* keys,
                                                   const uint16_t* compressed, int own, const unsigned* lists,
                                                   const int* counts, int stride, const float* sinks,
                                                   const float* rotations, int rope, int heads, float scale, int round,
                                                   float* parts, int part, int most_parts) {
    using A = TileAttention<Arch, HEADS>;
    extern __shared__ __align__(16) float sm[];
    A a(sm);
    const bool split = parts != nullptr;
    const int blocks = heads / HEADS, t = blockIdx.x / blocks, h0 = blockIdx.x % blocks * HEADS;
    const int skip = split ? blockIdx.y * part : 0;
    const size_t first = (static_cast<size_t>(t) * heads + h0) * A::D;
    const unsigned* sel = lists + static_cast<size_t>(t) * stride + skip;
    const auto tile = [&](int j) { return a.ks + j % A::TILES * A::T * A::D; };
    // Two tiles load while the queries do, through the third; their rows with the count, as far as the list has room.
    const int room = stride - skip;
    const typename A::Rows rows[2] = {a.key_rows(sel, room), a.key_rows(sel + A::T, room - A::T)};
    const int n = split ? min(counts[t] - skip, part) : counts[t];
    if (split && n <= 0) {
        return;
    }
    a.load_keys(tile(0), keys, compressed, own, rows[0], n);
    Arch::copies_grouped();
    a.load_keys(tile(1), keys, compressed, own, rows[1], n - A::T);
    Arch::copies_grouped();
    // The thread's row of the tile after next, read a tile ahead.
    typename A::Rows ahead = a.key_rows(sel + 2 * A::T, n - 2 * A::T);
    uint32_t q[32][4];
    a.load_queries(queries + first, scale, tile(2), q);
    // The sink starts the softmax: its weight is one at the running maximum, in one lane's share of the sum. A split
    // leaves it to attend_merge.
    const float sink = !split && a.quarter == 0 && a.tq == 0 ? 1.f : 0.f;
    typename A::Sums acc = {};
    float mx[2], sum[2] = {sink, sink}, s[4];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        mx[i] = split ? -INFINITY : sinks[h0 + 16 * a.half + a.g + 8 * i];
    }
    Arch::template copies_pending<1>();
    __syncthreads();
    if (n > 0) {
        a.score(tile(0), q, n, s);
    }
    __syncthreads();
    // Each pass: the softmax of tile j, then its values with the scores of tile j + 1, as tile j + 2 loads.
#pragma unroll 1
    for (int j = 0; j * A::T < n; j++) {
        a.softmax(s, mx, sum);
        const int later = n - (j + 2) * A::T;
        a.load_keys(tile(j + 2), keys, compressed, own, ahead, later);
        Arch::copies_grouped();
        ahead = a.key_rows(sel + (j + 3) * A::T, later - A::T);
        Arch::template copies_pending<1>();
        __syncthreads();
        a.add_values(tile(j), acc);
        if ((j + 1) * A::T < n) {
            a.score(tile(j + 1), q, n - (j + 1) * A::T, s);
        }
        __syncthreads();
    }
    // The sums of the softmax: the lanes' shares by quarter in red.
#pragma unroll
    for (int i = 0; i < 2; i++) {
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
    }
    if (a.tq == 0) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            a.red[32 * a.quarter + 16 * a.half + a.g + 8 * i] = sum[i];
        }
    }
    __syncthreads();
    if (split) {
        a.store_part(parts, t, h0, heads, most_parts, mx, acc);
    } else {
        a.store(out, t, h0, rotations + static_cast<size_t>(t) * rope, A::D - rope, round != 0, acc);
    }
}

// A block takes 32 heads, or 16 for launches with a multiprocessor for each of their blocks.
#define ATTEND_TILES(Arch)                                                                                       \
    ATTEND_TILES_OF(Arch, attend_tiles, 32)                                                                      \
    ATTEND_TILES_OF(Arch, attend_tiles_few, 16)
#define ATTEND_TILES_OF(Arch, name, HEADS)                                                                       \
    extern "C" __global__ void __launch_bounds__(HEADS * 8, 1)                                                   \
        name(const __grid_constant__ HeadGroups out, const float* queries, const uint16_t* keys,                 \
             const uint16_t* compressed, int own, const unsigned* lists, const int* counts, int stride,          \
             const float* sinks, const float* rotations, int rope, int heads, float scale, int round,            \
             float* parts, int part, int most_parts) {                                                           \
        attend_tiles_block<Arch, HEADS>(out, queries, keys, compressed, own, lists, counts, stride, sinks,       \
                                        rotations, rope, heads, scale, round, parts, part, most_parts);          \
    }

// index_scores on the tensor cores for heads 128 wide, f16 in, f32 sums: the queries and keys are e2m1 times powers
// of two, which f16 holds. Block (256 keys, 32 tokens) of 8 warps, a warp 32 keys held as mma operands, the heads in
// turn through shared memory.
template <Architecture Arch>
__device__ __forceinline__ void index_tiles_block(float* scores, int stride, const float* queries,
                                                  const float* weights, const float* keys, int key_count, int tokens,
                                                  int heads, float scale, int start, int ratio) {
    constexpr int D = 128, P = D + 8, TOKENS = 32, KEYS = 256;
    __shared__ __align__(16) uint16_t qs[2][TOKENS * P];
    const int first_token = blockIdx.y * TOKENS, first_key = blockIdx.x * KEYS;
    const int last_token = min(tokens, first_token + TOKENS) - 1;
    if (first_key >= seen(start + last_token, ratio, key_count)) {
        return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int r8 = (lane & 7) + 8 * ((lane >> 3) & 1), c8 = 8 * (lane >> 4);
    // The warp's keys: 4 columns of 8 keys by 8 steps of 16 dims.
    uint32_t kb[4][8][2];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
        const int key = first_key + 32 * warp + 8 * nt + g;
        const bool in = key < key_count;
        const float* row = keys + static_cast<size_t>(in ? key : 0) * D + 2 * tq;
#pragma unroll
        for (int s = 0; s < 8; s++) {
            const float2 lo = in ? *reinterpret_cast<const float2*>(row + 16 * s) : make_float2(0.f, 0.f);
            const float2 hi = in ? *reinterpret_cast<const float2*>(row + 16 * s + 8) : make_float2(0.f, 0.f);
            kb[nt][s][0] = pack_halves(lo.x, lo.y);
            kb[nt][s][1] = pack_halves(hi.x, hi.y);
        }
    }
    // A thread's share of a head's queries, and the weights of the lane's 4 tokens, a head ahead.
    const int row = tid >> 3, token = first_token + row;
    float4 qv[4];
    float wv[4];
    const auto fetch = [&](int h) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float* at = queries + (static_cast<size_t>(token) * heads + h) * D + 4 * ((tid & 7) + 8 * i);
            qv[i] = token < tokens ? *reinterpret_cast<const float4*>(at) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int t = first_token + 8 * i + g;
            wv[i] = t < tokens ? weights[static_cast<size_t>(t) * heads + h] * scale : 0.f;
        }
    };
    const auto stage = [&](uint16_t* to) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 a = qv[i];
            *reinterpret_cast<ushort4*>(to + row * P + 4 * ((tid & 7) + 8 * i)) =
                make_ushort4(f2h(a.x), f2h(a.y), f2h(a.z), f2h(a.w));
        }
    };
    fetch(0);
    stage(qs[0]);
    __syncthreads();
    float sums[2][4][4] = {};
#pragma unroll 1
    for (int h = 0; h < heads; h++) {
        const float w[4] = {wv[0], wv[1], wv[2], wv[3]};
        if (h + 1 < heads) {
            fetch(h + 1);
        }
        const uint16_t* q = qs[h & 1];
        float c[2][4][4] = {};
#pragma unroll
        for (int s = 0; s < 8; s++) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                Arch::ldmatrix_x4(a[mt], q + (16 * mt + r8) * P + 16 * s + c8);
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    Arch::mma_f16(c[mt][nt], a[mt], kb[nt][s][0], kb[nt][s][1]);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    sums[mt][nt][e] += fmaxf(c[mt][nt][e], 0.0f) * w[2 * mt + (e >> 1)];
                }
            }
        }
        if (h + 1 < heads) {
            stage(qs[(h + 1) & 1]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int t = first_token + 16 * mt + g + 8 * r;
            if (t >= tokens) {
                continue;
            }
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int key = first_key + 32 * warp + 8 * nt + 2 * tq;
                float* out = scores + static_cast<size_t>(t) * stride + key;
                if (key < key_count) {
                    out[0] = sums[mt][nt][2 * r];
                }
                if (key + 1 < key_count) {
                    out[1] = sums[mt][nt][2 * r + 1];
                }
            }
        }
    }
}

// index_tiles_block for passes of few tokens, its scores bit for bit. Block (32 keys, `run` tokens) of 2 warps, a
// warp 16 keys held as mma operands, the tokens in turn: a token's heads, at most 32, are the mma's columns.
template <Architecture Arch>
__device__ __forceinline__ void index_tiles_few_block(float* scores, int stride, const float* queries,
                                                      const float* weights, const float* keys, int key_count,
                                                      int tokens, int heads, float scale, int start, int ratio,
                                                      int run) {
    constexpr int D = 128, P = D + 8, HEADS = 32, KEYS = 32, THREADS = 64;
    // Floats of a head's row a thread of the 64 takes, and of a key's, whose row two threads share.
    constexpr int QUERY_LOADS = HEADS * D / 4 / THREADS, KEY_LOADS = D / 4 / 2;
    __shared__ __align__(16) uint16_t ks[KEYS][P], qs[2][HEADS][P];
    __shared__ float ws[2][HEADS], dots[KEYS][HEADS + 1];
    const int first_token = blockIdx.y * run, end = min(tokens, first_token + run), first_key = blockIdx.x * KEYS;
    if (first_key >= seen(start + end - 1, ratio, key_count)) {
        return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int key = first_key + (tid >> 1), part = tid & 1;
    const bool in = key < key_count;
    float4 kv[KEY_LOADS], qv[QUERY_LOADS];
    float wv = 0.0f;
    const auto fetch = [&](int t) {
        const float4* from = reinterpret_cast<const float4*>(queries + static_cast<size_t>(t) * heads * D);
#pragma unroll
        for (int i = 0; i < QUERY_LOADS; i++) {
            const int at = tid + i * THREADS;
            qv[i] = at < heads * D / 4 ? from[at] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        wv = tid < heads ? weights[static_cast<size_t>(t) * heads + tid] * scale : 0.f;
    };
    const auto halved = [](float4 v) { return make_ushort4(f2h(v.x), f2h(v.y), f2h(v.z), f2h(v.w)); };
    const auto stage = [&](int side) {
#pragma unroll
        for (int i = 0; i < QUERY_LOADS; i++) {
            const int at = tid + i * THREADS;
            *reinterpret_cast<ushort4*>(&qs[side][at / 32][at % 32 * 4]) = halved(qv[i]);
        }
        if (tid < HEADS) {
            ws[side][tid] = wv;
        }
    };
    const float* from_key = keys + static_cast<size_t>(in ? key : 0) * D;
    const float4* row = reinterpret_cast<const float4*>(from_key) + part * KEY_LOADS;
#pragma unroll
    for (int i = 0; i < KEY_LOADS; i++) {
        kv[i] = in ? row[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    fetch(first_token);
#pragma unroll
    for (int i = 0; i < KEY_LOADS; i++) {
        *reinterpret_cast<ushort4*>(&ks[tid >> 1][4 * (part * KEY_LOADS + i)]) = halved(kv[i]);
    }
    stage(0);
    __syncthreads();
    uint32_t a[D / 16][4];
#pragma unroll
    for (int s = 0; s < D / 16; s++) {
        Arch::ldmatrix_x4(a[s], &ks[16 * warp + (lane & 15)][16 * s + 8 * (lane >> 4)]);
    }
#pragma unroll 1
    for (int t = first_token; t < end; t++) {
        const int side = (t - first_token) & 1;
        if (t + 1 < end) {
            fetch(t + 1);
        }
        float c[HEADS / 8][4] = {};
#pragma unroll
        for (int s = 0; s < D / 16; s += 2) {
            // A lane's pairs of dimensions of both steps, from the 8 heads of each product.
            uint32_t b[HEADS / 8][4];
#pragma unroll
            for (int h = 0; h < HEADS / 8; h++) {
                Arch::ldmatrix_x4(b[h], &qs[side][8 * h + (lane & 7)][16 * s + 8 * (lane >> 3)]);
            }
#pragma unroll
            for (int h = 0; h < HEADS / 8; h++) {
                Arch::mma_f16(c[h], a[s], b[h][0], b[h][1]);
                Arch::mma_f16(c[h], a[s + 1], b[h][2], b[h][3]);
            }
        }
#pragma unroll
        for (int h = 0; h < HEADS / 8; h++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                dots[16 * warp + g + 8 * (e >> 1)][8 * h + 2 * tq + (e & 1)] = c[h][e];
            }
        }
        __syncthreads();
        if (t + 1 < end) {
            stage(1 - side);
        }
        if (tid < KEYS && first_key + tid < key_count) {
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < HEADS; h++) {
                sum = h < heads ? fmaf(fmaxf(dots[tid][h], 0.0f), ws[side][h], sum) : sum;
            }
            scores[static_cast<size_t>(t) * stride + first_key + tid] = sum;
        }
        __syncthreads();
    }
}

#define INDEX_TILES(Arch)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256, 1)                                                         \
        index_tiles(float* scores, int stride, const float* queries, const float* weights, const float* keys,    \
                    int key_count, int tokens, int heads, float scale, int start, int ratio) {                   \
        index_tiles_block<Arch>(scores, stride, queries, weights, keys, key_count, tokens, heads, scale, start,  \
                                ratio);                                                                          \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(64)                                                             \
        index_tiles_few(float* scores, int stride, const float* queries, const float* weights,                   \
                        const float* keys, int key_count, int tokens, int heads, float scale, int start,         \
                        int ratio, int run) {                                                                    \
        index_tiles_few_block<Arch>(scores, stride, queries, weights, keys, key_count, tokens, heads, scale,     \
                                    start, ratio, run);                                                          \
    }
