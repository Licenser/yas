// DeepSeek-V4.1's own kernels: the hyper-connections that carry its residual streams, and the Engram. The kernels
// every architecture runs, and the templates of those on the tensor cores, which each architecture's file instantiates.

#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cstdint>

#include "architecture.cuh"

// The copies of a token's residual stream.
constexpr int COPIES = 4;
// A token's coefficients: COPIES pre, COPIES post, then comb by source copy and target copy.
constexpr int COEFFICIENTS = (2 + COPIES) * COPIES;

// The sum of `value` over the warp's lanes, in every lane.
template <typename T>
__device__ __forceinline__ T warp_sum(T value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// The largest `value` over the warp's lanes, in every lane.
__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// The sum of `value` over a block of whole warps, in every thread.
template <typename T>
__device__ T block_sum(T value) {
    __shared__ T partial[32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    value = warp_sum(value);
    if (lane == 0) {
        partial[warp] = value;
    }
    __syncthreads();
    value = warp_sum(lane < static_cast<int>(blockDim.x / 32) ? partial[lane] : T(0));
    // The next sum may overwrite `partial` only once every thread has read it.
    __syncthreads();
    return value;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// What a hyper-connection adds to its projected values: a scale for pre, post and comb, and a base
// value for each coefficient.
struct HyperConstants {
    float scale[3];
    float base[COEFFICIENTS];
};

// The sums a part of a token's columns gives `hyper_finish` before any projection: the squares of
// its collapse and of its streams.
constexpr int PART_SQUARES = 2;

// The sums a part of a token's columns gives `hyper_finish` with a projection.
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

// For token blockIdx.y, a column a thread from column blockIdx.x * blockDim.x on: normalizes its
// collapse in `out` and scales it by `weight`, from the `count` parts of `stride` sums each that
// `hyper_post_parts` wrote, each summed in a fixed order. In block 0, unless `m` is null, turns the
// parts' projection of the streams into the token's coefficients in `m`, after scaling it by one
// over the streams' root mean square. Gates for pre and post, and comb made doubly stochastic by
// Sinkhorn's normalizations; lane `target + COPIES * source` of the first warp holds that comb
// value, and so does the lane 16 on.
extern "C" __global__ void hyper_finish(const float* parts, int count, int stride, float* out, const float* weight,
                                        float* m, const HyperConstants k, float eps, float norm_eps, float mix_eps,
                                        int iterations, int n) {
    __shared__ float sums[PART_SQUARES + COEFFICIENTS];
    const size_t token = blockIdx.y;
    const float* mine = parts + token * count * stride;
    const int warp = threadIdx.x / 32;
    const bool mixing = m != nullptr && blockIdx.x == 0;
    const int wanted = mixing ? stride : 1;
    // Eight neighbouring lanes share a sum, each adding every eighth part, all sums at once.
    const int i = threadIdx.x / 8, eighth = threadIdx.x % 8;
    float total = 0.0f;
    if (i < wanted) {
        for (int p = eighth; p < count; p += 8) {
            total += mine[p * stride + i];
        }
    }
    total += __shfl_xor_sync(0xffffffffu, total, 1);
    total += __shfl_xor_sync(0xffffffffu, total, 2);
    total += __shfl_xor_sync(0xffffffffu, total, 4);
    if (i < wanted && eighth == 0) {
        sums[i] = total;
    }
    __syncthreads();
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column < n) {
        const float scale = rsqrtf(sums[0] / static_cast<float>(n) + eps);
        out[token * n + column] = weight[column] * (out[token * n + column] * scale);
    }
    if (!mixing || warp != 0) {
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

// Scales row blockIdx.x of `x`, `n` floats, to a root mean square of one, then by `weight`, in place,
// rounding as the host does: its squares summed in double, no product fused with a sum.
extern "C" __global__ void norm_rows(float* x, const float* weight, int n, float eps) {
    float* row = x + static_cast<size_t>(blockIdx.x) * n;
    double squares = 0.0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        squares += static_cast<double>(row[j]) * static_cast<double>(row[j]);
    }
    const float mean = static_cast<float>(block_sum(squares) / n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        row[j] = __fmul_rn(weight[j], __fmul_rn(row[j], scale));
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
    attend_merge(HeadGroups out, const float* parts, const int* counts, int part, int most_parts, const float* sinks,
                 const float* rotations, int heads, int head_dim, int rope, int round) {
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

// Copies the `count` rows of `from` that `rows` names, `width` floats each, into `to` in the
// list's order. A thread a float.
extern "C" __global__ void gather_rows(const float* from, const unsigned* rows, float* to, int count, int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(count) * width) {
        to[i] = from[static_cast<size_t>(rows[i / width]) * width + i % width];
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

// Routes each of `tokens` tokens, a warp each: the `used` experts of `experts` (at most 32 * 16) with the highest
// sqrt(softplus(logit)) + bias, the lower index first on ties, highest first, each weighed by its score, normalized
// to sum to one when `normalize` and more than one is used, times `scale`.
extern "C" __global__ void route(const float* logits, const float* bias, unsigned* ids, float* weights, int experts,
                                 int used, int normalize, float scale, int tokens) {
    const int token = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (token >= tokens) {
        return;
    }
    constexpr int EACH = 16;
    float scores[EACH], biased[EACH];
#pragma unroll
    for (int k = 0; k < EACH; ++k) {
        const int e = lane + 32 * k;
        if (e < experts) {
            const float logit = logits[static_cast<size_t>(token) * experts + e];
            scores[k] = sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
            biased[k] = scores[k] + bias[e];
        } else {
            scores[k] = 0.0f;
            biased[k] = -INFINITY;
        }
    }
    float total = 0.0f, chosen_score = 0.0f;
    int chosen = -1;
    for (int pick = 0; pick < used; ++pick) {
        float best = -INFINITY;
        int at = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            if (biased[k] > best) {
                best = biased[k];
                at = lane + 32 * k;
            }
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            const float other = __shfl_xor_sync(0xffffffffu, best, offset);
            const int other_at = __shfl_xor_sync(0xffffffffu, at, offset);
            if (other > best || (other == best && other_at < at)) {
                best = other;
                at = other_at;
            }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            if (lane + 32 * k == at) {
                mine = scores[k];
                biased[k] = -INFINITY;
            }
        }
        const float winner = warp_sum(mine);
        if (lane == pick) {
            chosen = at;
            chosen_score = winner;
        }
        total += winner;
    }
    const float divisor = normalize && used > 1 ? total + 1e-20f : 1.0f;
    if (lane < used) {
        ids[static_cast<size_t>(token) * used + lane] = static_cast<unsigned>(chosen);
        weights[static_cast<size_t>(token) * used + lane] = chosen_score / divisor * scale;
    }
}

// Adds to each of `tokens` rows of `to` its `picks` rows of `from` in order; an index past `count` ends them.
extern "C" __global__ void add_picks(const float* from, const unsigned* picks, float* to, int per_token, int count,
                                     int width, int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(tokens) * width) {
        const size_t token = i / width, column = i % width;
        float sum = to[i];
        for (int k = 0; k < per_token; ++k) {
            const unsigned row = picks[token * per_token + k];
            if (row >= static_cast<unsigned>(count)) {
                break;
            }
            sum = __fadd_rn(sum, from[static_cast<size_t>(row) * width + column]);
        }
        to[i] = sum;
    }
}

// Turns each of the `n` gate values into its row's weight times silu(gate) * up, the two clamped
// to `limit` when it is positive. Rows are `hidden` wide; a thread a value.
extern "C" __global__ void activate(float* gate, const float* up, const float* weights, int hidden, size_t n,
                                    float limit) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i], u = up[i];
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float silu = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
        gate[i] = __fmul_rn(weights[i / hidden], __fmul_rn(silu, u));
    }
}

// Adds `from` to `to`, `n` floats, in place.
extern "C" __global__ void add(float* to, const float* from, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        to[i] = __fadd_rn(to[i], from[i]);
    }
}

// Adds `bias` to the `n` floats of `row` in place, then writes the index of the row's largest, the first of
// equals, to `best`. One block of 256 threads.
extern "C" __global__ void __launch_bounds__(256) add_likeliest(float* row, const float* bias, int n, unsigned* best) {
    __shared__ float most[256];
    __shared__ int at[256];
    const int thread = threadIdx.x;
    float top = -INFINITY;
    int where = n;
    for (int i = thread; i < n; i += blockDim.x) {
        const float value = __fadd_rn(row[i], bias[i]);
        row[i] = value;
        if (where == n || value > top) {
            top = value;
            where = i;
        }
    }
    most[thread] = top;
    at[thread] = where;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (thread < half) {
            const float other = most[thread + half];
            const int there = at[thread + half];
            const bool better = other > most[thread] || (other == most[thread] && there < at[thread]);
            if (there < n && (at[thread] == n || better)) {
                most[thread] = other;
                at[thread] = there;
            }
        }
        __syncthreads();
    }
    if (thread == 0) {
        *best = static_cast<unsigned>(at[0]);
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

// How many index keys a query at `position` sees: those of the groups done by its own token.
__device__ __forceinline__ int seen(int position, int ratio, int key_count) {
    return min((position + 1) / ratio, key_count);
}

// The score of each of `tokens` queries, the first at `start`, against each index key it sees: over its
// `heads` heads, the head's product with the key, below zero taken as zero, times the head's weight times
// `scale`. Block (64 keys, 64 tokens), a thread 4 tokens by 4 keys; heads are whole blocks of 32 values.
extern "C" __global__ void __launch_bounds__(256)
    index_scores(float* scores, int stride, const float* queries, const float* weights, const float* keys,
                 int key_count, int tokens, int heads, int head_dim, float scale, int start, int ratio) {
    constexpr int SIDE = 64, DEPTH = 32;
    __shared__ float query_tile[SIDE][DEPTH + 1], key_tile[SIDE][DEPTH + 1];
    const int first_token = blockIdx.y * SIDE, first_key = blockIdx.x * SIDE;
    const int last_token = min(tokens, first_token + SIDE) - 1;
    if (first_key >= seen(start + last_token, ratio, key_count)) {
        return;
    }
    const int across = threadIdx.x % 16, down = threadIdx.x / 16;
    float sums[4][4] = {};
    for (int head = 0; head < heads; ++head) {
        float products[4][4] = {};
        for (int depth = 0; depth < head_dim; depth += DEPTH) {
            for (int i = threadIdx.x; i < SIDE * DEPTH; i += blockDim.x) {
                const int row = i / DEPTH, column = i % DEPTH;
                const int token = first_token + row, key = first_key + row;
                query_tile[row][column] =
                    token < tokens ? queries[(static_cast<size_t>(token) * heads + head) * head_dim + depth + column]
                                   : 0.0f;
                key_tile[row][column] =
                    key < key_count ? keys[static_cast<size_t>(key) * head_dim + depth + column] : 0.0f;
            }
            __syncthreads();
#pragma unroll 8
            for (int column = 0; column < DEPTH; ++column) {
                float a[4], b[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[i] = query_tile[down + 16 * i][column];
                    b[i] = key_tile[across + 16 * i][column];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        products[i][j] = fmaf(a[i], b[j], products[i][j]);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = first_token + down + 16 * i;
            const float weight = token < tokens ? weights[static_cast<size_t>(token) * heads + head] * scale : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sums[i][j] += fmaxf(products[i][j], 0.0f) * weight;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = first_token + down + 16 * i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = first_key + across + 16 * j;
            if (token < tokens && key < key_count) {
                scores[static_cast<size_t>(token) * stride + key] = sums[i][j];
            }
        }
    }
}

// A float as an unsigned integer in the same order.
__device__ __forceinline__ unsigned ordered(float value) {
    const unsigned bits = __float_as_uint(value);
    return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

// The places `place(i)` of the `k` highest of `values[place(i)]`, i below `n`, in order of i, into `out`, the
// first equals of the k-th highest before later ones; a block of 256 threads finds the k-th in four passes of
// 8 bits.
template <typename Place>
__device__ void highest(const float* values, int n, Place place, unsigned* out, int k) {
    __shared__ int count[256], equal[256];
    const int thread = threadIdx.x;
    if (n <= k) {
        for (int i = thread; i < n; i += blockDim.x) {
            out[i] = place(i);
        }
        return;
    }
    if (k == 0) {
        return;
    }
    unsigned kth = 0;
    int need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        count[thread] = 0;
        __syncthreads();
        for (int i = thread; i < n; i += blockDim.x) {
            const unsigned u = ordered(values[place(i)]);
            if (shift == 24 || u >> (shift + 8) == kth) {
                atomicAdd(&count[u >> shift & 255u], 1);
            }
        }
        __syncthreads();
        int bucket = 255;
        while (bucket > 0 && count[bucket] < need) {
            need -= count[bucket--];
        }
        kth = kth << 8 | static_cast<unsigned>(bucket);
        __syncthreads();
    }
    const int per = (n + 255) / 256, from = min(n, thread * per), to = min(n, from + per);
    int above = 0, equals = 0;
    for (int i = from; i < to; ++i) {
        const unsigned u = ordered(values[place(i)]);
        above += u > kth;
        equals += u == kth;
    }
    count[thread] = above;
    equal[thread] = equals;
    __syncthreads();
    int at = 0, equals_before = 0;
    for (int other = 0; other < thread; ++other) {
        at += count[other];
        equals_before += equal[other];
    }
    at += min(equals_before, need);
    for (int i = from; i < to; ++i) {
        const unsigned u = ordered(values[place(i)]);
        if (u > kth || (u == kth && equals_before++ < need)) {
            out[at++] = place(i);
        }
    }
}

struct Plain {
    __device__ unsigned operator()(int i) const { return static_cast<unsigned>(i); }
};

// The rows of a token's candidate blocks, in order: row i is in its (i / block)-th block.
struct InBlocks {
    const unsigned* blocks;
    int block;
    __device__ unsigned operator()(int i) const { return blocks[i / block] * block + i % block; }
};

// Block t, 256 threads: the `k` keys with the highest scores of those token t sees, the first token at
// `start`, in key order, into its `k` slots of `picks`, and how many into `counts`.
extern "C" __global__ void __launch_bounds__(256)
    index_pick(const float* scores, int stride, unsigned* picks, int* counts, int k, int key_count, int start,
               int ratio) {
    const int token = blockIdx.x, n = seen(start + token, ratio, key_count);
    highest(scores + static_cast<size_t>(token) * stride, n, Plain{}, picks + static_cast<size_t>(token) * k, k);
    if (threadIdx.x == 0) {
        counts[token] = min(n, k);
    }
}

// As `index_pick`, among the rows of the token's `candidate_counts[t]` blocks of `block` rows in its `keep`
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

// attend_tiles' shared memory (ATTEND_TILES_BYTES) and a thread's place in its block of 8 warps.
template <Architecture Arch>
struct TileAttention {
    // The dims of a query, the keys of a tile, and the tiles of keys in shared memory.
    static constexpr int D = 512, T = 32, TILES = 3;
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
        half = warp & 1;
        quarter = warp >> 1;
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
    // The row of the thread's key in the tile of the list sel, of which n are left.
    __device__ __forceinline__ unsigned key_row(const unsigned* sel, int n) const {
        return (tid >> 3) < n ? sel[tid >> 3] : 0u;
    }
    // Starts to copy a tile of keys, the thread's the row `row`, of which n are left: of the `own` rows of `keys` or
    // the rows of `compressed` after them.
    __device__ __forceinline__ void load_keys(uint16_t* to, const uint16_t* keys, const uint16_t* compressed,
                                              unsigned own, unsigned row, int n) {
        const int j = tid >> 3;
        const bool in = j < n;
        const uint16_t* kc =
            row < own ? keys + static_cast<size_t>(row) * D : compressed + static_cast<size_t>(row - own) * D;
        const uint16_t* from = kc + 8 * (tid & 7);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            Arch::copy_16(to + at(j, 8 * i + (tid & 7)), from + 64 * i, in ? 16 : 0);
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
    // acc = acc rescaled + P V. A warp has 32 heads and 64 dims.
    __device__ __forceinline__ void add_values(const uint16_t* values, float (&acc)[2][8][4]) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float lo = al[16 * h + g], hi = al[16 * h + g + 8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                acc[h][j][0] *= lo;
                acc[h][j][1] *= lo;
                acc[h][j][2] *= hi;
                acc[h][j][3] *= hi;
            }
        }
#pragma unroll
        for (int k = 0; k < T; k += 16) {
            uint32_t pa[2][4];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                Arch::ldmatrix_x4(pa[h], ps + at_p(16 * h + r8, k / 8 + c8));
            }
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                uint32_t v[4];
                Arch::ldmatrix_x4_trans(v, values + at(k + r8, 8 * warp + j + c8));
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    Arch::mma_f16(acc[h][j], pa[h], v[0], v[1]);
                    Arch::mma_f16(acc[h][j + 1], pa[h], v[2], v[3]);
                }
            }
        }
    }
    // Leaves the running maxima mx, the sums of the softmax and acc, not yet divided by them, in the block's slot of
    // each of its heads in `parts`, as attend_part does.
    __device__ __forceinline__ void store_part(float* parts, int t, int h0, int heads, int most_parts,
                                               const float (&mx)[2], const float (&acc)[2][8][4]) {
        const auto slot = [&](int head) {
            return parts + ((static_cast<size_t>(t) * heads + h0 + head) * most_parts + blockIdx.y) * (D + 2);
        };
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float* to = slot(16 * h + g + 8 * r) + 2;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    *reinterpret_cast<float2*>(to + 64 * warp + 8 * j + 2 * tq) =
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
                                          const float (&acc)[2][8][4]) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int head = 16 * h + g + 8 * r;
                const float f = 1.f / ((red[head] + red[32 + head]) + (red[64 + head] + red[96 + head]));
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    float o[4][2];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int d = 64 * warp + 32 * b + 8 * j + 2 * tq;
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
                        out.put_pair(t, h0 + head, D, 64 * warp + 32 * b + 8 * j + 2 * tq, o[j][0], o[j][1]);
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
template <Architecture Arch>
__device__ __forceinline__ void attend_tiles_block(HeadGroups out, const float* queries, const uint16_t* keys,
                                                   const uint16_t* compressed, int own, const unsigned* lists,
                                                   const int* counts, int stride, const float* sinks,
                                                   const float* rotations, int rope, int heads, float scale, int round,
                                                   float* parts, int part, int most_parts) {
    using A = TileAttention<Arch>;
    extern __shared__ __align__(16) float sm[];
    A a(sm);
    const bool split = parts != nullptr;
    const int blocks = heads / 32, t = blockIdx.x / blocks, h0 = blockIdx.x % blocks * 32;
    const int skip = split ? blockIdx.y * part : 0;
    const int n = split ? min(counts[t] - skip, part) : counts[t];
    if (split && n <= 0) {
        return;
    }
    const size_t first = (static_cast<size_t>(t) * heads + h0) * A::D;
    const unsigned* sel = lists + static_cast<size_t>(t) * stride + skip;
    const auto tile = [&](int j) { return a.ks + j % A::TILES * A::T * A::D; };
    // Two tiles load while the queries do, through the third.
    a.load_keys(tile(0), keys, compressed, own, a.key_row(sel, n), n);
    Arch::copies_grouped();
    a.load_keys(tile(1), keys, compressed, own, a.key_row(sel + A::T, n - A::T), n - A::T);
    Arch::copies_grouped();
    // The thread's row of the tile after next, read a tile ahead.
    unsigned ahead = a.key_row(sel + 2 * A::T, n - 2 * A::T);
    uint32_t q[32][4];
    a.load_queries(queries + first, scale, tile(2), q);
    // The sink starts the softmax: its weight is one at the running maximum, in one lane's share of the sum. A split
    // leaves it to attend_merge.
    const float sink = !split && a.quarter == 0 && a.tq == 0 ? 1.f : 0.f;
    float acc[2][8][4] = {}, mx[2], sum[2] = {sink, sink}, s[4];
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
        ahead = a.key_row(sel + (j + 3) * A::T, later - A::T);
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

#define ATTEND_TILES(Arch)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256, 1)                                                         \
        attend_tiles(HeadGroups out, const float* queries, const uint16_t* keys, const uint16_t* compressed,     \
                     int own, const unsigned* lists, const int* counts, int stride, const float* sinks,          \
                     const float* rotations, int rope, int heads, float scale, int round, float* parts, int part, \
                     int most_parts) {                                                                           \
        attend_tiles_block<Arch>(out, queries, keys, compressed, own, lists, counts, stride, sinks, rotations,   \
                                 rope, heads, scale, round, parts, part, most_parts);                            \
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

#define INDEX_TILES(Arch)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256, 1)                                                         \
        index_tiles(float* scores, int stride, const float* queries, const float* weights, const float* keys,    \
                    int key_count, int tokens, int heads, float scale, int start, int ratio) {                   \
        index_tiles_block<Arch>(scores, stride, queries, weights, keys, key_count, tokens, heads, scale, start,  \
                                ratio);                                                                          \
    }
