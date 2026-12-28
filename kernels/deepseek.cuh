// DeepSeek-V4.1's own kernels: the hyper-connections that carry its residual streams, and the Engram. The kernels
// every architecture runs, and the templates of those on the tensor cores, which each architecture's file instantiates.

#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cstdint>

#include "architecture.cuh"
#include "halves.cuh"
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
// TODO: time a few tokens in warps of their own: one after another, each further one takes a launch 0.5 us on an A40.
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
// TODO: load what add_gated in qwen4.cuh scales before its block's sum too, as here.
extern "C" __global__ void hyper_finish(const float* parts, int count, int stride, float* out, const float* weight,
                                        float eps, int n, uint8_t* rows) {
    __shared__ float squares;
    const size_t token = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    // The columns load beside the parts.
    const bool on = column < n;
    const float by = on ? weight[column] : 0.0f, collapse = on ? out[token * n + column] : 0.0f;
    const float total = parts_sum(parts + token * count * stride, count, stride, 1);
    if (threadIdx.x == 0) {
        squares = total;
    }
    __syncthreads();
    if (on) {
        const float scale = rsqrtf(squares / static_cast<float>(n) + eps);
        const float value = by * (collapse * scale);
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

// `value`, one of a block of 32 held one a lane, rounded to e4m3 by the power of two that fits the
// block's largest magnitude under 448.
// TODO: multiply by the scale's inverse, as the tiles do, and time that on each architecture.
template <E4m3Conversions E4m3>
__device__ __forceinline__ float fp8(float value) {
    const float scale = pow2_ceil(fmaxf(warp_max(fabsf(value)), 1e-4f) * (1.0f / FP8_MAX));
    return E4m3::nearest(E4m3::within(value / scale)) * scale;
}

// Keys' floats a thread of `finish_keys` holds.
constexpr int KEYS_HELD = 2;

// Block (token): finishes the token's key row of `n` floats, at most KEYS_HELD a thread and a multiple of 32, in
// `keys`: normed by `weight` as `norm_rows` does, its last `rope` floats turned by the token's row of `rotations` as
// `rope_rows` does, rounded as `fp8_rows` does; also in f16 into the token's row of `halves`, unless null.
template <Architecture Arch>
__device__ __forceinline__ void finish_keys_block(float* __restrict__ keys, const float* __restrict__ weight,
                                                  const float* __restrict__ rotations, uint16_t* __restrict__ halves,
                                                  int n, int rope, float eps) {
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
        key = fp8<typename Arch::E4m3>(key);
        if (d < n) {
            row[d] = key;
            if (halves != nullptr) {
                halves[token * n + d] = __half_as_ushort(__float2half_rn(key));
            }
        }
    }
}

// Rounds each block of 32 floats of `x`, `n` in all, to e4m3 as the host does. A warp a block.
template <Architecture Arch>
__device__ __forceinline__ void fp8_rows_block(float* x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = fp8<typename Arch::E4m3>(x[i]);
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

// The bytes of a row of `dim` values in 4 bits: `attention::fours` tells how they lie.
__device__ __forceinline__ size_t fours_bytes(int dim) { return (dim / 2 + dim / 16 + 3) & ~3; }

// The value of the lowest 4 bits of `code` times `scale`.
__device__ __forceinline__ float four_of(unsigned code, float scale) {
    // Twice each magnitude, 4 bits each.
    const unsigned twice = (0xC8643210u >> (4 * (code & 7))) & 15;
    return __uint_as_float(__float_as_uint(static_cast<float>(twice) * 0.5f * scale) | (code & 8) << 28);
}

// Values 4j .. 4j + 3 of row `row` of the keys a token attends to, numbered across `window` slots of a ring, then
// the chunk's `tokens` rows, then the compressed rows.
template <E4m3Conversions E4m3>
__device__ __forceinline__ float4 key_values(const float* ring, const float* chunk, const uint8_t* compressed,
                                             unsigned window, unsigned tokens, unsigned row, int head_dim, int j) {
    if (row < window + tokens) {
        const float* from = row < window ? ring + static_cast<size_t>(row) * head_dim
                                         : chunk + static_cast<size_t>(row - window) * head_dim;
        return reinterpret_cast<const float4*>(from)[j];
    }
    const uint8_t* from = compressed + (row - window - tokens) * fours_bytes(head_dim);
    const unsigned codes = reinterpret_cast<const uint16_t*>(from)[j];
    const float scale = E4m3::value(from[head_dim / 2 + j / 4]);
    return make_float4(four_of(codes, scale), four_of(codes >> 4, scale), four_of(codes >> 8, scale),
                       four_of(codes >> 12, scale));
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
// TODO: turn the queries while they load, as attend_tiles does, in place of a launch of rope_rows before it.
template <Architecture Arch>
__device__ __forceinline__ void attend_part_block(float* parts, const float* queries, const float* ring,
                                                  const float* chunk, const uint8_t* compressed, int window,
                                                  int tokens, const unsigned* lists, const int* counts, int stride,
                                                  int part, int most_parts, int heads, int head_dim, float scale) {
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
            reinterpret_cast<float4*>(tile)[k * (head_dim / 4) + j] =
                key_values<typename Arch::E4m3>(ring, chunk, compressed, window, tokens, list[first + k], head_dim, j);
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
        Written{at[head / heads], half}.put(start(t, head, dims) + d, value);
    }

    // Writes `low` and `high` to the even dim `d` and the one after it of head `head` of token `t`.
    __device__ __forceinline__ void put_pair(int t, int head, int dims, int d, float low, float high) const {
        Written{at[head / heads], half}.put_pair(start(t, head, dims) + d, low, high);
    }
};

// Block (token, eight heads, 32 dims), a warp a head: the softmax of the head's sink and its parts in order, turned
// back and, when `round`, rounded to e4m3, into `out` or, given `rows`, into plain int8 rows of `cols` values.
// TODO: let merge_groups in attention.cuh write int8 rows too, in place of a launch that rounds after it.
template <Architecture Arch>
__device__ __forceinline__ void attend_merge_block(const HeadGroups& out, const float* parts, const int* counts,
                                                   int part, int most_parts, const float* sinks,
                                                   const float* rotations, int heads, int head_dim, int rope,
                                                   int round, uint8_t* rows, int cols) {
    constexpr int AHEAD = 16;
    const int token = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int head = blockIdx.y * 8 + warp, d = 32 * blockIdx.z + lane;
    if (head >= heads) {
        return;
    }
    const float* slots = parts + (static_cast<size_t>(token) * heads + head) * most_parts * part_floats(head_dim);
    const auto slot = [&](int p) { return slots + p * part_floats(head_dim); };
    // Several parts load at once, the first of them beside the token's count, then add up in order.
    float most[AHEAD], sum[AHEAD], ahead[AHEAD];
    const auto load = [&](int first) {
#pragma unroll
        for (int k = 0; k < AHEAD; ++k) {
            const bool in = first + k < most_parts;
            const float* from = slot(in ? first + k : 0);
            most[k] = from[0];
            sum[k] = from[1];
            ahead[k] = from[2 + d];
        }
    };
    load(0);
    const float sink = sinks[head], own = slot(lane < most_parts ? lane : 0)[0];
    const int tail = head_dim - rope;
    const float* rotation = rotations + static_cast<size_t>(token) * rope;
    const float2 by = d >= tail ? reinterpret_cast<const float2*>(rotation)[(d - tail) / 2] : make_float2(1.0f, 0.0f);
    const int used = (counts[token] + part - 1) / part;
    // The largest maximum first, so that every part's weight is known before its sums are added.
    float top = lane < used ? fmaxf(sink, own) : sink;
    for (int p = lane + 32; p < used; p += 32) {
        top = fmaxf(top, slot(p)[0]);
    }
    top = warp_max(top);
    // The sink starts the softmax: its weight is one at its own score.
    float total = expf(sink - top), acc = 0.0f;
    for (int first = 0; first < used; first += AHEAD) {
        if (first > 0) {
            load(first);
        }
#pragma unroll
        for (int k = 0; k < AHEAD; ++k) {
            if (first + k < used) {
                const float take = expf(most[k] - top);
                total += sum[k] * take;
                acc += ahead[k] * take;
            }
        }
    }
    float value = acc / total;
    // A rotated pair sits in neighbouring lanes, its first value in the even one.
    const float partner = __shfl_xor_sync(0xffffffffu, value, 1);
    if (d >= tail) {
        const float2 turned =
            lane % 2 == 0 ? turn(value, partner, by.x, by.y, -1.0f) : turn(partner, value, by.x, by.y, -1.0f);
        value = lane % 2 == 0 ? turned.x : turned.y;
    }
    if (round) {
        value = fp8<typename Arch::E4m3>(value);
    }
    if (rows == nullptr) {
        out.put(token, head, head_dim, d, value);
    } else {
        const size_t at = (static_cast<size_t>(token) * heads + head) * head_dim + d;
        round_group(value, rows + at / cols * int8_row_bytes(cols), cols, static_cast<int>(at % cols) / 32, lane);
    }
}

// Averages the `copies` streams, COPIES at most, of each of `tokens` tokens, `dim` floats a stream, in the host's order
// into the token's row of `out`, `stride` floats a token. A thread a column.
extern "C" __global__ void average_streams(const float* streams, float* out, int tokens, int copies, int dim,
                                           int stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(tokens) * dim) {
        return;
    }
    const size_t t = i / dim, j = i % dim;
    // The streams load together, then add up in order.
    float held[COPIES], sum = 0.0f;
#pragma unroll
    for (int copy = 0; copy < COPIES; ++copy) {
        held[copy] = copy < copies ? streams[(t * copies + copy) * dim + j] : 0.0f;
    }
#pragma unroll
    for (int copy = 0; copy < COPIES; ++copy) {
        sum += held[copy];
    }
    out[t * stride + j] = sum / static_cast<float>(copies);
}

// Writes the keys of the chunk's last tokens, up to `slots` of them, to their slots of the ring. A
// thread a float.
extern "C" __global__ void store_window(float* ring, const float* chunk, int start, int tokens, int slots,
                                        int head_dim) {
    const int kept = min(tokens, slots), first = tokens - kept;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(kept) * head_dim) {
        const int t = first + static_cast<int>(i / head_dim), j = static_cast<int>(i % head_dim);
        ring[static_cast<size_t>((start + t) % slots) * head_dim + j] = chunk[static_cast<size_t>(t) * head_dim + j];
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

// `value`, one of a block of 32 held one a lane, rounded to e2m1 by a power of two, as `rounding::fp4` does.
__device__ __forceinline__ float fp4(float value) {
    const float scale = pow2_ceil(fmaxf(warp_max(fabsf(value)), FP4_MAX * 1.17549435e-38f) * (1.0f / FP4_MAX));
    return e2m1(fminf(fmaxf(value / scale, -FP4_MAX), FP4_MAX)) * scale;
}

// Rounds each block of 32 floats of `x`, `n` in all, as `fp4` does. A thread a float.
extern "C" __global__ void fp4_rows(float* x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool inside = i < n;
    const float rounded = fp4(inside ? x[i] : 0.0f);
    if (inside) {
        x[i] = rounded;
    }
}

// Rounds the rows of `x`, `width` floats each and `n` in all, into rows of `out` in 4 bits, as `attention::fours`
// writes them: a scale for each 16 values. A thread a float.
template <Architecture Arch>
__device__ __forceinline__ void write_fours_block(uint8_t* out, const float* x, size_t n, int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool inside = i < n;
    const float value = inside ? x[i] : 0.0f;
    const float scale = Arch::E4m3::nearest(fmaxf(half_warp_max(fabsf(value)), FP4_MAX / 512.0f) / FP4_MAX);
    const float rounded = e2m1(fminf(fmaxf(value / scale, -FP4_MAX), FP4_MAX));
    const unsigned bits = __float_as_uint(rounded), magnitude = bits & 0x7fffffffu;
    // From 1 on the exponent and the first bit of the mantissa count up as the codes do.
    const unsigned code =
        fabsf(rounded) < 1.0f ? static_cast<unsigned>(2.0f * fabsf(rounded)) : (magnitude >> 22) - 252;
    const unsigned four = code | (bits >> 31) << 3;
    const unsigned next = __shfl_xor_sync(0xffffffffu, four, 1);
    if (!inside) {
        return;
    }
    uint8_t* row = out + i / width * fours_bytes(width);
    const int d = static_cast<int>(i % width);
    if (d % 2 == 0) {
        row[d / 2] = static_cast<uint8_t>(four | next << 4);
    }
    if (d % 16 == 0) {
        row[width / 2 + d / 16] = static_cast<uint8_t>(Arch::E4m3::code(scale));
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

    // As Plain's; the blocks load at once, and each block and row in it follow from those `step` before undivided.
    template <int AHEAD>
    __device__ __forceinline__ void ahead(int from, int step, int held, unsigned (&at)[AHEAD]) const {
        const int blocks_a_step = step / block, rows_a_step = step % block;
        int nth = from / block, row = from % block, rows[AHEAD];
        unsigned of[AHEAD];
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) {
            of[j] = blocks[j < held ? nth : 0];
            rows[j] = row;
            const bool next = row + rows_a_step >= block;
            nth += blocks_a_step + next;
            row += rows_a_step - (next ? block : 0);
        }
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) {
            at[j] = of[j] * block + rows[j];
        }
    }
};

// The rows of a token's `held` candidate blocks at `blocks`, of `block` rows each, of which it sees `visible`.
__device__ __forceinline__ int rows_in_blocks(const unsigned* blocks, int held, int block, int visible) {
    return held == 0 ? 0 : (held - 1) * block + min(block, visible - static_cast<int>(blocks[held - 1]) * block);
}

// As the shared `index_pick`, among the rows of the token's `candidate_counts[t]` blocks of `block` rows in its `keep`
// slots of `candidates` alone.
// TODO: try 8 in 64 registers for 68 on Turing: the index of 1,024 tokens over 1,793 keys may take 21 us less of 3,493 on an RTX 2080 Ti.
#define CANDIDATE_PICK(AHEAD)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        candidate_pick_##AHEAD(const float* scores, int stride, const unsigned* candidates,                      \
                               const int* candidate_counts, int keep, int block, unsigned* picks, int* counts,   \
                               int k, int key_count, int start, int ratio) {                                     \
        const int token = blockIdx.x, visible = seen(start + token, ratio, key_count);                           \
        const unsigned* blocks = candidates + static_cast<size_t>(token) * keep;                                 \
        const int n = rows_in_blocks(blocks, candidate_counts[token], block, visible);                           \
        highest<AHEAD>(scores + static_cast<size_t>(token) * stride, n, InBlocks{blocks, block},                 \
                       picks + static_cast<size_t>(token) * k, k);                                               \
        if (threadIdx.x == 0) {                                                                                  \
            counts[token] = min(n, k);                                                                           \
        }                                                                                                        \
    }

CANDIDATE_PICK(8)
CANDIDATE_PICK(16)
CANDIDATE_PICK(32)
CANDIDATE_PICK(64)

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
// the newest and the `keep - 1` others with the highest best scores, of which a thread loads AHEAD at once.
#define CANDIDATE_BLOCKS(AHEAD)                                                                                  \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        candidate_blocks_##AHEAD(const float* best, int best_stride, unsigned* candidates, int* counts, int keep, \
                                 int block, int key_count, int start, int ratio) {                               \
        const int token = blockIdx.x, blocks = (seen(start + token, ratio, key_count) + block - 1) / block;      \
        unsigned* out = candidates + static_cast<size_t>(token) * keep;                                          \
        if (blocks <= keep) {                                                                                    \
            for (int i = threadIdx.x; i < blocks; i += blockDim.x) {                                             \
                out[i] = static_cast<unsigned>(i);                                                               \
            }                                                                                                    \
        } else {                                                                                                 \
            highest<AHEAD>(best + static_cast<size_t>(token) * best_stride, blocks - 1, Plain{}, out, keep - 1); \
            if (threadIdx.x == 0) {                                                                              \
                out[keep - 1] = static_cast<unsigned>(blocks - 1);                                               \
            }                                                                                                    \
        }                                                                                                        \
        if (threadIdx.x == 0) {                                                                                  \
            counts[token] = min(blocks, keep);                                                                   \
        }                                                                                                        \
    }

CANDIDATE_BLOCKS(8)
CANDIDATE_BLOCKS(16)
CANDIDATE_BLOCKS(32)
CANDIDATE_BLOCKS(64)

// Each of `tokens` tokens' key rows as `attend_part` numbers them, the first token at `start`: its window's
// oldest first, from the ring's `slots` or the chunk's keys, then the compressed rows of its picks, `k` slots a
// token; `stride` entries a token, and how many it reads. A thread an entry.
extern "C" __global__ void key_lists(unsigned* lists, int* counts, const unsigned* picks, const int* pick_counts, int k,
                                     int tokens, int stride, int start, int window, int slots) {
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
        row = static_cast<unsigned>(p >= start ? slots + p - start : p % slots);
    } else if (entry < in_window + picked) {
        row = static_cast<unsigned>(slots + tokens) + picks[static_cast<size_t>(token) * k + entry - in_window];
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

// The cosines and sines of dims d .. d + 3, two pairs; dims before `off` stay as they are.
__device__ __forceinline__ float4 cos_sin(const float* cs, int off, int d) {
    return d >= off ? *reinterpret_cast<const float4*>(cs + d - off) : make_float4(1.f, 0.f, 1.f, 0.f);
}

// attend_tiles' shared memory (BYTES) and a thread's place in its block of a warp for 4 of its HEADS
// heads, 32 or 16.
template <Architecture Arch, int HEADS>
struct TileAttention {
    // The dims of a query, the keys of a tile, and the tiles of keys in shared memory: with copies that land later a
    // ring of three, else the one tile that fits beside the softmax in 64 KB.
    static constexpr int D = 512, T = 32, TILES = Arch::STAGES > 2 ? 3 : 1;
    // The halves of 16 heads, the keys of a tile a thread copies its share of, and the dims a warp sums.
    static constexpr int HALVES = HEADS / 16, EACH = T / HEADS, DIMS = D / (HEADS / 4);
    static constexpr int BYTES = TILES * T * D * 2 + 32 * T * 2 + 4 * 32 * 4 + 32 * 4;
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
    // The queries x, their last `rope` dims, at most 64, turned by the token's `rotation`, times scale as f16 into qs,
    // then the warp's 16 heads into registers as mma operands.
    __device__ __forceinline__ void load_queries(const float* x, const float* rotation, int rope, float scale,
                                                 uint16_t* qs, uint32_t (&q)[32][4]) {
        constexpr int ROPED = 64;
        const int row = tid >> 3, tail = D - rope;
        float4 v[16];
        float2 by[ROPED / 16];
#pragma unroll
        for (int i = 0; i < 16; i++) {
            v[i] = *reinterpret_cast<const float4*>(x + row * D + 32 * i + 4 * (tid & 7));
        }
        // The thread's four dims of each of the last ROPED / 32 runs of 32 are two pairs.
#pragma unroll
        for (int i = 0; i < ROPED / 16; i++) {
            const int d = D - ROPED + 32 * (i / 2) + 4 * (tid & 7) + 2 * (i % 2);
            by[i] = d >= tail ? *reinterpret_cast<const float2*>(rotation + d - tail) : make_float2(1.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < ROPED / 16; i++) {
            const int d = D - ROPED + 32 * (i / 2) + 4 * (tid & 7) + 2 * (i % 2);
            float4& four = v[16 - ROPED / 32 + i / 2];
            float &first = i % 2 == 0 ? four.x : four.z, &second = i % 2 == 0 ? four.y : four.w;
            if (d >= tail) {
                const float2 turned = turn(first, second, by[i].x, by[i].y, 1.0f);
                first = turned.x;
                second = turned.y;
            }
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
    // The thread's 64 values of each of its compressed rows in a tile, in 4 bits, with their scales.
    struct Fours {
        uint4 values[EACH][2];
        uint32_t scales[EACH];
        bool in[EACH];
    };
    // Starts to copy a tile of keys, the thread's the rows `rows`, of which n are left, where they are of the `own`
    // rows of `keys`; those of `compressed` after them start on their way to registers, for `store_fours`.
    __device__ __forceinline__ Fours load_keys(uint16_t* to, const uint16_t* keys, const uint8_t* compressed,
                                               unsigned own, const Rows& rows, int n) {
        Fours fours;
#pragma unroll
        for (int e = 0; e < EACH; e++) {
            const int j = (tid >> 3) + HEADS * e;
            const bool in = j < n;
            const unsigned row = in ? rows.at[e] : 0u;
            fours.in[e] = row >= own;
            if (fours.in[e]) {
                const uint8_t* from = compressed + (row - own) * fours_bytes(D);
                fours.values[e][0] = reinterpret_cast<const uint4*>(from)[2 * (tid & 7)];
                fours.values[e][1] = reinterpret_cast<const uint4*>(from)[2 * (tid & 7) + 1];
                fours.scales[e] = reinterpret_cast<const uint32_t*>(from + D / 2)[tid & 7];
            } else {
                const uint16_t* from = keys + static_cast<size_t>(row) * D + 8 * (tid & 7);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    Arch::copy_16(to + at(j, 8 * i + (tid & 7)), from + 64 * i, in ? 16 : 0);
                }
            }
        }
        return fours;
    }
    // Two of the f16 whose high bytes `high` holds, those that `pick` names, times `scale`; their low bytes are 0.
    __device__ __forceinline__ static uint32_t scaled_pair(uint32_t high, uint32_t pick, __half2 scale) {
        const uint32_t bits = __byte_perm(high, 0, pick);
        const __half2 pair = __hmul2(*reinterpret_cast<const __half2*>(&bits), scale);
        return *reinterpret_cast<const uint32_t*>(&pair);
    }
    // Four values in the lowest 16 bits of `codes`, times `scale`, as f16.
    __device__ __forceinline__ static uint2 four_fours(uint32_t codes, __half2 scale) {
        // The high bytes of the magnitudes' f16, 0 0.5 1 1.5 and 2 3 4 6, then those of the signs.
        const uint32_t high = __byte_perm(0x3E3C3800, 0x46444240, codes) | __byte_perm(0x8000, 0, codes >> 3 & 0x1111);
        return make_uint2(scaled_pair(high, 0x1404, scale), scaled_pair(high, 0x3424, scale));
    }
    // Writes the compressed rows of the tile that `fours` holds as f16. A row's threads each write another of 8
    // neighbouring chunks at a time, which lie in distinct banks: chunk i ^ u of thread u's 8 as its i-th.
    __device__ __forceinline__ void store_fours(uint16_t* to, const Fours& fours) {
        const int u = tid & 7;
#pragma unroll
        for (int e = 0; e < EACH; e++) {
            if (!fours.in[e]) {
                continue;
            }
            const int j = (tid >> 3) + HEADS * e;
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const uint4 four = u & 4 ? fours.values[e][1 - half] : fours.values[e][half];
                const uint4 pairs = u & 2 ? make_uint4(four.z, four.w, four.x, four.y) : four;
                const uint4 words = u & 1 ? make_uint4(pairs.y, pairs.x, pairs.w, pairs.z) : pairs;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int chunk = (4 * half + k) ^ u;
                    const uint32_t word = k == 0 ? words.x : k == 1 ? words.y : k == 2 ? words.z : words.w;
                    const __half2 scale = __half2half2(Arch::E4m3::half((fours.scales[e] >> (8 * (chunk / 2))) & 0xff));
                    const uint2 low = four_fours(word, scale), high = four_fours(word >> 16, scale);
                    *reinterpret_cast<uint4*>(to + at(j, 8 * u + chunk)) = make_uint4(low.x, low.y, high.x, high.y);
                }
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
    // Adds the lanes' shares of the softmax's sums, by quarter into red.
    __device__ __forceinline__ void gather_sums(float (&sum)[2]) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
        }
        if (tq == 0) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                red[32 * quarter + 16 * half + g + 8 * i] = sum[i];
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
                        Arch::E4m3::round_eight(o, scale, pow2_inverse(scale));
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
// sums, after temp's ds_attn. Each head of the token's query in `queries`, its last `rope` dims turned by the token's
// `rotations`, attends over the rows its list names, numbered across the `own` rows of `keys` in f16, the ring's and
// the chunk's, then those of `compressed` in 4 bits, each key also its value, with its sink of `sinks` taking a share;
// the output is turned back and, when `round`, rounded to e4m3, into its group's rows of `out`.
// With `parts`, block (token, 32 heads, split) takes the `part` keys of the list from split * part on, and leaves its
// heads' sums without the sink in their slots of `parts`, `most_parts` a head, for attend_merge.
template <Architecture Arch, int HEADS>
__device__ __forceinline__ void attend_tiles_block(const HeadGroups& out, const float* queries, const uint16_t* keys,
                                                   const uint8_t* compressed, int own, const unsigned* lists,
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
    // In a ring two tiles load while the queries do, through the third; their rows with the count, as far as the list
    // has room.
    const int room = stride - skip;
    const typename A::Rows rows[2] = {a.key_rows(sel, room), a.key_rows(sel + A::T, room - A::T)};
    const int n = split ? min(counts[t] - skip, part) : counts[t];
    if (split && n <= 0) {
        return;
    }
    typename A::Fours fours[2];
    if constexpr (A::TILES > 1) {
        fours[0] = a.load_keys(tile(0), keys, compressed, own, rows[0], n);
        Arch::copies_grouped();
        fours[1] = a.load_keys(tile(1), keys, compressed, own, rows[1], n - A::T);
        Arch::copies_grouped();
    }
    // The thread's rows of the next tile to load, read a tile ahead.
    typename A::Rows ahead = A::TILES > 1 ? a.key_rows(sel + 2 * A::T, n - 2 * A::T) : rows[0];
    uint32_t q[32][4];
    a.load_queries(queries + first, rotations + static_cast<size_t>(t) * rope, rope, scale, tile(A::TILES - 1), q);
    // The sink starts the softmax: its weight is one at the running maximum, in one lane's share of the sum. A split
    // leaves it to attend_merge.
    const float sink = !split && a.quarter == 0 && a.tq == 0 ? 1.f : 0.f;
    typename A::Sums acc = {};
    float mx[2], sum[2] = {sink, sink}, s[4];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        mx[i] = split ? -INFINITY : sinks[h0 + 16 * a.half + a.g + 8 * i];
    }
    if constexpr (A::TILES > 1) {
        a.store_fours(tile(0), fours[0]);
        a.store_fours(tile(1), fours[1]);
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
            const typename A::Fours next = a.load_keys(tile(j + 2), keys, compressed, own, ahead, later);
            Arch::copies_grouped();
            ahead = a.key_rows(sel + (j + 3) * A::T, later - A::T);
            Arch::template copies_pending<1>();
            __syncthreads();
            a.add_values(tile(j), acc);
            if ((j + 1) * A::T < n) {
                a.score(tile(j + 1), q, n - (j + 1) * A::T, s);
            }
            a.store_fours(tile(j + 2), next);
            __syncthreads();
        }
    } else {
        // Each pass: tile j, its scores, their softmax, then its values.
#pragma unroll 1
        for (int j = 0; j * A::T < n; j++) {
            // TODO: hold the next 4-bit rows in registers: 256 tokens 2% less over 640 keys, 3% more over 200 (RTX 2080 Ti).
            const int here = n - j * A::T;
            __syncthreads();
            a.store_fours(tile(j), a.load_keys(tile(j), keys, compressed, own, ahead, here));
            ahead = a.key_rows(sel + (j + 1) * A::T, here - A::T);
            __syncthreads();
            a.score(tile(j), q, here, s);
            __syncthreads();
            a.softmax(s, mx, sum);
            __syncthreads();
            a.add_values(tile(j), acc);
        }
    }
    a.gather_sums(sum);
    __syncthreads();
    if (split) {
        a.store_part(parts, t, h0, heads, most_parts, mx, acc);
    } else {
        a.store(out, t, h0, rotations + static_cast<size_t>(t) * rope, A::D - rope, round != 0, acc);
    }
}

// The tiles of a list that attend_scores and attend_sums take at most; the dims a block of attend_sums sums and the
// ring of tiles it sums them from, as small as lets two blocks share a multiprocessor on Ampere.
constexpr int LIST_TILES = 20, SUM_DIMS = 128, HELD = 2;

// Block (token's 32 heads, part): the scores attend_tiles_block gives the `part` keys of the list from its part on.
// A tile's 16 heads take 128 threads' four each in `scores`, 16 heads' LIST_TILES tiles after another's.
template <Architecture Arch>
__device__ __forceinline__ void attend_scores_block(float4* scores, const float* queries, const uint16_t* keys,
                                                    const uint8_t* compressed, int own, const unsigned* lists,
                                                    const int* counts, int stride, const float* rotations, int rope,
                                                    int heads, float scale, int part) {
    using A = TileAttention<Arch, 32>;
    extern __shared__ __align__(16) float sm[];
    A a(sm);
    const int blocks = heads / 32, t = blockIdx.x / blocks, h0 = blockIdx.x % blocks * 32;
    const int skip = blockIdx.y * part, room = stride - skip;
    const unsigned* sel = lists + static_cast<size_t>(t) * stride + skip;
    const auto tile = [&](int j) { return a.ks + j % A::TILES * A::T * A::D; };
    const typename A::Rows rows[2] = {a.key_rows(sel, room), a.key_rows(sel + A::T, room - A::T)};
    const int n = min(counts[t] - skip, part);
    if (n <= 0) {
        return;
    }
    typename A::Fours fours[2];
    if constexpr (A::TILES > 1) {
        fours[0] = a.load_keys(tile(0), keys, compressed, own, rows[0], n);
        Arch::copies_grouped();
        fours[1] = a.load_keys(tile(1), keys, compressed, own, rows[1], n - A::T);
        Arch::copies_grouped();
    }
    typename A::Rows ahead = A::TILES > 1 ? a.key_rows(sel + 2 * A::T, n - 2 * A::T) : rows[0];
    uint32_t q[32][4];
    a.load_queries(queries + (static_cast<size_t>(t) * heads + h0) * A::D, rotations + static_cast<size_t>(t) * rope,
                   rope, scale, tile(A::TILES - 1), q);
    float4* to = scores + ((static_cast<size_t>(t) * heads + h0) / 16 + a.half) * LIST_TILES * 128 +
                 skip / A::T * 128 + 32 * a.quarter + a.lane;
    const auto put = [&](int j, const float(&s)[4]) { to[128 * j] = make_float4(s[0], s[1], s[2], s[3]); };
    float s[4];
    if constexpr (A::TILES > 1) {
        a.store_fours(tile(0), fours[0]);
        a.store_fours(tile(1), fours[1]);
        Arch::template copies_pending<1>();
        __syncthreads();
        // Each pass: the scores of tile j, then tile j + 2 into the place of tile j - 1.
#pragma unroll 1
        for (int j = 0; j * A::T < n; j++) {
            a.score(tile(j), q, n - j * A::T, s);
            put(j, s);
            const int later = n - (j + 2) * A::T;
            __syncthreads();
            if (later > 0) {
                a.store_fours(tile(j + 2), a.load_keys(tile(j + 2), keys, compressed, own, ahead, later));
            }
            Arch::copies_grouped();
            ahead = a.key_rows(sel + (j + 3) * A::T, later - A::T);
            Arch::template copies_pending<1>();
            __syncthreads();
        }
    } else {
#pragma unroll 1
        for (int j = 0; j * A::T < n; j++) {
            const int here = n - j * A::T;
            __syncthreads();
            a.store_fours(tile(j), a.load_keys(tile(j), keys, compressed, own, ahead, here));
            ahead = a.key_rows(sel + (j + 1) * A::T, here - A::T);
            __syncthreads();
            a.score(tile(j), q, here, s);
            put(j, s);
        }
    }
}

// attend_sums' shared memory (BYTES), a thread's place in its block of 4 warps, each with SUM_DIMS / 4 dims of 16
// heads, and the ring of HELD tiles of values it sums from.
template <Architecture Arch>
struct TileSums {
    using A = TileAttention<Arch, 16>;
    static constexpr int D = A::D, T = A::T, ENTRIES = LIST_TILES * T;
    static constexpr int BYTES = HELD * T * SUM_DIMS * 2 + LIST_TILES * (16 * T * 2 + 64 * 4 + 16 * 4 + T * 4);
    uint16_t *vs, *ps;     // [HELD][T][SUM_DIMS] values, [LIST_TILES][16][T] softmax
    float *red, *al;       // [LIST_TILES][4][16] maxima by quarter and head, [LIST_TILES][16] factors
    unsigned* listed;      // [ENTRIES] the token's list
    int tid, lane, warp, tq, g, r8, c8;
    // The row of a tile the thread copies its share of, and which 32 of its dims.
    int row, u;
    __device__ __forceinline__ explicit TileSums(float* sm) {
        vs = reinterpret_cast<uint16_t*>(sm);
        ps = vs + HELD * T * SUM_DIMS;
        red = reinterpret_cast<float*>(ps + LIST_TILES * 16 * T);
        al = red + LIST_TILES * 64;
        listed = reinterpret_cast<unsigned*>(al + LIST_TILES * 16);
        tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, tq = lane & 3, g = lane >> 2;
        r8 = (lane & 7) + 8 * ((lane >> 3) & 1), c8 = lane >> 4;
        row = tid >> 2, u = tid & 3;
    }
    // As TileAttention's places, for rows of SUM_DIMS values.
    __device__ __forceinline__ static int at(int r, int c) { return r * SUM_DIMS + 8 * (c ^ (r & 7)); }
    __device__ __forceinline__ uint16_t* tile(int j) const { return vs + j % HELD * T * SUM_DIMS; }
    // The thread's 32 values of a compressed row, in 4 bits, with their scales; or which row of f16 it copies.
    struct Values {
        uint4 codes;
        uint32_t scales;
        unsigned at;
        bool fours;
    };
    // Reads the thread's share, from dim `from` on, of row `at` of the list's, where it is a compressed one.
    __device__ __forceinline__ Values codes(const uint8_t* compressed, unsigned own, unsigned at, bool in,
                                            int from) const {
        Values v{};
        v.at = in ? at : 0u;
        v.fours = in && at >= own;
        if (v.fours) {
            const uint8_t* bytes = compressed + (at - own) * fours_bytes(D);
            v.codes = reinterpret_cast<const uint4*>(bytes + from / 2)[u];
            v.scales = reinterpret_cast<const uint16_t*>(bytes + D / 2 + from / 16)[u];
        }
        return v;
    }
    // Starts to copy the thread's share of tile j, where it is of a row in f16.
    __device__ __forceinline__ void copy(int j, const uint16_t* keys, const Values& v, bool in, int from) const {
        if (v.fours) {
            return;
        }
        const uint16_t* row_at = keys + static_cast<size_t>(v.at) * D + from + 8 * u;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            Arch::copy_16(tile(j) + at(row, 4 * i + u), row_at + 32 * i, in ? 16 : 0);
        }
    }
    // Writes the thread's share of tile j, where it is of a compressed row, as f16, by turns of distinct banks.
    __device__ __forceinline__ void store(int j, const Values& v) const {
        if (!v.fours) {
            return;
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int chunk = k ^ u;
            const uint32_t word = chunk == 0 ? v.codes.x : chunk == 1 ? v.codes.y : chunk == 2 ? v.codes.z : v.codes.w;
            const __half code = __ushort_as_half(((v.scales >> (8 * (chunk / 2))) & 0xff) << 7);
            const __half2 scale = __half2half2(__hmul(code, __ushort_as_half(0x5C00)));
            const uint2 low = A::four_fours(word, scale), high = A::four_fours(word >> 16, scale);
            *reinterpret_cast<uint4*>(tile(j) + at(row, 4 * u + chunk)) = make_uint4(low.x, low.y, high.x, high.y);
        }
    }
    // The softmax of `tiles` tiles of scores into ps, one after another as TileAttention's, after the sinks in mx;
    // gives the lane's share of the sums. Needs every tile's maxima in red.
    __device__ __forceinline__ void softmax(const float4 (&s)[LIST_TILES], int tiles, float (&mx)[2],
                                            float (&sum)[2]) const {
        sum[0] = sum[1] = warp == 0 && tq == 0 ? 1.0f : 0.0f;
#pragma unroll
        for (int j = 0; j < LIST_TILES; j++) {
            if (j >= tiles) {
                continue;
            }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int h = g + 8 * i;
                const float* r = red + 64 * j + h;
                const float top = fmaxf(fmaxf(mx[i], fmaxf(r[0], r[16])), fmaxf(r[32], r[48]));
                const float a = __expf(mx[i] - top);
                const float p0 = __expf((i == 0 ? s[j].x : s[j].z) - top);
                const float p1 = __expf((i == 0 ? s[j].y : s[j].w) - top);
                mx[i] = top;
                sum[i] = sum[i] * a + (p0 + p1);
                *reinterpret_cast<uint32_t*>(ps + j * 16 * T + A::at_p(h, warp) + 2 * tq) = pack_halves(p0, p1);
                if (warp == 0 && tq == 0) {
                    al[16 * j + h] = a;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
        }
    }
    // Each head's maximum of its scores of the warp's keys, a tile after another, into red.
    __device__ __forceinline__ void maxima(const float4 (&s)[LIST_TILES]) const {
#pragma unroll
        for (int j = 0; j < LIST_TILES; j++) {
            float m[2] = {fmaxf(s[j].x, s[j].y), fmaxf(s[j].z, s[j].w)};
#pragma unroll
            for (int i = 0; i < 2; i++) {
                m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], 1));
                m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], 2));
                if (tq == 0) {
                    red[64 * j + 16 * warp + g + 8 * i] = m[i];
                }
            }
        }
    }
    // acc = acc rescaled + P V of tile j, the warp's 32 dims, as TileAttention's.
    __device__ __forceinline__ void add_values(int j, float (&acc)[4][4]) const {
        const float lo = al[16 * j + g], hi = al[16 * j + g + 8];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc[c][0] *= lo;
            acc[c][1] *= lo;
            acc[c][2] *= hi;
            acc[c][3] *= hi;
        }
#pragma unroll
        for (int k = 0; k < T; k += 16) {
            uint32_t pa[4];
            Arch::ldmatrix_x4(pa, ps + j * 16 * T + A::at_p(r8, k / 8 + c8));
#pragma unroll
            for (int c = 0; c < 4; c += 2) {
                uint32_t v[4];
                Arch::ldmatrix_x4_trans(v, tile(j) + at(k + r8, 4 * warp + c + c8));
                Arch::mma_f16(acc[c], pa, v[0], v[1]);
                Arch::mma_f16(acc[c + 1], pa, v[2], v[3]);
            }
        }
    }
};

// Block (token's 16 heads, SUM_DIMS dims): those dims of attend_tiles_block's outputs, bit for bit, from the `scores`
// of attend_scores, into `out` or, given `rows`, into the token's plain int8 rows of `cols` values.
template <Architecture Arch>
__device__ __forceinline__ void attend_sums_block(const HeadGroups& out, uint8_t* rows, int cols,
                                                  const float4* scores, const uint16_t* keys,
                                                  const uint8_t* compressed, int own, const unsigned* lists,
                                                  const int* counts, int stride, const float* sinks,
                                                  const float* rotations, int rope, int heads, int round) {
    using S = TileSums<Arch>;
    static_assert(S::BYTES == 45824, "SUMS_SHARED of src/deepseek41/kernels.rs");
    constexpr int T = S::T, D = S::D;
    extern __shared__ __align__(16) float sm[];
    const S a(sm);
    const int blocks = heads / 16, t = blockIdx.x / blocks, h0 = blockIdx.x % blocks * 16;
    const int from = blockIdx.y * SUM_DIMS;
    const unsigned* sel = lists + static_cast<size_t>(t) * stride;
    scores += (static_cast<size_t>(t) * blocks + h0 / 16) * LIST_TILES * 128 + a.tid;
    // The scores, the list and the first tiles' rows load at once.
    float4 s[LIST_TILES];
#pragma unroll
    for (int j = 0; j < LIST_TILES; j++) {
        s[j] = scores[j * 128];
    }
    unsigned row_of[2 * HELD], entries[S::ENTRIES / 128];
#pragma unroll
    for (int j = 0; j < 2 * HELD; j++) {
        const int k = j * T + a.row;
        row_of[j] = k < stride ? sel[k] : 0u;
    }
#pragma unroll
    for (int j = 0; j < S::ENTRIES / 128; j++) {
        entries[j] = 128 * j + a.tid < stride ? sel[128 * j + a.tid] : 0u;
    }
    float mx[2] = {sinks[h0 + a.g], sinks[h0 + a.g + 8]};
    const int n = counts[t], tiles = (n + T - 1) / T;
    const auto in = [&](int j) { return j * T + a.row < n; };
#pragma unroll
    for (int j = 0; j < LIST_TILES; j++) {
        s[j] = j < tiles ? s[j] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    }
    // The first tiles land as f16; the codes of as many after them wait in registers.
    typename S::Values first[HELD], next[HELD];
#pragma unroll
    for (int j = 0; j < HELD; j++) {
        first[j] = a.codes(compressed, own, row_of[j], in(j), from);
        a.copy(j, keys, first[j], in(j), from);
        Arch::copies_grouped();
    }
#pragma unroll
    for (int j = 0; j < HELD; j++) {
        next[j] = a.codes(compressed, own, row_of[HELD + j], in(HELD + j), from);
    }
#pragma unroll
    for (int j = 0; j < S::ENTRIES / 128; j++) {
        a.listed[128 * j + a.tid] = entries[j];
    }
    a.maxima(s);
#pragma unroll
    for (int j = 0; j < HELD; j++) {
        a.store(j, first[j]);
    }
    __syncthreads();
    float sum[2], acc[4][4] = {};
    a.softmax(s, tiles, mx, sum);
    Arch::template copies_pending<HELD - 1>();
    __syncthreads();
    // Each pass: the sums of tile j, then tile j + HELD into its place.
#pragma unroll 1
    for (int base = 0; base < tiles; base += HELD) {
#pragma unroll
        for (int i = 0; i < HELD; i++) {
            const int j = base + i, later = j + 2 * HELD;
            if (j < tiles) {
                a.add_values(j, acc);
                __syncthreads();
                a.store(j + HELD, next[i]);
                a.copy(j + HELD, keys, next[i], in(j + HELD), from);
                const unsigned row = later < LIST_TILES ? a.listed[later * T + a.row] : 0u;
                next[i] = a.codes(compressed, own, row, in(later), from);
                Arch::copies_grouped();
                Arch::template copies_pending<HELD - 1>();
                __syncthreads();
            }
        }
    }
    __syncthreads();
    if (a.tq == 0) {
        a.red[16 * a.warp + a.g] = sum[0];
        a.red[16 * a.warp + a.g + 8] = sum[1];
    }
    __syncthreads();
    const float* cs = rotations + static_cast<size_t>(t) * rope;
    const auto largest = [](const float(&o)[4][2]) {
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            amax = fmaxf(amax, fabsf(o[k / 2][k % 2]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        return fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    };
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int head = a.g + 8 * r, dims = from + 32 * a.warp;
        const float f = 1.f / ((a.red[head] + a.red[16 + head]) + (a.red[32 + head] + a.red[48 + head]));
        float o[4][2];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int d = dims + 8 * j + 2 * a.tq, off = D - rope;
            const float v0 = acc[j][2 * r] * f, v1 = acc[j][2 * r + 1] * f;
            const float2 by = d >= off ? *reinterpret_cast<const float2*>(cs + d - off) : make_float2(1.f, 0.f);
            o[j][0] = v0 * by.x + v1 * by.y;
            o[j][1] = v1 * by.x - v0 * by.y;
        }
        if (round) {
            const float scale = pow2_ceil(fmaxf(largest(o), 1e-4f) * (1.0f / FP8_MAX));
            Arch::E4m3::round_eight(o, scale, pow2_inverse(scale));
        }
        if (rows == nullptr) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                out.put_pair(t, h0 + head, D, dims + 8 * j + 2 * a.tq, o[j][0], o[j][1]);
            }
        } else {
            // The group of 32 values as round_group rounds it, eight of them a lane.
            const size_t at = (static_cast<size_t>(t) * heads + h0 + head) * D + dims;
            uint8_t* row = rows + at / cols * int8_row_bytes(cols);
            const int first = static_cast<int>(at % cols);
            const float amax = largest(o), scale = amax / 127.0f;
            float levels = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int one = amax == 0.0f ? 0 : __float2int_rn(o[j][0] / scale);
                const int two = amax == 0.0f ? 0 : __float2int_rn(o[j][1] / scale);
                levels += static_cast<float>(one + two);
                *reinterpret_cast<uint16_t*>(row + first + 8 * j + 2 * a.tq) =
                    static_cast<uint16_t>((one & 0xff) | (two & 0xff) << 8);
            }
            levels += __shfl_xor_sync(0xffffffffu, levels, 1);
            levels += __shfl_xor_sync(0xffffffffu, levels, 2);
            if (a.tq == 0) {
                float* scales = reinterpret_cast<float*>(row + cols);
                scales[first / 32] = scale;
                scales[cols / 32 + first / 32] = levels * scale;
            }
        }
    }
}

// A block takes 32 heads, or 16 for launches with a multiprocessor for each of their blocks.
#define ATTEND_TILES(Arch)                                                                                       \
    ATTEND_TILES_OF(Arch, attend_tiles, 32)                                                                      \
    ATTEND_TILES_OF(Arch, attend_tiles_few, 16)                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 1)                                                         \
        attend_scores(float4* scores, const float* queries, const uint16_t* keys, const uint8_t* compressed,     \
                      int own, const unsigned* lists, const int* counts, int stride, const float* rotations,     \
                      int rope, int heads, float scale, int part) {                                              \
        attend_scores_block<Arch>(scores, queries, keys, compressed, own, lists, counts, stride, rotations,      \
                                  rope, heads, scale, part);                                                     \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(128)                                                            \
        attend_sums(const __grid_constant__ HeadGroups out, uint8_t* rows, int cols, const float4* scores,       \
                    const uint16_t* keys, const uint8_t* compressed, int own, const unsigned* lists,             \
                    const int* counts, int stride, const float* sinks, const float* rotations, int rope,         \
                    int heads, int round) {                                                                      \
        attend_sums_block<Arch>(out, rows, cols, scores, keys, compressed, own, lists, counts, stride, sinks,    \
                                rotations, rope, heads, round);                                                  \
    }
#define ATTEND_TILES_OF(Arch, name, HEADS)                                                                       \
    extern "C" __global__ void __launch_bounds__(HEADS * 8, 1)                                                   \
        name(const __grid_constant__ HeadGroups out, const float* queries, const uint16_t* keys,                 \
             const uint8_t* compressed, int own, const unsigned* lists, const int* counts, int stride,           \
             const float* sinks, const float* rotations, int rope, int heads, float scale, int round,            \
             float* parts, int part, int most_parts) {                                                           \
        attend_tiles_block<Arch, HEADS>(out, queries, keys, compressed, own, lists, counts, stride, sinks,       \
                                        rotations, rope, heads, scale, round, parts, part, most_parts);          \
    }

// The kernels of every architecture that convert 8-bit floats, by the conversions of `Arch`.
#define FP8_KERNELS(Arch)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        finish_keys(float* __restrict__ keys, const float* __restrict__ weight,                                  \
                    const float* __restrict__ rotations, uint16_t* __restrict__ halves, int n, int rope,         \
                    float eps) {                                                                                 \
        finish_keys_block<Arch>(keys, weight, rotations, halves, n, rope, eps);                                  \
    }                                                                                                            \
    extern "C" __global__ void fp8_rows(float* x, size_t n) { fp8_rows_block<Arch>(x, n); }                      \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        attend_part(float* parts, const float* queries, const float* ring, const float* chunk,                   \
                    const uint8_t* compressed, int window, int tokens, const unsigned* lists, const int* counts, \
                    int stride, int part, int most_parts, int heads, int head_dim, float scale) {                \
        attend_part_block<Arch>(parts, queries, ring, chunk, compressed, window, tokens, lists, counts, stride,  \
                                part, most_parts, heads, head_dim, scale);                                       \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        attend_merge(const __grid_constant__ HeadGroups out, const float* parts, const int* counts, int part,    \
                     int most_parts, const float* sinks, const float* rotations, int heads, int head_dim,        \
                     int rope, int round, uint8_t* rows, int cols) {                                             \
        attend_merge_block<Arch>(out, parts, counts, part, most_parts, sinks, rotations, heads, head_dim, rope,  \
                                 round, rows, cols);                                                             \
    }                                                                                                            \
    extern "C" __global__ void write_fours(uint8_t* out, const float* x, size_t n, int width) {                  \
        write_fours_block<Arch>(out, x, n, width);                                                               \
    }
