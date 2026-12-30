// DeepSeek-V4.1's own kernels: the hyper-connections that carry its residual streams, and the Engram. The kernels
// every architecture runs, and the templates of those on the tensor cores, which each architecture's file instantiates.

#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cstdint>

#include "architecture.cuh"
#include "halves.cuh"
#include "int8.cuh"
#include "key_tiles.cuh"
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
    const auto own = [&](auto squares) {
#pragma unroll
        for (int k = 0; k < KEYS_HELD; ++k) {
            squares = add_square(squares, value[k]);
        }
        return squares;
    };
    const float scale = host_factor(own(FloatPair{}), n, eps, [&] { return own(0.0); });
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
        attend_merge_block<Arch>(                                                                                \
            out, parts, [&](int token) { return counts[token]; }, part, most_parts,                              \
            [&](int head) { return sinks[head]; }, rotations, heads, head_dim, rope, round, rows, cols);         \
    }                                                                                                            \
    extern "C" __global__ void write_fours(uint8_t* out, const float* x, size_t n, int width) {                  \
        write_fours_block<Arch>(out, x, n, width);                                                               \
    }
