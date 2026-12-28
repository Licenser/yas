// The kernels only DeepSeek runs: its hyper-connections, rotations and roundings of keys, attention over a
// token's picked keys, and its indexer's blocks of candidates.

#include "common.h"
#include "halves.h"
#include "select.h"

// The copies of a token's residual stream.
#define COPIES 4
// A token's coefficients: COPIES pre, COPIES post, then comb by source copy and target copy.
#define COEFFICIENTS ((2 + COPIES) * COPIES)

// What a hyper-connection adds to its projected values: a scale for pre, post and comb, and a base value for
// each coefficient.
typedef struct {
    float scale[3];
    float base[COEFFICIENTS];
} HyperConstants;

// The sums a part of a token's columns gives before any projection: the squares of its collapse and of its
// streams.
#define PART_SQUARES 2

// The sums a part of a token's columns gives with a projection.
#define PART_SUMS (PART_SQUARES + COEFFICIENTS)

// Most tokens a block of `hyper_post_parts` takes, and the warps of its blocks.
#define PART_RUN 96
#define PART_WARPS 4

// Lanes `half` apart give each other the half of their first 2 `half` values that the other keeps, and add what
// they get to the half they keep.
inline void swap_halves(float* v, int lane, int half_) {
    const bool upper = (lane & half_) != 0;
    for (int k = 0; k < half_; ++k) {
        const float send = upper ? v[k] : v[k + half_];
        const float keep = upper ? v[k + half_] : v[k];
        v[k] = keep + shfl_xor_f(send, half_);
    }
}

// The sum over the warp of value `lane` of each lane's 32, in lane `lane`: each step adds the partial sums
// `warp_sum` adds at that step, so every sum has its bits.
inline float warp_sums(float* v) {
    const int lane = LANE;
    swap_halves(v, lane, 16);
    swap_halves(v, lane, 8);
    swap_halves(v, lane, 4);
    swap_halves(v, lane, 2);
    swap_halves(v, lane, 1);
    return v[0];
}

// For the `run` tokens from token blockIdx.y * run on, up to `tokens`, a column a thread from column blockIdx.x *
// blockDim.x on: adds its sublayer output `f` to its streams `x` as its coefficients `c` give, unless `f` is null;
// writes the streams' collapse by `c`'s pre into `out`, not yet normalized; and writes the part's sums into
// `parts`: the squares of the collapse and of the streams, then, unless `project` is null, the streams' product
// with each of its COEFFICIENTS rows of COPIES * n floats. A token's sums are the same bits whatever run of tokens
// its block takes.
KERNEL void hyper_post_parts(__global const float* restrict f, __global float* restrict x,
                             __global const float* restrict c, __global const float* restrict project,
                             __global float* restrict out, __global float* restrict parts, int n, int tokens,
                             int run) {
    // A token's sums by warp, in one of two halves, so that the warps write a token's sums while others still
    // read the token's before.
    __local float partial[2][PART_WARPS][32];
    __local float ks[PART_RUN][COEFFICIENTS];
    const int begin = blockIdx_y * run, end = min(tokens, begin + run);
    for (int i = threadIdx_x; i < (end - begin) * COEFFICIENTS; i += blockDim_x) {
        ks[i / COEFFICIENTS][i % COEFFICIENTS] = c[(size_t)begin * COEFFICIENTS + i];
    }
    const int j = blockIdx_x * blockDim_x + threadIdx_x;
    const bool on = j < n;
    // The projection's rows go out first, so their reads overlap the streams'; a column past `n` reads column 0
    // and weighs it by its zero streams.
    const int at = on ? j : 0;
    float w[COEFFICIENTS][COPIES];
    for (int i = 0; i < COEFFICIENTS; ++i) {
        for (int s = 0; s < COPIES; ++s) {
            w[i][s] = project != 0 ? project[((size_t)i * COPIES + s) * n + at] : 0.0f;
        }
    }
    // The next token's streams and output load while the block sums this one's.
    float r_next[COPIES] = {0.0f, 0.0f, 0.0f, 0.0f}, f_next = 0.0f;
#define FETCH(token)                                                                                               \
    if (on) {                                                                                                      \
        __global const float* streams = x + (size_t)(token) * COPIES * n;                                          \
        for (int s = 0; s < COPIES; ++s) {                                                                         \
            r_next[s] = streams[s * n + j];                                                                        \
        }                                                                                                          \
        if (f != 0) {                                                                                              \
            f_next = f[(size_t)(token) * n + j];                                                                   \
        }                                                                                                          \
    }
    FETCH(begin)
    barrier(CLK_LOCAL_MEM_FENCE);
    const int warp = threadIdx_x / 32, lane = LANE;
    const int sums = project != 0 ? PART_SUMS : PART_SQUARES;
    for (int token = begin, side = 0; token < end; ++token, side ^= 1) {
        __local const float* k = ks[token - begin];
        __global float* streams = x + (size_t)token * COPIES * n;
        float r[COPIES];
        for (int s = 0; s < COPIES; ++s) {
            r[s] = r_next[s];
        }
        const float out_j = f_next;
        if (token + 1 < end) {
            FETCH(token + 1)
        }
        if (on && f != 0) {
            float mixed[COPIES];
            for (int target = 0; target < COPIES; ++target) {
                mixed[target] = out_j * k[COPIES + target];
                for (int source = 0; source < COPIES; ++source) {
                    mixed[target] += r[source] * k[2 * COPIES + COPIES * source + target];
                }
            }
            for (int s = 0; s < COPIES; ++s) {
                r[s] = mixed[s];
                streams[s * n + j] = r[s];
            }
        }
        float a = 0.0f, squares = 0.0f;
        for (int s = 0; s < COPIES; ++s) {
            a += r[s] * k[s];
            squares += r[s] * r[s];
        }
        if (on) {
            out[(size_t)token * n + j] = a;
        }
        if (project != 0) {
            float v[32];
            v[0] = a * a;
            v[1] = squares;
            for (int i = 0; i < COEFFICIENTS; ++i) {
                float product = 0.0f;
                for (int s = 0; s < COPIES; ++s) {
                    product += w[i][s] * r[s];
                }
                v[PART_SQUARES + i] = product;
            }
            for (int i = PART_SUMS; i < 32; ++i) {
                v[i] = 0.0f;
            }
            partial[side][warp][lane] = warp_sums(v);
        } else {
            const float collapsed = warp_sum(a * a), all = warp_sum(squares);
            if (lane < PART_SQUARES) {
                partial[side][warp][lane] = lane == 0 ? collapsed : all;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Each warp adds up its share of the sums over the warps.
        const int each = (sums + PART_WARPS - 1) / PART_WARPS, i = warp * each + lane;
        if (lane < each && i < sums) {
            float total = 0.0f;
            for (int from = 0; from < PART_WARPS; ++from) {
                total += partial[side][from][i];
            }
            parts[((size_t)token * gridDim_x + blockIdx_x) * sums + i] = total;
        }
    }
#undef FETCH
}

// Parts a thread of `hyper_finish` and `hyper_mix` loads at once.
#define PARTS_AHEAD 8

// Sum `i` of the `count` parts of `stride` sums each, in eight neighbouring lanes, each adding every eighth part;
// the threads past the first `wanted` sums add nothing.
inline float parts_sum(__global const float* parts, int count, int stride, int wanted) {
    const int i = threadIdx_x / 8, eighth = threadIdx_x % 8;
    float total = 0.0f;
    if (i < wanted) {
        // Several parts load at once, then add up in order.
        for (int first = eighth; first < count; first += 8 * PARTS_AHEAD) {
            float ahead[PARTS_AHEAD];
            for (int j = 0; j < PARTS_AHEAD; ++j) {
                const int p = first + 8 * j;
                ahead[j] = p < count ? parts[p * stride + i] : 0.0f;
            }
            for (int j = 0; j < PARTS_AHEAD; ++j) {
                total += ahead[j];
            }
        }
    }
    total += shfl_xor_f(total, 1);
    total += shfl_xor_f(total, 2);
    total += shfl_xor_f(total, 4);
    return total;
}

// For token blockIdx.y, a column a thread from column blockIdx.x * blockDim.x on: normalizes its collapse in `out`
// and scales it by `weight`, from the first of each of the `count` parts of `stride` sums `hyper_post_parts`
// wrote; its int8 row goes to `rows` unless null, `n` a multiple of 32.
KERNEL void hyper_finish(__global const float* parts, int count, int stride, __global float* out,
                         __global const float* weight, float eps, int n, __global uchar* rows) {
    __local float squares;
    const size_t token = blockIdx_y;
    const int column = blockIdx_x * blockDim_x + threadIdx_x;
    // The columns load beside the parts.
    const bool on = column < n;
    const float by = on ? weight[column] : 0.0f, collapse = on ? out[token * n + column] : 0.0f;
    const float total = parts_sum(parts + token * count * stride, count, stride, 1);
    if (threadIdx_x == 0) {
        squares = total;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (on) {
        const float scale = rsqrt(squares / (float)n + eps);
        const float value = by * (collapse * scale);
        out[token * n + column] = value;
        if (rows != 0) {
            round_group(value, rows + token * int8_row_bytes(n), n, column / 32, LANE);
        }
    }
}

// The sum of `v` over lanes `near` and `far` apart, as hyper_mix sums a source's or a target's comb.
inline float pair_sum(float v, int near, int far) {
    v += shfl_xor_f(v, near);
    return v + shfl_xor_f(v, far);
}

// Block (token), 8 threads a sum of a part: turns the projection of the token's streams of `n` columns, in the
// `count` parts `hyper_post_parts` wrote with one, into the token's coefficients in `m`, after scaling it by one
// over the streams' root mean square. Gates for pre and post, and comb made doubly stochastic by Sinkhorn's
// normalizations; lane `target + COPIES * source` of the first warp holds that comb value, and so does the lane 16
// on.
KERNEL void hyper_mix(__global const float* parts, int count, __global float* m, HyperConstants k, float norm_eps,
                      float mix_eps, int iterations, int n) {
    __local float sums[PART_SUMS];
    const size_t token = blockIdx_x;
    const float total = parts_sum(parts + token * count * PART_SUMS, count, PART_SUMS, PART_SUMS);
    if (threadIdx_x < 8 * PART_SUMS && threadIdx_x % 8 == 0) {
        sums[threadIdx_x / 8] = total;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (threadIdx_x >= 32) {
        return;
    }
    const float r = rsqrt(sums[1] / (float)(COPIES * n) + norm_eps);
    __global float* x = m + token * COEFFICIENTS;
    const int j = threadIdx_x % 16;
    const bool lead = threadIdx_x < 16;
    const int at = 2 * COPIES + j;
    float c = sums[PART_SQUARES + at] * r * k.scale[2] + k.base[at];
    if (lead && j < COPIES) {
        x[j] = sigmoid(sums[PART_SQUARES + j] * r * k.scale[0] + k.base[j]) + mix_eps;
    } else if (lead && j < 2 * COPIES) {
        x[j] = 2.0f * sigmoid(sums[PART_SQUARES + j] * r * k.scale[1] + k.base[j]);
    }
    // Lanes 1 and 2 apart share a source, lanes 4 and 8 apart a target.
    float most = fmax(c, shfl_xor_f(c, 1));
    most = fmax(most, shfl_xor_f(most, 2));
    c = exp(c - most);
    c = c / pair_sum(c, 1, 2) + mix_eps;
    for (int round = 0; round < iterations; ++round) {
        if (round > 0) {
            c /= pair_sum(c, 1, 2) + mix_eps;
        }
        c /= pair_sum(c, 4, 8) + mix_eps;
    }
    if (lead) {
        x[at] = c;
    }
}

// The pair `a`, `b` turned by `cos` and `sin`, back when `direction` is -1, as the host turns it.
inline float2 turn(float a, float b, float cos_, float sin_, float direction) {
    sin_ *= direction;
    return (float2)(fsub_rn(fmul_rn(a, cos_), fmul_rn(b, sin_)), fadd_rn(fmul_rn(a, sin_), fmul_rn(b, cos_)));
}

// Turns the last `rope` floats of each head of each row of `x`, `heads` heads of `head_dim` a row, by the row's
// cosines and sines in `rotations`, `rope / 2` pairs of them a row; back when `direction` is -1. A thread a pair.
KERNEL void rope_rows(__global float* x, __global const float* rotations, int rows, int heads, int head_dim, int rope,
                      float direction) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    const int pairs = rope / 2;
    if (i >= (size_t)rows * heads * pairs) {
        return;
    }
    const size_t row = i / ((size_t)heads * pairs);
    const int pair = (int)(i % pairs);
    const size_t head = i / pairs;
    __global float* at = x + head * head_dim + (head_dim - rope) + 2 * pair;
    __global const float* rotation = rotations + (row * pairs + pair) * 2;
    const float2 turned = turn(at[0], at[1], rotation[0], rotation[1], direction);
    at[0] = turned.x;
    at[1] = turned.y;
}

#define FP8_MAX 448.0f

// 2 to the power of the ceiling of the logarithm of a positive normal `x`, read off its bits.
inline float pow2_ceil(float x) {
    const uint bits = as_uint(x);
    const uint up = (bits & 0x7fffffu) != 0 ? 1u : 0u;
    return as_float((((bits >> 23) & 0xffu) + up) << 23);
}

// The e4m3 value nearest `x`, ties to even; magnitudes past 448 saturate. Each case is computed and one picked,
// so that a warp does not diverge.
inline float e4m3(float x) {
    const float magnitude = fabs(x);
    const uint bits = as_uint(magnitude);
    const float normal = as_float((bits + 0x7ffffu + ((bits >> 20) & 1u)) & ~0xfffffu);
    // Below 2^-6 the steps are 2^-9, the spacing of floats from 2^14.
    const float subnormal = fsub_rn(fadd_rn(magnitude, 16384.0f), 16384.0f);
    const float rounded = magnitude >= FP8_MAX ? FP8_MAX : magnitude < 1.0f / 64.0f ? subnormal : normal;
    return copysign(rounded, x);
}

// `value`, one of a block of 32 held one a lane, rounded to e4m3 by the power of two that fits the block's
// largest magnitude under 448.
inline float fp8(float value) {
    const float scale = pow2_ceil(fmax(warp_max(fabs(value)), 1e-4f) * (1.0f / FP8_MAX));
    return e4m3(fmin(fmax(value / scale, -FP8_MAX), FP8_MAX)) * scale;
}

// Keys' floats a thread of `finish_keys` holds.
#define KEYS_HELD 2

// Block (token): finishes the token's key row of `n` floats, at most KEYS_HELD a thread and a multiple of 32, in
// `keys`: normed by `weight` as `norm_rows` does, its last `rope` floats turned by the token's row of `rotations`
// as `rope_rows` does, rounded as `fp8_rows` does; also in f16 into the token's row of `halves`, unless null.
KERNEL void finish_keys(__global float* restrict keys, __global const float* restrict weight,
                        __global const float* restrict rotations, __global ushort* restrict halves, int n, int rope,
                        float eps) {
    __local wide partial[32];
    const int tail = n - rope;
    const size_t token = blockIdx_x;
    __global float* row = keys + token * n;
    __global const float2* turns = (__global const float2*)(rotations + token * rope);
    float value[KEYS_HELD], by[KEYS_HELD];
    float2 rotation[KEYS_HELD];
    for (int k = 0; k < KEYS_HELD; ++k) {
        const int d = threadIdx_x + k * blockDim_x;
        value[k] = d < n ? row[d] : 0.0f;
        by[k] = d < n ? weight[d] : 0.0f;
        rotation[k] = d < n && d >= tail ? turns[(d - tail) / 2] : (float2)(1.0f, 0.0f);
    }
    wide squares = WIDE_ZERO;
    for (int k = 0; k < KEYS_HELD; ++k) {
        // A float's square is exact in the wide sum, so the sum alone rounds.
        squares = wide_add(squares, value[k]);
    }
    const float mean = wide_float(block_sum_wide(squares, partial), n);
    const float scale = 1.0f / sqrt(mean + eps);
    for (int k = 0; k < KEYS_HELD; ++k) {
        const int d = threadIdx_x + k * blockDim_x;
        float key = fmul_rn(by[k], fmul_rn(value[k], scale));
        // A rotated pair sits in neighbouring lanes, its first value in the even one.
        const float partner = shfl_xor_f(key, 1);
        if (d >= tail) {
            const bool first = d % 2 == 0;
            const float2 turned = first ? turn(key, partner, rotation[k].x, rotation[k].y, 1.0f)
                                        : turn(partner, key, rotation[k].x, rotation[k].y, 1.0f);
            key = first ? turned.x : turned.y;
        }
        key = fp8(key);
        if (d < n) {
            row[d] = key;
            if (halves != 0) {
                halves[token * n + d] = f2h(key);
            }
        }
    }
}

// Rounds each block of 32 floats of `x`, `n` in all, to e4m3 as the host does. A warp a block.
KERNEL void fp8_rows(__global float* x, ulong n) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    const float value = i < n ? x[i] : 0.0f;
    const float rounded = fp8(value);
    if (i < n) {
        x[i] = rounded;
    }
}

// Copies `width` floats of each of `rows` rows: from `from_offset` in rows of `from_width` to `to_offset` in rows
// of `to_width`.
KERNEL void copy_columns(__global const float* from, int from_width, int from_offset, __global float* to,
                         int to_width, int to_offset, int width, int rows) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < (size_t)rows * width) {
        const size_t row = i / width, j = i % width;
        to[row * to_width + to_offset + j] = from[row * from_width + from_offset + j];
    }
}

// The bytes of a row of `dim` values in 4 bits: `attention::fours` tells how they lie.
inline size_t fours_bytes(int dim) { return (dim / 2 + dim / 16 + 3) & ~3; }

// The value of an e4m3 `code`.
inline float scale_of(uint code) { return code < 8 ? (float)code / 512.0f : as_float((code << 20) + (120u << 23)); }

// The value of the lowest 4 bits of `code` times `scale`.
inline float four_of(uint code, float scale) {
    // Twice each magnitude, 4 bits each.
    const uint twice = (0xC8643210u >> (4 * (code & 7))) & 15;
    return as_float(as_uint((float)twice * 0.5f * scale) | (code & 8) << 28);
}

// Values 4j .. 4j + 3 of row `row` of the keys a token attends to, numbered across `window` slots of a ring, then
// the chunk's `tokens` rows, then the compressed rows.
inline float4 key_values(__global const float* ring, __global const float* chunk, __global const uchar* compressed,
                         uint window, uint tokens, uint row, int head_dim, int j) {
    if (row < window + tokens) {
        __global const float* from =
            row < window ? ring + (size_t)row * head_dim : chunk + (size_t)(row - window) * head_dim;
        return ((__global const float4*)from)[j];
    }
    __global const uchar* from = compressed + (row - window - tokens) * fours_bytes(head_dim);
    const uint codes = ((__global const ushort*)from)[j];
    const float scale = scale_of(from[head_dim / 2 + j / 4]);
    return (float4)(four_of(codes, scale), four_of(codes >> 4, scale), four_of(codes >> 8, scale),
                    four_of(codes >> 12, scale));
}

// The widest head attention takes, and how many of its rows a block holds at once.
#define MOST_DIMS 512
#define TILE 8

// Floats a part leaves for a head: its running maximum, its total weight at that maximum, and its weighted sum of
// `head_dim` values.
inline size_t part_floats(int head_dim) { return (size_t)head_dim + 2; }

// Block (token, eight heads, part), a warp a head: each head of the token's query in `queries` attends over its
// part of the `counts[token]` key rows its list in `lists` names, `stride` entries a token and `part` rows a part,
// each key also its value. It leaves its running maximum, total weight and weighted sum in `parts`, `most_parts`
// slots a token's head. A lane holds the dims 32 apart from its own.
KERNEL void attend_part(__global float* parts, __global const float* queries, __global const float* ring,
                        __global const float* chunk, __global const uchar* compressed, int window, int tokens,
                        __global const uint* lists, __global const int* counts, int stride, int part, int most_parts,
                        int heads, int head_dim, float scale) {
    __local float4 tile[TILE * MOST_DIMS / 4];
    __local const float* tiled = (__local const float*)tile;
    const int token = blockIdx_x, warp = threadIdx_x / 32, lane = LANE;
    const int begin = blockIdx_z * part, end = min(counts[token], begin + part);
    if (begin >= end) {
        return;
    }
    const int head = blockIdx_y * 8 + warp, per_lane = head_dim / 32;
    const bool active = head < heads;
    __global const uint* list = lists + (size_t)token * stride;
    __global const float* query = queries + ((size_t)token * heads + (active ? head : 0)) * head_dim;
    float q[MOST_DIMS / 32], acc[MOST_DIMS / 32];
    #pragma unroll
    for (int i = 0; i < MOST_DIMS / 32; ++i) {
        q[i] = i < per_lane ? query[lane + 32 * i] : 0.0f;
        acc[i] = 0.0f;
    }
    float most = -INFINITY, total = 0.0f;
    for (int first = begin; first < end; first += TILE) {
        const int here = min(TILE, end - first);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = threadIdx_x; i < here * head_dim / 4; i += blockDim_x) {
            const int k = i / (head_dim / 4), j = i % (head_dim / 4);
            tile[k * (head_dim / 4) + j] =
                key_values(ring, chunk, compressed, window, tokens, list[first + k], head_dim, j);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float scores[TILE];
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float partial = 0.0f;
            #pragma unroll
            for (int i = 0; i < MOST_DIMS / 32; ++i) {
                if (i < per_lane) {
                    partial += q[i] * tiled[k * head_dim + lane + 32 * i];
                }
            }
            scores[k] = warp_sum(partial) * scale;
        }
        float top = most;
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            if (k < here) {
                top = fmax(top, scores[k]);
            }
        }
        const float shrink = exp(most - top);
        total *= shrink;
        #pragma unroll
        for (int i = 0; i < MOST_DIMS / 32; ++i) {
            acc[i] *= shrink;
        }
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            if (k < here) {
                const float weight = exp(scores[k] - top);
                total += weight;
                #pragma unroll
                for (int i = 0; i < MOST_DIMS / 32; ++i) {
                    if (i < per_lane) {
                        acc[i] += weight * tiled[k * head_dim + lane + 32 * i];
                    }
                }
            }
        }
        most = top;
    }
    if (active) {
        __global float* slot =
            parts + (((size_t)token * heads + head) * most_parts + blockIdx_z) * part_floats(head_dim);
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

// Where attend_tiles writes the heads: in groups of `heads`, each group's tokens in rows of their own, of f16
// where `is_half`, else of floats.
typedef struct {
    ulong at[8];
    int heads;
    int is_half;
} HeadGroups;

// Block (token, eight heads, 32 dims), a warp a head: the softmax of the head's sink and its parts in order, turned
// back and, when `round`, rounded to e4m3, into `out` or, given `rows`, into plain int8 rows of `cols` values.
// TODO: load several parts at once, as CUDA's kernel does, and time it on an Arc card.
KERNEL void attend_merge(HeadGroups out, __global const float* parts, __global const int* counts, int part,
                         int most_parts, __global const float* sinks, __global const float* rotations, int heads,
                         int head_dim, int rope, int round_, __global uchar* rows, int cols) {
    const int token = blockIdx_x, warp = threadIdx_x / 32, lane = LANE;
    const int head = blockIdx_y * 8 + warp, d = 32 * blockIdx_z + lane;
    if (head >= heads) {
        return;
    }
    const int used = (counts[token] + part - 1) / part;
    __global const float* slots = parts + ((size_t)token * heads + head) * most_parts * part_floats(head_dim);
    // The largest maximum first, so that every part's weight is known before its sums are read.
    const float sink = sinks[head];
    float top = sink;
    for (int p = lane; p < used; p += 32) {
        top = fmax(top, slots[p * part_floats(head_dim)]);
    }
    top = warp_max(top);
    // The sink starts the softmax: its weight is one at its own score.
    float total = exp(sink - top), acc = 0.0f;
    for (int p = 0; p < used; ++p) {
        __global const float* slot = slots + p * part_floats(head_dim);
        const float take = exp(slot[0] - top);
        total += slot[1] * take;
        acc += slot[2 + d] * take;
    }
    float value = acc / total;
    const int tail = head_dim - rope;
    // A rotated pair sits in neighbouring lanes, its first value in the even one.
    const float partner = shfl_xor_f(value, 1);
    if (d >= tail) {
        __global const float* rotation = rotations + (size_t)token * rope + (d - tail) / 2 * 2;
        const float2 turned = lane % 2 == 0 ? turn(value, partner, rotation[0], rotation[1], -1.0f)
                                            : turn(partner, value, rotation[0], rotation[1], -1.0f);
        value = lane % 2 == 0 ? turned.x : turned.y;
    }
    if (round_) {
        value = fp8(value);
    }
    if (rows == 0) {
        const Written written = {out.at[head / out.heads], out.is_half};
        put(written, ((size_t)token * out.heads + head % out.heads) * head_dim + d, value);
    } else {
        const size_t at = ((size_t)token * heads + head) * head_dim + d;
        round_group(value, rows + at / cols * int8_row_bytes(cols), cols, (int)(at % cols) / 32, lane);
    }
}

// Averages the `copies` streams of each of `tokens` tokens, `dim` floats a stream, in the host's order into the token's
// row of `out`, `stride` floats a token. A thread a column.
// TODO: load the copies together, as the CUDA kernel does, timed on an Arc card.
KERNEL void average_streams(__global const float* streams, __global float* out, int tokens, int copies, int dim,
                            int stride) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= (size_t)tokens * dim) {
        return;
    }
    const size_t t = i / dim, j = i % dim;
    float sum = 0.0f;
    for (int copy = 0; copy < copies; ++copy) {
        sum += streams[(t * copies + copy) * dim + j];
    }
    out[t * stride + j] = sum / (float)copies;
}

// Writes the keys of the chunk's last tokens, up to `slots` of them, to their slots of the ring. A thread a
// float.
KERNEL void store_window(__global float* ring, __global const float* chunk, int start, int tokens, int slots,
                         int head_dim) {
    const int kept = min(tokens, slots), first = tokens - kept;
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < (size_t)kept * head_dim) {
        const int t = first + (int)(i / head_dim), j = (int)(i % head_dim);
        ring[(size_t)((start + t) % slots) * head_dim + j] = chunk[(size_t)t * head_dim + j];
    }
}

#define FP4_MAX 6.0f

// The e2m1 value nearest `x`, ties to even, for magnitudes up to 6.
inline float e2m1(float x) {
    const float magnitude = fabs(x);
    const float step = magnitude < 2.0f ? 0.5f : (magnitude < 4.0f ? 1.0f : 2.0f);
    return copysign(rint(magnitude / step) * step, x);
}

// The largest `value` over each 16 lanes of the warp, in each of them.
inline float half_warp_max(float value) {
    for (int offset = 8; offset > 0; offset /= 2) {
        value = fmax(value, shfl_xor_f(value, offset));
    }
    return value;
}

// Rounds each block of 32 floats of `x`, `n` in all, to e2m1 by a power of two, as `rounding::fp4` does. A thread a
// float.
KERNEL void fp4_rows(__global float* x, ulong n) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    const bool inside = i < n;
    const float value = inside ? x[i] : 0.0f;
    const float scale = pow2_ceil(fmax(warp_max(fabs(value)), FP4_MAX * 1.17549435e-38f) * (1.0f / FP4_MAX));
    if (inside) {
        x[i] = e2m1(fmin(fmax(value / scale, -FP4_MAX), FP4_MAX)) * scale;
    }
}

// Rounds the rows of `x`, `width` floats each and `n` in all, into rows of `out` in 4 bits, as `attention::fours`
// writes them: a scale for each 16 values. A thread a float.
KERNEL void write_fours(__global uchar* out, __global const float* x, ulong n, int width) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    const bool inside = i < n;
    const float value = inside ? x[i] : 0.0f;
    const float scale = e4m3(fmax(half_warp_max(fabs(value)), FP4_MAX / 512.0f) / FP4_MAX);
    const float rounded = e2m1(fmin(fmax(value / scale, -FP4_MAX), FP4_MAX));
    const uint bits = as_uint(rounded), magnitude = bits & 0x7fffffffu;
    // From 1 on the exponent and the first bit of the mantissa count up as the codes do.
    const uint code = fabs(rounded) < 1.0f ? (uint)(2.0f * fabs(rounded)) : (magnitude >> 22) - 252;
    const uint four = code | (bits >> 31) << 3;
    const uint next = shfl_xor_u(four, 1);
    if (!inside) {
        return;
    }
    __global uchar* row = out + i / width * fours_bytes(width);
    const int d = (int)(i % width);
    if (d % 2 == 0) {
        row[d / 2] = (uchar)(four | next << 4);
    }
    if (d % 16 == 0) {
        row[width / 2 + d / 16] =
            (uchar)(scale < 1.0f / 64.0f ? (uint)(512.0f * scale) : (as_uint(scale) >> 20) - (120 << 3));
    }
}

// Pools each group of `ratio` rows of `keys`, `width` floats a row, into a row of `out`, value by value: weighed
// by a softmax of the group's `scores` for that value, as the host pools. A thread a value.
KERNEL void pool_groups(__global const float* keys, __global const float* scores, __global float* out, int width,
                        int groups, int ratio) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= (size_t)groups * width) {
        return;
    }
    const size_t at = i / width * ratio * width + i % width;
    float most = -INFINITY;
    for (int s = 0; s < ratio; ++s) {
        most = fmax(most, scores[at + (size_t)s * width]);
    }
    float total = 0.0f;
    for (int s = 0; s < ratio; ++s) {
        total += exp(scores[at + (size_t)s * width] - most);
    }
    float pooled = 0.0f;
    for (int s = 0; s < ratio; ++s) {
        const size_t slot = at + (size_t)s * width;
        pooled += keys[slot] * (exp(scores[slot] - most) / total);
    }
    out[i] = pooled;
}

// As the shared `index_pick`, among the rows of the token's `candidate_counts[t]` blocks of `block` rows in its
// `keep` slots of `candidates` alone.
#define CANDIDATE_PICK(AHEAD)                                                                                        \
    KERNEL void candidate_pick_##AHEAD(__global const float* scores, int stride, __global const uint* candidates,    \
                                       __global const int* candidate_counts, int keep, int block,                    \
                                       __global uint* picks, __global int* counts, int k, int key_count,             \
                                       int start, int ratio) {                                                       \
        __local struct HighestShared shared;                                                                         \
        const int token = blockIdx_x, visible = seen(start + token, ratio, key_count);                               \
        __global const uint* blocks = candidates + (size_t)token * keep;                                             \
        const int held = candidate_counts[token];                                                                    \
        const int n = held == 0 ? 0 : (held - 1) * block + min(block, visible - (int)blocks[held - 1] * block);      \
        const Place in_blocks = {blocks, block};                                                                     \
        highest(scores + (size_t)token * stride, n, in_blocks, picks + (size_t)token * k, k, AHEAD, &shared);        \
        if (threadIdx_x == 0) {                                                                                      \
            counts[token] = min(n, k);                                                                               \
        }                                                                                                            \
    }

CANDIDATE_PICK(8)
CANDIDATE_PICK(16)
CANDIDATE_PICK(32)
CANDIDATE_PICK(64)

// The highest score of each block of `block` keys a token sees, into its row of `best`. A thread a block.
KERNEL void block_best(__global const float* scores, int stride, __global float* best, int best_stride, int block,
                       int tokens, int key_count, int start, int ratio) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= (size_t)tokens * best_stride) {
        return;
    }
    const int token = (int)(i / best_stride), at = (int)(i % best_stride);
    const int visible = seen(start + token, ratio, key_count);
    const int from = at * block, to = min(visible, from + block);
    if (from >= visible) {
        return;
    }
    float most = -INFINITY;
    for (int key = from; key < to; ++key) {
        most = fmax(most, scores[(size_t)token * stride + key]);
    }
    best[i] = most;
}

// Block t, 256 threads: the blocks a later indexer may pick from for token t, in order, into its `keep` slots of
// `candidates`, and how many into `counts`: every block the token sees when they are at most `keep`, else the
// newest and the `keep - 1` others with the highest best scores, of which a thread loads AHEAD at once.
#define CANDIDATE_BLOCKS(AHEAD)                                                                                      \
    KERNEL void candidate_blocks_##AHEAD(__global const float* best, int best_stride, __global uint* candidates,     \
                                         __global int* counts, int keep, int block, int key_count, int start,        \
                                         int ratio) {                                                                \
        __local struct HighestShared shared;                                                                         \
        const int token = blockIdx_x, blocks = (seen(start + token, ratio, key_count) + block - 1) / block;          \
        __global uint* out = candidates + (size_t)token * keep;                                                      \
        if (blocks <= keep) {                                                                                        \
            for (int i = threadIdx_x; i < blocks; i += blockDim_x) {                                                 \
                out[i] = (uint)i;                                                                                    \
            }                                                                                                        \
        } else {                                                                                                     \
            const Place plain = {0, 1};                                                                              \
            highest(best + (size_t)token * best_stride, blocks - 1, plain, out, keep - 1, AHEAD, &shared);           \
            if (threadIdx_x == 0) {                                                                                  \
                out[keep - 1] = (uint)(blocks - 1);                                                                  \
            }                                                                                                        \
        }                                                                                                            \
        if (threadIdx_x == 0) {                                                                                      \
            counts[token] = min(blocks, keep);                                                                       \
        }                                                                                                            \
    }

CANDIDATE_BLOCKS(8)
CANDIDATE_BLOCKS(16)
CANDIDATE_BLOCKS(32)
CANDIDATE_BLOCKS(64)

// Each of `tokens` tokens' key rows as `attend_part` numbers them, the first token at `start`: its window's
// oldest first, from the ring's `slots` slots or the chunk's keys, then the compressed rows of its picks, `k`
// slots a token; `stride` entries a token, and how many it reads. A thread an entry.
KERNEL void key_lists(__global uint* lists, __global int* counts, __global const uint* picks,
                      __global const int* pick_counts, int k, int tokens, int stride, int start, int window,
                      int slots) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= (size_t)tokens * stride) {
        return;
    }
    const int token = (int)(i / stride), entry = (int)(i % stride);
    const int position = start + token, first = max(position + 1 - window, 0), in_window = position - first + 1;
    const int picked = pick_counts == 0 ? 0 : pick_counts[token];
    if (entry == 0) {
        counts[token] = in_window + picked;
    }
    uint row = 0;
    if (entry < in_window) {
        const int p = first + entry;
        row = (uint)(p >= start ? slots + p - start : p % slots);
    } else if (entry < in_window + picked) {
        row = (uint)(slots + tokens) + picks[(size_t)token * k + entry - in_window];
    }
    lists[i] = row;
}

// Each of `n` floats of `x` as an f16 into `out`. A thread a float.
KERNEL void halves(__global ushort* out, __global const float* x, ulong n) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < n) {
        out[i] = f2h(x[i]);
    }
}
