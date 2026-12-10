// DeepSeek-V4.1's own kernels: the hyper-connections that carry its residual streams, and the Engram.

#include <cstddef>
#include <cuda_fp16.h>
#include <cstdint>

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

// Turns each token's projected values in `m` into its coefficients, in place, after scaling them by
// its `inverse_rms`: gates for pre and post, and comb made doubly stochastic by Sinkhorn's
// normalizations. Sixteen threads a token; thread `target + COPIES * source` holds that comb value.
extern "C" __global__ void hyper_coefficients(float* m, const float* inverse_rms, const HyperConstants k, float eps,
                                              int iterations, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, j = i % 16;
    const size_t token = i / 16;
    const bool on = token < static_cast<size_t>(tokens);
    float* x = m + token * COEFFICIENTS;
    const float r = on ? inverse_rms[token] : 1.0f;
    if (on && j < COPIES) {
        x[j] = sigmoid(x[j] * r * k.scale[0] + k.base[j]) + eps;
    } else if (on && j < 2 * COPIES) {
        x[j] = 2.0f * sigmoid(x[j] * r * k.scale[1] + k.base[j]);
    }
    const int at = 2 * COPIES + j;
    float c = on ? x[at] * r * k.scale[2] + k.base[at] : 0.0f;
    // Lanes 1 and 2 apart share a source, lanes 4 and 8 apart a target.
    auto sum = [](float v, int near, int far) {
        v += __shfl_xor_sync(0xffffffffu, v, near);
        return v + __shfl_xor_sync(0xffffffffu, v, far);
    };
    float most = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
    c = expf(c - most);
    c = c / sum(c, 1, 2) + eps;
    for (int round = 0; round < iterations; ++round) {
        if (round > 0) {
            c /= sum(c, 1, 2) + eps;
        }
        c /= sum(c, 4, 8) + eps;
    }
    if (on) {
        x[at] = c;
    }
}

// For token blockIdx.x: adds its sublayer output `f` to its streams `x` as its coefficients `c`
// give, unless `f` is null; collapses the streams by `c`'s pre into `out`, normed and scaled by
// `weight`; and writes one over the streams' root mean square to `inverse_rms`. `n` floats of
// shared memory.
extern "C" __global__ void hyper_post_collapse(const float* f, float* x, const float* c, const float* weight,
                                               float* out, float* inverse_rms, int n, float eps) {
    extern __shared__ float collapsed[];
    const size_t token = blockIdx.x;
    float k[COEFFICIENTS];
#pragma unroll
    for (int i = 0; i < COEFFICIENTS; ++i) {
        k[i] = c[token * COEFFICIENTS + i];
    }
    float* streams = x + token * COPIES * n;
    float streams_squares = 0.0f, collapsed_squares = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float r[COPIES];
#pragma unroll
        for (int s = 0; s < COPIES; ++s) {
            r[s] = streams[s * n + j];
        }
        if (f != nullptr) {
            const float out_j = f[token * n + j];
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
        float a = 0.0f;
#pragma unroll
        for (int s = 0; s < COPIES; ++s) {
            a += r[s] * k[s];
            streams_squares += r[s] * r[s];
        }
        collapsed[j] = a;
        collapsed_squares += a * a;
    }
    const float collapsed_scale = rsqrtf(block_sum(collapsed_squares) / static_cast<float>(n) + eps);
    const float streams_scale = rsqrtf(block_sum(streams_squares) / static_cast<float>(COPIES * n) + eps);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        out[token * n + j] = weight[j] * (collapsed[j] * collapsed_scale);
    }
    if (threadIdx.x == 0) {
        inverse_rms[token] = streams_scale;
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

// The e4m3 value nearest `x`, ties to even; magnitudes past 448 saturate.
__device__ __forceinline__ float e4m3(float x) {
    const float magnitude = fabsf(x);
    float rounded;
    if (magnitude >= FP8_MAX) {
        rounded = FP8_MAX;
    } else if (magnitude < 1.0f / 64.0f) {
        rounded = rintf(magnitude * 512.0f) / 512.0f;
    } else {
        const unsigned bits = __float_as_uint(magnitude);
        rounded = __uint_as_float((bits + 0x7ffffu + ((bits >> 20) & 1u)) & ~0xfffffu);
    }
    return copysignf(rounded, x);
}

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

// Block (token, eight heads), a warp a head: folds the parts `attend_part` left for each head of
// the token, in order, into a softmax the head's sink starts; the output is turned back by the
// token's rotation and, when `round`, rounded to e4m3, into `out`.
extern "C" __global__ void __launch_bounds__(256)
    attend_merge(float* out, const float* parts, const int* counts, int part, int most_parts, const float* sinks,
                 const float* rotations, int heads, int head_dim, int rope, int round) {
    const int token = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int head = blockIdx.y * 8 + warp, per_lane = head_dim / 32;
    const bool active = head < heads;
    const int used = active ? (counts[token] + part - 1) / part : 0;
    float acc[MOST_DIMS / 32];
#pragma unroll
    for (int i = 0; i < MOST_DIMS / 32; ++i) {
        acc[i] = 0.0f;
    }
    // The sink starts the softmax: its weight is one at the running maximum.
    float most = active ? sinks[head] : 0.0f, total = 1.0f;
    for (int p = 0; p < used; ++p) {
        const float* slot =
            parts + ((static_cast<size_t>(token) * heads + head) * most_parts + p) * part_floats(head_dim);
        const float top = fmaxf(most, slot[0]);
        const float keep = expf(most - top), take = expf(slot[0] - top);
        total = total * keep + slot[1] * take;
#pragma unroll
        for (int i = 0; i < MOST_DIMS / 32; ++i) {
            if (i < per_lane) {
                acc[i] = acc[i] * keep + slot[2 + lane + 32 * i] * take;
            }
        }
        most = top;
    }
    const int tail = head_dim - rope;
    const float* rotation = rotations + static_cast<size_t>(token) * rope;
    float* o = out + (static_cast<size_t>(token) * heads + (active ? head : 0)) * head_dim;
#pragma unroll
    for (int i = 0; i < MOST_DIMS / 32; ++i) {
        if (i < per_lane) {
            const int d = lane + 32 * i;
            float value = acc[i] / total;
            // A rotated pair sits in neighbouring lanes, its first value in the even one.
            const float partner = __shfl_xor_sync(0xffffffffu, value, 1);
            if (d >= tail) {
                const int pair = (d - tail) / 2;
                const float2 turned = lane % 2 == 0
                                          ? turn(value, partner, rotation[2 * pair], rotation[2 * pair + 1], -1.0f)
                                          : turn(partner, value, rotation[2 * pair], rotation[2 * pair + 1], -1.0f);
                value = lane % 2 == 0 ? turned.x : turned.y;
            }
            if (round) {
                value = fp8(value);
            }
            if (active) {
                o[d] = value;
            }
        }
    }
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

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint16_t f2h(float x) { return __half_as_ushort(__float2half_rn(x)); }

// C += A B on the tensor cores: A 16 x 16 f16 by row, B 16 x 8 by column, C f32.
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Starts to copy 16 bytes from global memory to shared, zeros where `in` is false.
__device__ __forceinline__ void cp_async16(void* to, const void* from, bool in) {
    const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(to));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(at), "l"(from), "r"(in ? 16 : 0));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }

// Waits until at most `N` groups of copies are in flight.
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

// The cosines and sines of dims d .. d + 3, two pairs; dims before `off` stay as they are.
__device__ __forceinline__ float4 cos_sin(const float* cs, int off, int d) {
    return d >= off ? *reinterpret_cast<const float4*>(cs + d - off) : make_float4(1.f, 0.f, 1.f, 0.f);
}

// attend_tiles' shared memory (ATTEND_TILES_BYTES) and a thread's place in its block of 8 warps.
struct TileAttention {
    // The dims of a query, and the strides of rows of D, 16 and 16 in shared memory, padded against bank conflicts.
    static constexpr int D = 512, P = D + 8, PS = 24, SS = 18;
    uint16_t* qs;  // [32][P] the queries
    uint16_t* ks;  // [2][16][P] the tile of keys, and the next one
    uint16_t* ps;  // [32][PS] the softmax of the tile
    float* ss;     // [4][32][SS] its scores, a plane for each quarter of the dims
    float* al;     // [32] the factors of the sums so far, at the end one over the sums of the softmax
    int tid, warp, lane;
    int g, tq;  // the lane's row of 8 and pair of columns of 4 in an mma
    int head;   // the first of the two heads whose softmax the half warp has

    __device__ __forceinline__ TileAttention(float* sm) {
        qs = reinterpret_cast<uint16_t*>(sm);
        ks = qs + 32 * P;
        ps = ks + 32 * P;
        ss = reinterpret_cast<float*>(ps + 32 * PS);
        al = ss + 4 * 32 * SS;
        tid = threadIdx.x;
        warp = tid >> 5;
        lane = tid & 31;
        g = lane >> 2;
        tq = lane & 3;
        head = 4 * warp + 2 * (lane >> 4);
    }
    // The queries x times scale, as f16.
    __device__ __forceinline__ void load_queries(const float* x, float scale) {
        const int row = tid >> 3;
#pragma unroll 1
        for (int b = 0; b < 2; b++) {
            float4 v[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                v[i] = *reinterpret_cast<const float4*>(x + row * D + 32 * (8 * b + i) + 4 * (tid & 7));
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float4 a = v[i];
                *reinterpret_cast<ushort4*>(qs + row * P + 32 * (8 * b + i) + 4 * (tid & 7)) =
                    make_ushort4(f2h(a.x * scale), f2h(a.y * scale), f2h(a.z * scale), f2h(a.w * scale));
            }
        }
    }
    // Starts to copy the next 16 keys, the rows of kc that sel lists, of which n are left.
    __device__ __forceinline__ void load_keys(uint16_t* to, const uint16_t* kc, const unsigned* sel, int n) {
        const int j = tid >> 4;
        const bool in = j < n;
        const uint16_t* row = kc + static_cast<size_t>(in ? sel[j] : 0) * D + 8 * (tid & 15);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            cp_async16(to + j * P + 128 * i + 8 * (tid & 15), row + 128 * i, in);
        }
        cp_async_commit();
    }
    // The scores of the keys, Q K^T. A warp has 16 heads and a quarter of the dims.
    __device__ __forceinline__ void score(const uint16_t* keys) {
        const int r0 = (warp & 1) * 16 + g, quarter = warp >> 1;
        float c4[2][4] = {};
        // The dims in one order for both, so that a lane reads 8 neighbours.
        const uint16_t* qa = qs + r0 * P + quarter * 128 + 8 * tq;
        const uint16_t* kb = keys + g * P + quarter * 128 + 8 * tq;
#pragma unroll
        for (int k = 0; k < 128; k += 32) {
            const uint4 a = *reinterpret_cast<const uint4*>(qa + k), b = *reinterpret_cast<const uint4*>(qa + 8 * P + k);
            const uint4 u = *reinterpret_cast<const uint4*>(kb + k), v = *reinterpret_cast<const uint4*>(kb + 8 * P + k);
            mma16816(c4[0], a.x, b.x, a.y, b.y, u.x, u.y);
            mma16816(c4[1], a.x, b.x, a.y, b.y, v.x, v.y);
            mma16816(c4[0], a.z, b.z, a.w, b.w, u.z, u.w);
            mma16816(c4[1], a.z, b.z, a.w, b.w, v.z, v.w);
        }
#pragma unroll
        for (int e = 0; e < 2; e++) {
            float* s = ss + (quarter * 32 + r0) * SS + 8 * e + 2 * tq;
            *reinterpret_cast<float2*>(s) = make_float2(c4[e][0], c4[e][1]);
            *reinterpret_cast<float2*>(s + 8 * SS) = make_float2(c4[e][2], c4[e][3]);
        }
    }
    // The softmax of the scores, of which n are left, with the maximum mx and the sum of those before.
    __device__ __forceinline__ void softmax(int n, float mx[2], float sum[2]) {
        const bool in = (lane & 15) < n;
        float s[2], m[2], p[2], add[2], a[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const float* sr = ss + (head + i) * SS + (lane & 15);
            m[i] = s[i] = in ? (sr[0] + sr[32 * SS]) + (sr[64 * SS] + sr[96 * SS]) : -INFINITY;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], o));
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const float top = fmaxf(mx[i], m[i]);
            a[i] = expf(mx[i] - top);
            add[i] = p[i] = in ? expf(s[i] - top) : 0.f;
            mx[i] = top;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                add[i] += __shfl_xor_sync(0xffffffffu, add[i], o);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] = sum[i] * a[i] + add[i];
            ps[(head + i) * PS + (lane & 15)] = f2h(p[i]);
            if ((lane & 15) == 0) {
                al[head + i] = a[i];
            }
        }
    }
    // acc = acc rescaled + P V. A warp has 64 dims, those of an mma 4 apart.
    __device__ __forceinline__ void add_values(const uint16_t* values, float (&acc)[2][4][2][4]) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float lo = al[16 * h + g], hi = al[16 * h + g + 8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float* o = acc[j >> 2][j & 3][h];
                o[0] *= lo;
                o[1] *= lo;
                o[2] *= hi;
                o[3] *= hi;
            }
        }
        uint2 pa[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            pa[i] = *reinterpret_cast<const uint2*>(ps + (8 * i + g) * PS + 4 * tq);
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            uint2 v[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                v[i] = *reinterpret_cast<const uint2*>(values + (4 * tq + i) * P + 64 * warp + 32 * j + 4 * g);
            }
#pragma unroll
            for (int c = 0; c < 4; c++) {
                auto half = [&](int i) {
                    const uint32_t u = c >> 1 ? v[i].y : v[i].x;
                    return c & 1 ? u >> 16 : u & 0xffffu;
                };
                const uint32_t b0 = half(0) | half(1) << 16, b1 = half(2) | half(3) << 16;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    mma16816(acc[j][c][h], pa[2 * h].x, pa[2 * h + 1].x, pa[2 * h].y, pa[2 * h + 1].y, b0, b1);
                }
            }
        }
    }
    // Stores acc over the sums of the softmax to out, turned back by the cosines and sines cs of the dims from
    // `off`, and when `round` rounded to e4m3 in blocks of 32 dims of a head: the 8 values each of its row's 4 lanes.
    __device__ __forceinline__ void store(float* out, const float* cs, int off, bool round,
                                          const float (&acc)[2][4][2][4]) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float f = al[8 * i + g];
                float o[2][4];
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float4 u = cos_sin(cs, off, 64 * warp + 32 * j + 8 * tq + 4 * e);
                    float v[4];
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        v[c] = acc[j][c][i >> 1][2 * (i & 1) + e] * f;
                    }
                    o[e][0] = v[0] * u.x + v[1] * u.y;
                    o[e][1] = v[1] * u.x - v[0] * u.y;
                    o[e][2] = v[2] * u.z + v[3] * u.w;
                    o[e][3] = v[3] * u.z - v[2] * u.w;
                }
                if (round) {
                    float amax = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        amax = fmaxf(amax, fabsf(o[k / 4][k % 4]));
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    const float scale = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / FP8_MAX));
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        float& value = o[k / 4][k % 4];
                        value = e4m3(fminf(fmaxf(value / scale, -FP8_MAX), FP8_MAX)) * scale;
                    }
                }
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    *reinterpret_cast<float4*>(out + (8 * i + g) * D + 64 * warp + 32 * j + 8 * tq + 4 * e) =
                        make_float4(o[e][0], o[e][1], o[e][2], o[e][3]);
                }
            }
        }
    }
};
#endif

// Block (token, 32 heads) of 8 warps: attention on the tensor cores, f16 in, f32 sums, after temp's ds_attn. Each
// head of the token's roped query in `queries` attends over the f16 rows of `keys` its list names, each key also its
// value, with its sink of `sinks` taking a share; the output is turned back by the token's `rotations` of its last
// `rope` dims and, when `round`, rounded to e4m3, into `out`.
extern "C" __global__ void __launch_bounds__(256, 1)
    attend_tiles(float* out, const float* queries, const uint16_t* keys, const unsigned* lists, const int* counts,
                 int stride, const float* sinks, const float* rotations, int rope, int heads, float scale, int round) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) float sm[];
    TileAttention a(sm);
    const int t = blockIdx.x, h0 = blockIdx.y * 32, n = counts[t];
    const size_t first = (static_cast<size_t>(t) * heads + h0) * TileAttention::D;
    const unsigned* sel = lists + static_cast<size_t>(t) * stride;
    a.load_queries(queries + first, scale);
    float acc[2][4][2][4] = {}, mx[2], sum[2] = {1.f, 1.f};
    // The sink starts the softmax: its weight is one at the running maximum.
#pragma unroll
    for (int i = 0; i < 2; i++) {
        mx[i] = sinks[h0 + a.head + i];
    }
    uint16_t *tile = a.ks, *next = a.ks + 16 * TileAttention::P;
    if (n > 0) {
        a.load_keys(tile, keys, sel, n);
    }
#pragma unroll 1
    for (int j = 0; j < n; j += 16) {
        cp_async_wait<0>();
        __syncthreads();
        // The next keys load meanwhile.
        if (j + 16 < n) {
            a.load_keys(next, keys, sel + j + 16, n - j - 16);
        }
        a.score(tile);
        __syncthreads();
        a.softmax(n - j, mx, sum);
        __syncthreads();
        a.add_values(tile, acc);
        uint16_t* was = tile;
        tile = next;
        next = was;
    }
    __syncthreads();
    if ((a.lane & 15) == 0) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            a.al[a.head + i] = 1.f / sum[i];
        }
    }
    __syncthreads();
    a.store(out + first, rotations + static_cast<size_t>(t) * rope, TileAttention::D - rope, round != 0, acc);
#endif
}
