// Qwen4's own kernels: the reads and writes of its hyper-connected streams, its gated attention over grouped heads,
// the shared expert's gate and its per-layer embedding of hashed n-grams.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "reduce.cuh"

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// Block (row): scales row blockIdx.x of `x`, `n` floats, to a root mean square of one, then by the `n` floats of
// `weight` from (row % groups) * n on, into `out`; a token's streams are `groups` rows of one weight.
extern "C" __global__ void group_norm(const float* __restrict__ x, const float* __restrict__ weight,
                                      float* __restrict__ out, int n, int groups, float eps) {
    const size_t row = blockIdx.x;
    const float* from = x + row * n;
    const float* scale = weight + (row % groups) * n;
    float squares = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        squares += from[j] * from[j];
    }
    const float factor = rsqrtf(block_sum(squares) / n + eps);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        out[row * n + j] = from[j] * factor * scale[j];
    }
}

// The bottleneck of a hyper-connection read: for each of `tokens` rows of `projected`, `stride` floats each, silu of
// its first `rank` values over `copies`, into a row of `rank` in `low`. A thread a value.
extern "C" __global__ void hyper_low(const float* __restrict__ projected, float* __restrict__ low, int rank,
                                     int stride, int copies, int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(tokens) * rank) {
        low[i] = silu(projected[i / rank * stride + i % rank] / copies);
    }
}

// The read of a hyper-connection: each of a token's `dim` values is the mean over its `copies` streams of the normed
// stream `normed` gated by the sigmoid of `gates`. A thread a value.
extern "C" __global__ void hyper_mix(const float* __restrict__ normed, const float* __restrict__ gates,
                                     float* __restrict__ mixed, int dim, int copies, int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(tokens) * dim) {
        const size_t token = i / dim, j = i % dim;
        float sum = 0.0f;
        for (int c = 0; c < copies; ++c) {
            const size_t at = (token * copies + c) * dim + j;
            sum += normed[at] * sigmoid(gates[at]);
        }
        mixed[i] = sum / copies;
    }
}

// The write of a hyper-connection: adds a block's output `out`, `dim` a token, to each of the token's `copies`
// streams, weighted by 2 sigmoid of the stream's injection over `copies`; the injections are the `copies` values from
// `rank` on in each row of `projected`, `stride` floats a row. A thread a value of a stream.
extern "C" __global__ void hyper_write(float* __restrict__ streams, const float* __restrict__ out,
                                       const float* __restrict__ projected, int dim, int copies, int stride, int rank,
                                       int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(tokens) * copies * dim) {
        const size_t token = i / (static_cast<size_t>(copies) * dim);
        const int copy = static_cast<int>(i / dim % copies);
        const float weight = 2.0f * sigmoid(projected[token * stride + rank + copy] / copies);
        streams[i] += out[token * dim + i % dim] * weight;
    }
}

// Block (token), a warp a head: copies each of the token's `heads` heads of `head_dim` values from `from`, a head
// every `from_stride` floats from `from_offset` on and a token every `from_heads` of those, as f16 into `to` from row
// `first_row + token` on, scaled to a root mean square of one and by `weight` unless it is null, its first
// `rope_dim` values turned by its position `start + token` as halves `rope_dim / 2` apart.
extern "C" __global__ void prepare_heads(const float* __restrict__ from, int from_stride, int from_offset,
                                         int from_heads, const float* __restrict__ weight, __half* __restrict__ to,
                                         int heads, int head_dim, int rope_dim, float base, int first_row, int start,
                                         float eps) {
    const int token = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int each = head_dim / 32;
    const float position = static_cast<float>(start + token);
    for (int head = warp; head < heads; head += blockDim.x / 32) {
        const float* in = from + static_cast<size_t>(token) * from_heads * from_stride + head * from_stride +
                          from_offset;
        __half* out = to + (static_cast<size_t>(first_row + token) * heads + head) * head_dim;
        float scale = 1.0f;
        if (weight != nullptr) {
            float squares = 0.0f;
            for (int k = 0; k < each; ++k) {
                const float v = in[lane + 32 * k];
                squares += v * v;
            }
            scale = rsqrtf(warp_sum(squares) / head_dim + eps);
        }
        auto value = [&](int d) { return in[d] * scale * (weight != nullptr ? weight[d] : 1.0f); };
        const int half = rope_dim / 2;
        for (int d = lane; d < head_dim; d += 32) {
            if (d < rope_dim) {
                const int pair = d % half;
                const float theta = position * powf(base, -2.0f * pair / rope_dim);
                float sin, cos;
                sincosf(theta, &sin, &cos);
                const float a = value(pair), b = value(pair + half);
                out[d] = __float2half_rn(d < half ? a * cos - b * sin : a * sin + b * cos);
            } else {
                out[d] = __float2half_rn(value(d));
            }
        }
    }
}

// The most values of a head a lane holds: heads are at most 32 times this wide.
constexpr int MOST_EACH = 8;

// Block (token, key head), a warp a query head of the group that reads the key head: each query attends over the
// keys and values of rows 0 to `start + token` of `keys` and `values`, scaled by `scale`; its output, gated by the
// sigmoid of its gate, a head every `gate_stride` floats from `gate_offset` on in `gates`, goes to its head of `out`.
extern "C" __global__ void attend_heads(const __half* __restrict__ queries, const __half* __restrict__ keys,
                                        const __half* __restrict__ values, const float* __restrict__ gates,
                                        int gate_stride, int gate_offset, float* __restrict__ out, int heads,
                                        int kv_heads, int head_dim, int start, float scale) {
    const int token = blockIdx.x, kv = blockIdx.y, lane = threadIdx.x % 32;
    const int group = heads / kv_heads, head = kv * group + threadIdx.x / 32;
    const int each = head_dim / 32;
    float q[MOST_EACH], o[MOST_EACH];
    const __half* query = queries + (static_cast<size_t>(token) * heads + head) * head_dim;
#pragma unroll
    for (int k = 0; k < MOST_EACH; ++k) {
        q[k] = k < each ? __half2float(query[lane * each + k]) * scale : 0.0f;
        o[k] = 0.0f;
    }
    float most = -INFINITY, total = 0.0f;
    const int count = start + token + 1;
    for (int row = 0; row < count; ++row) {
        const __half* key = keys + (static_cast<size_t>(row) * kv_heads + kv) * head_dim + lane * each;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < MOST_EACH; ++k) {
            dot += k < each ? q[k] * __half2float(key[k]) : 0.0f;
        }
        dot = warp_sum(dot);
        const float next = fmaxf(most, dot);
        const float fade = expf(most - next), weight = expf(dot - next);
        const __half* value = values + (static_cast<size_t>(row) * kv_heads + kv) * head_dim + lane * each;
#pragma unroll
        for (int k = 0; k < MOST_EACH; ++k) {
            o[k] = k < each ? o[k] * fade + weight * __half2float(value[k]) : 0.0f;
        }
        total = total * fade + weight;
        most = next;
    }
    const float* gate = gates + static_cast<size_t>(token) * heads * gate_stride + head * gate_stride + gate_offset;
    float* to = out + (static_cast<size_t>(token) * heads + head) * head_dim;
#pragma unroll
    for (int k = 0; k < MOST_EACH; ++k) {
        if (k < each) {
            const int d = lane * each + k;
            to[d] = o[k] / total * sigmoid(gate[d]);
        }
    }
}

// Block (token): adds to the token's row of `out` its row of `shared`, `dim` floats, times the sigmoid of the token's
// row of `x` dotted with `weight`.
extern "C" __global__ void add_gated(float* __restrict__ out, const float* __restrict__ shared,
                                     const float* __restrict__ x, const float* __restrict__ weight, int dim) {
    const size_t row = static_cast<size_t>(blockIdx.x) * dim;
    float dot = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        dot += x[row + j] * weight[j];
    }
    const float gate = sigmoid(block_sum(dot));
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        out[row + j] += gate * shared[row + j];
    }
}

// Block (stream, token): the gate of a per-layer embedding on one of a token's `copies` streams, from how far its
// normed key matches the normed stream; writes the stream's gated value, the token's `value` times the gate, into
// `gated`, and that normed by `norm_conv` into `normed`. Each norm is over the stream's `dim` values.
extern "C" __global__ void ple_gate(const float* __restrict__ keys, const float* __restrict__ streams,
                                    const float* __restrict__ values, const float* __restrict__ norm_key,
                                    const float* __restrict__ norm_query, const float* __restrict__ norm_conv,
                                    float* __restrict__ gated, float* __restrict__ normed, int dim, int copies,
                                    float eps) {
    const int copy = blockIdx.x, token = blockIdx.y;
    const size_t row = (static_cast<size_t>(token) * copies + copy) * dim;
    const float* value = values + static_cast<size_t>(token) * dim;
    const float* nk = norm_key + copy * dim;
    const float* nq = norm_query + copy * dim;
    float key_squares = 0.0f, query_squares = 0.0f, value_squares = 0.0f, dot = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float k = keys[row + j], q = streams[row + j], v = value[j];
        key_squares += k * k;
        query_squares += q * q;
        value_squares += v * v;
        dot += k * nk[j] * q * nq[j];
    }
    key_squares = block_sum(key_squares);
    query_squares = block_sum(query_squares);
    value_squares = block_sum(value_squares);
    dot = block_sum(dot);
    const float similarity = dot * rsqrtf(key_squares / dim + eps) * rsqrtf(query_squares / dim + eps) / sqrtf(dim);
    const float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(similarity), 1e-6f)), similarity));
    const float factor = rsqrtf(gate * gate * value_squares / dim + eps);
    const float* nc = norm_conv + copy * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float g = value[j] * gate;
        gated[row + j] = g;
        normed[row + j] = g * factor * nc[j];
    }
}

// A thread a channel of a token: adds to `streams` the token's `gated` value and the silu of the causal convolution
// over its `normed` rows and those before, `dilation` rows apart; `history` holds the `taps - 1` times `dilation`
// rows before the chunk, oldest first, a row of `width` channels each, and `weights` channel c's taps from c * taps on.
extern "C" __global__ void ple_conv(float* __restrict__ streams, const float* __restrict__ gated,
                                    const float* __restrict__ normed, const float* __restrict__ history,
                                    const __half* __restrict__ weights, int width, int taps, int dilation,
                                    int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(tokens) * width) {
        return;
    }
    const int token = static_cast<int>(i / width), channel = static_cast<int>(i % width);
    const int held = (taps - 1) * dilation;
    float sum = 0.0f;
    for (int k = 0; k < taps; ++k) {
        const int row = token - (taps - 1 - k) * dilation;
        const float v = row >= 0 ? normed[static_cast<size_t>(row) * width + channel]
                                 : history[static_cast<size_t>(held + row) * width + channel];
        sum += __half2float(weights[channel * taps + k]) * v;
    }
    streams[i] += gated[i] + silu(sum);
}

// A thread a channel: moves the chunk's last rows of `normed` into `history`, which keeps its last `held` rows.
extern "C" __global__ void ple_history(float* __restrict__ history, const float* __restrict__ normed, int width,
                                       int held, int tokens) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= width) {
        return;
    }
    constexpr int MOST_HELD = 16;
    float rows[MOST_HELD];
#pragma unroll
    for (int r = 0; r < MOST_HELD; ++r) {
        const int from = tokens + r;
        rows[r] = r >= held           ? 0.0f
                  : from < held       ? history[static_cast<size_t>(from) * width + channel]
                                      : normed[static_cast<size_t>(from - held) * width + channel];
    }
#pragma unroll
    for (int r = 0; r < MOST_HELD; ++r) {
        if (r < held) {
            history[static_cast<size_t>(r) * width + channel] = rows[r];
        }
    }
}
