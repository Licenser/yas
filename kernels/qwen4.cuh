// Qwen4's own kernels: the reads and writes of its hyper-connected streams, its gated attention over grouped heads,
// the shared expert's gate and its per-layer embedding of hashed n-grams.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "architecture.cuh"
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

// The width of the heads attend_groups takes, the query heads that share a key head, and a block's keys a tile, warps
// and tokens: a warp's 16 rows of the products are 2 tokens of the 8 query heads.
constexpr int GROUP_DIM = 256, GROUP = 8, GROUP_KEYS = 32, GROUP_WARPS = 4, GROUP_TOKENS = 2 * GROUP_WARPS;

// Chunk c of 8 halves of row r of a tile of rows GROUP_DIM wide, swizzled so that 8 rows at one chunk fall in distinct
// banks.
__device__ __forceinline__ int chunk_at(int r, int c) { return r * GROUP_DIM + 8 * (c ^ (r & 7)); }

__device__ __forceinline__ uint32_t pack_halves(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

// Block (8 tokens, key head, split) of 4 warps, the last tokens first: attention on the tensor cores, f16 in, f32 sums.
// Each query head of the key head attends over the rows from `split * part` on up to its token's own, `start + token`,
// scaled by `scale`. Unsplit, the output, gated by the sigmoid of its gate (a head every `gate_stride` floats from
// `gate_offset` on in `gates`), goes to its head of `out`; split, the block leaves each head's running maximum (in
// base 2), sum and output in its slot of `parts` for merge_groups.
template <Architecture Arch>
__device__ __forceinline__ void attend_groups_block(const __half* queries, const __half* keys, const __half* values,
                                                    const float* gates, int gate_stride, int gate_offset, float* out,
                                                    int heads, int kv_heads, int tokens, int start, float scale,
                                                    float* parts, int part) {
    constexpr int D = GROUP_DIM, T = GROUP_KEYS, M = GROUP * GROUP_TOKENS, CHUNKS = D / 8;
    constexpr int THREADS = 32 * GROUP_WARPS;
    extern __shared__ __align__(16) uint16_t group_tiles[];
    uint16_t* qs = group_tiles;  // [M][D] the queries, a row a token's head
    uint16_t* ks = qs + M * D;   // [T][D] a tile of keys
    uint16_t* vs = ks + T * D;   // [T][D] a tile of values
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    // The row and the chunk the lane names for ldmatrix_x4 of a 16 x 16 tile.
    const int r8 = (lane & 7) + 8 * ((lane >> 3) & 1), c8 = lane >> 4;
    const int t0 = (gridDim.x - 1 - blockIdx.x) * GROUP_TOKENS, kv = blockIdx.y;
    const int last = min(t0 + GROUP_TOKENS, tokens) - 1;
    const int begin = blockIdx.z * part, end = min(begin + part, start + last + 1);
    if (begin >= end) {
        return;
    }
#pragma unroll
    for (int k = 0; k < M * CHUNKS / THREADS; k++) {
        const int i = tid + k * THREADS, r = i / CHUNKS, c = i % CHUNKS, t = t0 + r / GROUP;
        const bool in = t < tokens;
        const __half* from = queries + (static_cast<size_t>(in ? t : 0) * heads + kv * GROUP + r % GROUP) * D + 8 * c;
        Arch::copy_16(qs + chunk_at(r, c), from, in ? 16 : 0);
    }
    // Starts to copy the tile of rows from `first` of `rows`, zeros past the block's last.
    const auto load = [&](uint16_t* to, const __half* rows, int first) {
#pragma unroll
        for (int k = 0; k < T * CHUNKS / THREADS; k++) {
            const int i = tid + k * THREADS, r = i / CHUNKS, c = i % CHUNKS, row = first + r;
            const bool in = row < end;
            const __half* from = rows + (static_cast<size_t>(in ? row : 0) * kv_heads + kv) * D + 8 * c;
            Arch::copy_16(to + chunk_at(r, c), from, in ? 16 : 0);
        }
    };
    load(ks, keys, begin);
    Arch::copies_grouped();
    // The lane's two rows of the products: heads g of tokens t0 + 2 * warp and the one after, each seeing the keys up
    // to its own position; a row past the tokens sees those of the last.
    int limit[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        limit[i] = min(start + min(t0 + 2 * warp + i, last), end - 1);
    }
    const float factor = scale * 1.4426950408889634f;
    float o[D / 8][4] = {}, most[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
#pragma unroll 1
    for (int first = begin; first < end; first += T) {
        load(vs, values, first);
        Arch::copies_grouped();
        Arch::template copies_pending<1>();
        __syncthreads();
        float s[T / 8][4] = {};
#pragma unroll
        for (int kk = 0; kk < D / 32; kk++) {
            uint32_t a0[4], a1[4];
            Arch::ldmatrix_x4(a0, qs + chunk_at(16 * warp + r8, 4 * kk + c8));
            Arch::ldmatrix_x4(a1, qs + chunk_at(16 * warp + r8, 4 * kk + 2 + c8));
#pragma unroll
            for (int n = 0; n < T / 8; n++) {
                uint32_t b[4];
                Arch::ldmatrix_x4(b, ks + chunk_at(8 * n + (lane & 7), 4 * kk + (lane >> 3)));
                Arch::mma_f16(s[n], a0, b[0], b[1]);
                Arch::mma_f16(s[n], a1, b[2], b[3]);
            }
        }
        __syncthreads();
        if (first + T < end) {
            load(ks, keys, first + T);
        }
        Arch::copies_grouped();
        float top[2] = {most[0], most[1]};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = first + 8 * n + 2 * tq + (e & 1);
                s[n][e] = key <= limit[e >> 1] ? s[n][e] * factor : -INFINITY;
                top[e >> 1] = fmaxf(top[e >> 1], s[n][e]);
            }
        }
        float fade[2], base[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 1));
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 2));
            // A row that has seen no key yet keeps nothing.
            base[i] = top[i] == -INFINITY ? 0.0f : top[i];
            fade[i] = exp2f(most[i] - base[i]);
            most[i] = top[i];
        }
        uint32_t p[T / 16][4];
        float added[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
            float e[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                e[k] = exp2f(s[n][k] - base[k >> 1]);
                added[k >> 1] += e[k];
            }
            p[n / 2][2 * (n % 2)] = pack_halves(e[0], e[1]);
            p[n / 2][2 * (n % 2) + 1] = pack_halves(e[2], e[3]);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] = sum[i] * fade[i] + added[i];
        }
#pragma unroll
        for (int j = 0; j < D / 8; j++) {
            o[j][0] *= fade[0];
            o[j][1] *= fade[0];
            o[j][2] *= fade[1];
            o[j][3] *= fade[1];
        }
        Arch::template copies_pending<1>();
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < T / 16; kk++) {
#pragma unroll
            for (int j = 0; j < D / 8; j += 2) {
                uint32_t v[4];
                Arch::ldmatrix_x4_trans(v, vs + chunk_at(16 * kk + r8, j + c8));
                Arch::mma_f16(o[j], p[kk], v[0], v[1]);
                Arch::mma_f16(o[j + 1], p[kk], v[2], v[3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
        const int t = t0 + 2 * warp + i, head = kv * GROUP + g;
        if (t >= tokens) {
            continue;
        }
        if (parts == nullptr) {
            const float inverse = 1.0f / sum[i];
            const float* gate = gates + static_cast<size_t>(t) * heads * gate_stride + head * gate_stride + gate_offset;
            float* to = out + (static_cast<size_t>(t) * heads + head) * D;
#pragma unroll
            for (int j = 0; j < D / 8; j++) {
                const int d = 8 * j + 2 * tq;
                const float2 gd = *reinterpret_cast<const float2*>(gate + d);
                *reinterpret_cast<float2*>(to + d) =
                    make_float2(o[j][2 * i] * inverse * sigmoid(gd.x), o[j][2 * i + 1] * inverse * sigmoid(gd.y));
            }
        } else {
            float* slot = parts + ((static_cast<size_t>(t) * heads + head) * gridDim.z + blockIdx.z) * (D + 2);
            if (tq == 0) {
                slot[0] = most[i];
                slot[1] = sum[i];
            }
#pragma unroll
            for (int j = 0; j < D / 8; j++) {
                *reinterpret_cast<float2*>(slot + 2 + 8 * j + 2 * tq) = make_float2(o[j][2 * i], o[j][2 * i + 1]);
            }
        }
    }
}

#define ATTEND_GROUPS(Arch)                                                                                       \
    extern "C" __global__ void __launch_bounds__(32 * GROUP_WARPS, 1)                                             \
        attend_groups(const __half* queries, const __half* keys, const __half* values, const float* gates,        \
                      int gate_stride, int gate_offset, float* out, int heads, int kv_heads, int tokens, int start, \
                      float scale, float* parts, int part) {                                                      \
        attend_groups_block<Arch>(queries, keys, values, gates, gate_stride, gate_offset, out, heads, kv_heads,  \
                                  tokens, start, scale, parts, part);                                             \
    }

// Block (token, head), a thread a dim: merges the parts attend_groups left of the head, `splits` slots of up to `part`
// rows each, over the rows up to the token's own, `start + token`; the output, gated as attend_groups gates it, goes
// to its head of `out`.
extern "C" __global__ void merge_groups(const float* __restrict__ parts, const float* __restrict__ gates,
                                        int gate_stride, int gate_offset, float* __restrict__ out, int heads,
                                        int splits, int part, int start) {
    constexpr int SLOT = GROUP_DIM + 2;
    const int token = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int used = (start + token + part) / part;
    const float* slot = parts + (static_cast<size_t>(token) * heads + head) * splits * SLOT;
    float top = -INFINITY;
    for (int z = 0; z < used; z++) {
        top = fmaxf(top, slot[z * SLOT]);
    }
    float total = 0.0f, sum = 0.0f;
    for (int z = 0; z < used; z++) {
        const float weight = exp2f(slot[z * SLOT] - top);
        total += weight * slot[z * SLOT + 1];
        sum += weight * slot[z * SLOT + 2 + d];
    }
    const float gate = gates[static_cast<size_t>(token) * heads * gate_stride + head * gate_stride + gate_offset + d];
    out[(static_cast<size_t>(token) * heads + head) * GROUP_DIM + d] = sum / total * sigmoid(gate);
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
