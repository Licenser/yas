// The gated delta net of Qwen3-Next, Qwen3.5 and Qwen4: a causal convolution of the query, key and value channels,
// then per value head a matrix of S x S that each token decays, updates by the delta rule and reads with its query.

#pragma once

#include <cstddef>

// Groups a head's rows split into: lanes 8 apart hold rows of the same column, a warp 8 columns.
constexpr int ROW_GROUPS = 4, WARP_COLUMNS = 32 / ROW_GROUPS;

// The sum of `value` over the lanes whose numbers differ in the bits from `FIRST` down to `LAST`, in each of them.
template <int FIRST, int LAST>
__device__ __forceinline__ float lanes_sum(float value) {
#pragma unroll
    for (int offset = FIRST; offset >= LAST; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// The sum of the `N` floats at `at`, 16-byte aligned, read four at a time where `N` allows.
template <int N>
__device__ __forceinline__ float sum_of(const float* at) {
    float sum = 0.0f;
    if constexpr (N % 4 == 0) {
#pragma unroll
        for (int i = 0; i < N / 4; ++i) {
            const float4 four = reinterpret_cast<const float4*>(at)[i];
            sum += (four.x + four.y) + (four.z + four.w);
        }
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            sum += at[i];
        }
    }
    return sum;
}

__device__ __forceinline__ float sigmoid_of(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }

// One sequence's `tokens` tokens in order at one layer, a block of ROW_GROUPS * S threads a value head.
//
// `projected` holds a row a token: the query and key heads, the value heads, then the value heads' output gates;
// `gates` a row a token: each value head's beta, then its decay's input. `conv` holds K taps a channel of the query,
// key and value heads, the token's own last. `history` holds per value head, by tap, the inputs of its query, key and
// value channels, oldest first; `state` per value head its matrix, a row a key dimension; both are updated in place.
// `y` gets a row of the value heads' outputs a token.
//
// A head's first 3 S threads convolve its channels, a channel each, keeping its last K - 1 inputs; thread 3 S works
// its gates. Then thread `t` takes column (t / 32) * 8 + t % 8 of the head's matrix and the S / 4 rows from
// (t / 8 % 4) * S / 4 on. A token's output is normalized once the next token's channels are in, behind the same
// barrier.
template <int S, int K>
__device__ __forceinline__ void delta_scan(const float* __restrict__ projected, const float* __restrict__ gates,
                                           const float* __restrict__ conv, const float* __restrict__ dt,
                                           const float* __restrict__ a, const float* __restrict__ norm,
                                           float* __restrict__ history, float* __restrict__ state,
                                           float* __restrict__ y, int key_heads, int value_heads, int tokens,
                                           float eps) {
    static_assert(S % 16 == 0 && (S < 32 ? 32 % S == 0 : S % 32 == 0), "whole warps of a head");
    constexpr int ROWS = S / ROW_GROUPS, LANES = S < 32 ? S : 32, PARTS = S / LANES, WARPS = S / WARP_COLUMNS;
    // A row group's queries or keys lie 4 floats past the group before's, so that the groups' loads take other banks.
    constexpr int STRIDE = ROWS + 4;
    // A token's convolved queries and keys by row group, its values, the parts of its queries' and keys' squares,
    // its beta and decay, and its output's squares by warp: two of each, a token's parity picking one, so that a
    // token's writes never meet the reads of the token before.
    __shared__ __align__(16) float keys[2][2][ROW_GROUPS * STRIDE];
    __shared__ float values[2][S];
    __shared__ __align__(16) float squares[2][2][PARTS];
    __shared__ float gated[2][2];
    __shared__ __align__(16) float outputs[2][WARPS];
    const int head = blockIdx.x, key = head % key_heads, tid = threadIdx.x;
    const int width = (2 * key_heads + 2 * value_heads) * S;
    const int lane = tid % 32, warp = tid / 32, column = warp * WARP_COLUMNS + lane % WARP_COLUMNS,
              group = lane / WARP_COLUMNS;

    // The convolution's channel: query, key or value.
    const int kind = tid / S, at = tid % S;
    const bool convolves = tid < 3 * S, normalized = tid < 2 * S;
    const int channel = (kind == 0 ? key : kind == 1 ? key_heads + key : 2 * key_heads + head) * S + at;
    float* const kept = kind < 2 ? &keys[0][kind][(at / ROWS) * STRIDE + at % ROWS] : &values[0][at];
    const int parity_step = kind < 2 ? 2 * ROW_GROUPS * STRIDE : S;
    float* const held = history + static_cast<size_t>(head) * (K - 1) * 3 * S + tid;
    float w[K] = {}, window[K - 1] = {};
    if (convolves) {
#pragma unroll
        for (int i = 0; i < K; ++i) {
            w[i] = conv[static_cast<size_t>(channel) * K + i];
        }
#pragma unroll
        for (int i = 0; i < K - 1; ++i) {
            window[i] = held[i * 3 * S];
        }
    }
    const bool gates_head = tid == 3 * S;
    const float bias = gates_head ? dt[head] : 0.0f, rate = gates_head ? a[head] : 0.0f;

    float* const matrix =
        state + static_cast<size_t>(head) * S * S + static_cast<size_t>(group) * ROWS * S + column;
    float m[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        m[r] = matrix[static_cast<size_t>(r) * S];
    }
    const bool writes = group == 0;
    const float scale = writes ? norm[column] : 0.0f;
    const int gate_at = (2 * key_heads + value_heads + head) * S + column;
    float* const out = y + static_cast<size_t>(head) * S + column;
    const float query_scale = rsqrtf(static_cast<float>(S));

    // Each token's inputs load while the token before runs; its output waits for the next token's barrier.
    float x = convolves ? projected[channel] : 0.0f, z = writes ? projected[gate_at] : 0.0f;
    float b = gates_head ? gates[head] : 0.0f, decay_in = gates_head ? gates[value_heads + head] : 0.0f;
    float o_before = 0.0f, z_before = 0.0f;
    const auto write_before = [&](int t) {
        const float by = rsqrtf(sum_of<WARPS>(outputs[(t - 1) & 1]) / S + eps);
        out[static_cast<size_t>(t - 1) * value_heads * S] = o_before * by * scale * sigmoid_of(z_before);
    };
    for (int t = 0; t < tokens; ++t) {
        const int p = t & 1;
        const bool next = t + 1 < tokens;
        const float* const row = projected + static_cast<size_t>(t + 1) * width;
        const float x_next = convolves && next ? row[channel] : 0.0f;
        const float z_next = writes && next ? row[gate_at] : 0.0f;
        const float* const gates_next = gates + static_cast<size_t>(t + 1) * 2 * value_heads;
        const float b_next = gates_head && next ? gates_next[head] : 0.0f;
        const float decay_in_next = gates_head && next ? gates_next[value_heads + head] : 0.0f;

        if (convolves) {
            float sum = w[K - 1] * x;
#pragma unroll
            for (int i = 0; i < K - 1; ++i) {
                sum = fmaf(w[i], window[i], sum);
            }
#pragma unroll
            for (int i = 0; i + 1 < K - 1; ++i) {
                window[i] = window[i + 1];
            }
            window[K - 2] = x;
            const float h = __fdividef(sum, 1.0f + __expf(-sum));
            kept[p * parity_step] = h;
            if (normalized) {
                const float square = lanes_sum<LANES / 2, 1>(h * h);
                if (at % LANES == 0) {
                    squares[p][kind][at / LANES] = square;
                }
            }
        }
        if (gates_head) {
            const float in = decay_in + bias;
            const float softplus = in > 20.0f ? in : log1pf(expf(in));
            gated[p][0] = sigmoid_of(b);
            gated[p][1] = expf(softplus * rate);
        }
        __syncthreads();

        if (writes && t > 0) {
            write_before(t);
        }
        const float by_q = query_scale * rsqrtf(sum_of<PARTS>(squares[p][0]) + eps);
        const float by_k = rsqrtf(sum_of<PARTS>(squares[p][1]) + eps);
        const float beta = gated[p][0], decay = gated[p][1];
        const float4* const q = reinterpret_cast<const float4*>(&keys[p][0][group * STRIDE]);
        const float4* const k = reinterpret_cast<const float4*>(&keys[p][1][group * STRIDE]);
        float reads[4] = {};
#pragma unroll
        for (int c = 0; c < ROWS / 4; ++c) {
            const float4 k4 = k[c];
            reads[0] = fmaf(m[4 * c], k4.x, reads[0]);
            reads[1] = fmaf(m[4 * c + 1], k4.y, reads[1]);
            reads[2] = fmaf(m[4 * c + 2], k4.z, reads[2]);
            reads[3] = fmaf(m[4 * c + 3], k4.w, reads[3]);
        }
        const float read = lanes_sum<16, WARP_COLUMNS>((reads[0] + reads[1]) + (reads[2] + reads[3])) * by_k * decay;
        const float delta = (values[p][column] - read) * beta * by_k;
        float os[4] = {};
#pragma unroll
        for (int c = 0; c < ROWS / 4; ++c) {
            const float4 k4 = k[c], q4 = q[c];
            m[4 * c] = fmaf(k4.x, delta, m[4 * c] * decay);
            m[4 * c + 1] = fmaf(k4.y, delta, m[4 * c + 1] * decay);
            m[4 * c + 2] = fmaf(k4.z, delta, m[4 * c + 2] * decay);
            m[4 * c + 3] = fmaf(k4.w, delta, m[4 * c + 3] * decay);
            os[0] = fmaf(m[4 * c], q4.x, os[0]);
            os[1] = fmaf(m[4 * c + 1], q4.y, os[1]);
            os[2] = fmaf(m[4 * c + 2], q4.z, os[2]);
            os[3] = fmaf(m[4 * c + 3], q4.w, os[3]);
        }
        const float o = lanes_sum<16, WARP_COLUMNS>((os[0] + os[1]) + (os[2] + os[3])) * by_q;
        const float o_squares = lanes_sum<WARP_COLUMNS / 2, 1>(o * o);
        if (lane == 0) {
            outputs[p][warp] = o_squares;
        }
        o_before = o;
        z_before = z;
        x = x_next;
        z = z_next;
        b = b_next;
        decay_in = decay_in_next;
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        matrix[static_cast<size_t>(r) * S] = m[r];
    }
    if (convolves) {
#pragma unroll
        for (int i = 0; i < K - 1; ++i) {
            held[i * 3 * S] = window[i];
        }
    }
    __syncthreads();
    if (writes) {
        write_before(tokens);
    }
}

#define DELTA_SCAN(S, K)                                                                                             \
    extern "C" __global__ void __launch_bounds__(ROW_GROUPS * S)                                                     \
        delta_scan_##S(const float* __restrict__ projected, const float* __restrict__ gates,                         \
                       const float* __restrict__ conv, const float* __restrict__ dt, const float* __restrict__ a,    \
                       const float* __restrict__ norm, float* __restrict__ history, float* __restrict__ state,       \
                       float* __restrict__ y, int key_heads, int value_heads, int tokens, float eps) {               \
        delta_scan<S, K>(projected, gates, conv, dt, a, norm, history, state, y, key_heads, value_heads, tokens,     \
                         eps);                                                                                       \
    }

DELTA_SCAN(16, 4)
DELTA_SCAN(128, 4)
