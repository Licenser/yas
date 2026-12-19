// The gated delta net's kernels: a causal convolution, then per value head an S x S matrix by the delta rule.

#include "common.h"

// Groups a head's rows split into: lanes 8 apart hold rows of the same column, a warp 8 columns.
#define ROW_GROUPS 4
#define WARP_COLUMNS (32 / ROW_GROUPS)

// The sum of `value` over the lanes whose numbers differ in the bits from `first` down to `last`, in each of them.
inline float lanes_sum(float value, int first, int last) {
    for (int offset = first; offset >= last; offset /= 2) {
        value += shfl_xor_f(value, offset);
    }
    return value;
}

// The sum of the `n` floats at `at`, 16-byte aligned, read four at a time where `n` allows.
inline float sum_of(__local const float* at, int n) {
    float sum = 0.0f;
    if (n % 4 == 0) {
        for (int i = 0; i < n / 4; ++i) {
            const float4 four = vload4(i, at);
            sum += (four.x + four.y) + (four.z + four.w);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            sum += at[i];
        }
    }
    return sum;
}

inline float sigmoid_of(float x) { return native_divide(1.0f, 1.0f + native_exp(-x)); }

// Writes the output of the token before `t`, normed by its squares over the head's warps and gated by `z`.
inline void delta_write(__global float* out, int t, int value_heads, int s, __local const float* squares, int warps,
                        float eps, float o, float scale, float z) {
    const float by = rsqrt(sum_of(squares, warps) / s + eps);
    out[(size_t)(t - 1) * value_heads * s] = o * by * scale * sigmoid_of(z);
}

// One sequence's tokens in order at one layer, a block of ROW_GROUPS * S threads a value head, layouts as in
// delta.rs: `width` floats from a token's channels in `projected` to the next's, `output_width` between its
// `output_gates`. Outputs normalize behind the next token's barrier; with `steps_history`, each token's state but
// the last's is kept.
#define DELTA_SCAN(S, K)                                                                                           \
    KERNEL void delta_scan_##S(__global const float* restrict projected,                                           \
                               __global const float* restrict output_gates, __global const float* restrict gates,  \
                               __global const float* restrict conv, __global const float* restrict dt,             \
                               __global const float* restrict a, __global const float* restrict norm,              \
                               __global float* restrict history, __global float* restrict state,                   \
                               __global float* restrict y, int key_heads, int value_heads, int tokens, int width,  \
                               int output_width, float eps, __global float* restrict steps_history,                \
                               __global float* restrict steps_state) {                                             \
        const int ROWS = S / ROW_GROUPS, LANES = S < 32 ? S : 32, PARTS = S / (S < 32 ? S : 32);                   \
        const int WARPS = S / WARP_COLUMNS;                                                                        \
        /* A row group's queries or keys lie 4 floats past the group before's, so their loads take other banks. */ \
        const int STRIDE = S / ROW_GROUPS + 4;                                                                     \
        /* A token's q and k by row group, v, squares, gates and output squares, two of each by parity. */         \
        __local float keys[2][2][ROW_GROUPS * (S / ROW_GROUPS + 4)];                                               \
        __local float values[2][S];                                                                                \
        __local float squares[2][2][S / (S < 32 ? S : 32)];                                                        \
        __local float gated[2][2];                                                                                 \
        __local float outputs[2][S / WARP_COLUMNS];                                                                \
        const int head = blockIdx_x, key = head % key_heads, tid = threadIdx_x;                                    \
        const int lane = tid % 32, warp = tid / 32, column = warp * WARP_COLUMNS + lane % WARP_COLUMNS;            \
        const int group = lane / WARP_COLUMNS;                                                                     \
        /* The convolution's channel: query, key or value. */                                                      \
        const int kind = tid / S, at = tid % S;                                                                    \
        const bool convolves = tid < 3 * S, normalized = tid < 2 * S;                                              \
        const int channel = (kind == 0 ? key : kind == 1 ? key_heads + key : 2 * key_heads + head) * S + at;       \
        __local float* const kept = kind < 2 ? &keys[0][kind][(at / ROWS) * STRIDE + at % ROWS] : &values[0][at];  \
        const int parity_step = kind < 2 ? 2 * ROW_GROUPS * STRIDE : S;                                            \
        __global float* const held = history + (size_t)head * (K - 1) * 3 * S + tid;                               \
        float w[K], window[K - 1];                                                                                 \
        for (int i = 0; i < K; ++i) {                                                                              \
            w[i] = convolves ? conv[(size_t)channel * K + i] : 0.0f;                                               \
        }                                                                                                          \
        for (int i = 0; i < K - 1; ++i) {                                                                          \
            window[i] = convolves ? held[i * 3 * S] : 0.0f;                                                        \
        }                                                                                                          \
        const bool gates_head = tid == 3 * S;                                                                      \
        const float bias = gates_head ? dt[head] : 0.0f, rate = gates_head ? a[head] : 0.0f;                       \
        __global float* const matrix = state + (size_t)head * S * S + (size_t)group * ROWS * S + column;           \
        float m[S / ROW_GROUPS];                                                                                   \
        for (int r = 0; r < ROWS; ++r) {                                                                           \
            m[r] = matrix[(size_t)r * S];                                                                          \
        }                                                                                                          \
        const bool writes = group == 0;                                                                            \
        const float scale = writes ? norm[column] : 0.0f;                                                          \
        const int gate_at = head * S + column;                                                                     \
        __global float* const out = y + (size_t)head * S + column;                                                 \
        const float query_scale = rsqrt((float)S);                                                                 \
        /* Each token's inputs load while the token before runs; its output waits for the next token's barrier. */ \
        float x = convolves ? projected[channel] : 0.0f, z = writes ? output_gates[gate_at] : 0.0f;                \
        float b = gates_head ? gates[head] : 0.0f, decay_in = gates_head ? gates[value_heads + head] : 0.0f;       \
        float o_before = 0.0f, z_before = 0.0f;                                                                    \
        for (int t = 0; t < tokens; ++t) {                                                                         \
            const int p = t & 1;                                                                                   \
            const bool next = t + 1 < tokens;                                                                      \
            const size_t after = t + 1;                                                                            \
            const float x_next = convolves && next ? projected[after * width + channel] : 0.0f;                    \
            const float z_next = writes && next ? output_gates[after * output_width + gate_at] : 0.0f;             \
            __global const float* const gates_next = gates + after * 2 * value_heads;                              \
            const float b_next = gates_head && next ? gates_next[head] : 0.0f;                                     \
            const float decay_in_next = gates_head && next ? gates_next[value_heads + head] : 0.0f;                \
            if (convolves) {                                                                                       \
                float sum = w[K - 1] * x;                                                                          \
                for (int i = 0; i < K - 1; ++i) {                                                                  \
                    sum = fma(w[i], window[i], sum);                                                               \
                }                                                                                                  \
                for (int i = 0; i + 1 < K - 1; ++i) {                                                              \
                    window[i] = window[i + 1];                                                                     \
                }                                                                                                  \
                window[K - 2] = x;                                                                                 \
                const float h = native_divide(sum, 1.0f + native_exp(-sum));                                       \
                kept[p * parity_step] = h;                                                                         \
                if (normalized) {                                                                                  \
                    const float square = lanes_sum(h * h, LANES / 2, 1);                                           \
                    if (at % LANES == 0) {                                                                         \
                        squares[p][kind][at / LANES] = square;                                                     \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            if (gates_head) {                                                                                      \
                const float in = decay_in + bias;                                                                  \
                const float softplus = in > 20.0f ? in : log1p(exp(in));                                           \
                gated[p][0] = sigmoid_of(b);                                                                       \
                gated[p][1] = exp(softplus * rate);                                                                \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            if (writes && t > 0) {                                                                                 \
                delta_write(out, t, value_heads, S, outputs[(t - 1) & 1], WARPS, eps, o_before, scale, z_before);  \
            }                                                                                                      \
            const float by_q = query_scale * rsqrt(sum_of(squares[p][0], PARTS) + eps);                            \
            const float by_k = rsqrt(sum_of(squares[p][1], PARTS) + eps);                                          \
            const float beta = gated[p][0], decay = gated[p][1];                                                   \
            __local const float* const q = &keys[p][0][group * STRIDE];                                            \
            __local const float* const k = &keys[p][1][group * STRIDE];                                            \
            float reads[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                             \
            for (int c = 0; c < ROWS / 4; ++c) {                                                                   \
                const float4 k4 = vload4(c, k);                                                                    \
                reads[0] = fma(m[4 * c], k4.x, reads[0]);                                                          \
                reads[1] = fma(m[4 * c + 1], k4.y, reads[1]);                                                      \
                reads[2] = fma(m[4 * c + 2], k4.z, reads[2]);                                                      \
                reads[3] = fma(m[4 * c + 3], k4.w, reads[3]);                                                      \
            }                                                                                                      \
            const float read =                                                                                     \
                lanes_sum((reads[0] + reads[1]) + (reads[2] + reads[3]), 16, WARP_COLUMNS) * by_k * decay;         \
            const float delta = (values[p][column] - read) * beta * by_k;                                          \
            float os[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                                \
            for (int c = 0; c < ROWS / 4; ++c) {                                                                   \
                const float4 k4 = vload4(c, k), q4 = vload4(c, q);                                                 \
                m[4 * c] = fma(k4.x, delta, m[4 * c] * decay);                                                     \
                m[4 * c + 1] = fma(k4.y, delta, m[4 * c + 1] * decay);                                             \
                m[4 * c + 2] = fma(k4.z, delta, m[4 * c + 2] * decay);                                             \
                m[4 * c + 3] = fma(k4.w, delta, m[4 * c + 3] * decay);                                             \
                os[0] = fma(m[4 * c], q4.x, os[0]);                                                                \
                os[1] = fma(m[4 * c + 1], q4.y, os[1]);                                                            \
                os[2] = fma(m[4 * c + 2], q4.z, os[2]);                                                            \
                os[3] = fma(m[4 * c + 3], q4.w, os[3]);                                                            \
            }                                                                                                      \
            const float o = lanes_sum((os[0] + os[1]) + (os[2] + os[3]), 16, WARP_COLUMNS) * by_q;                 \
            const float o_squares = lanes_sum(o * o, WARP_COLUMNS / 2, 1);                                         \
            if (lane == 0) {                                                                                       \
                outputs[p][warp] = o_squares;                                                                      \
            }                                                                                                      \
            if (steps_history != 0 && next) {                                                                      \
                const size_t history_step = (size_t)t * value_heads * (K - 1) * 3 * S;                             \
                const size_t state_step = (size_t)t * value_heads * S * S;                                         \
                for (int r = 0; r < ROWS; ++r) {                                                                   \
                    (steps_state + state_step + (matrix - state))[(size_t)r * S] = m[r];                           \
                }                                                                                                  \
                if (convolves) {                                                                                   \
                    for (int i = 0; i < K - 1; ++i) {                                                              \
                        (steps_history + history_step + (held - history))[i * 3 * S] = window[i];                  \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            o_before = o;                                                                                          \
            z_before = z;                                                                                          \
            x = x_next;                                                                                            \
            z = z_next;                                                                                            \
            b = b_next;                                                                                            \
            decay_in = decay_in_next;                                                                              \
        }                                                                                                          \
        for (int r = 0; r < ROWS; ++r) {                                                                           \
            matrix[(size_t)r * S] = m[r];                                                                          \
        }                                                                                                          \
        if (convolves) {                                                                                           \
            for (int i = 0; i < K - 1; ++i) {                                                                      \
                held[i * 3 * S] = window[i];                                                                       \
            }                                                                                                      \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        if (writes) {                                                                                              \
            delta_write(out, tokens, value_heads, S, outputs[(tokens - 1) & 1], WARPS, eps, o_before, scale,       \
                        z_before);                                                                                 \
        }                                                                                                          \
    }

DELTA_SCAN(16, 4)
DELTA_SCAN(128, 4)
