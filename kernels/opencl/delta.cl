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

// Floats of what a token changes at a value head, as delta.rs lays it out: the inputs of its query, key and value
// channels, its key, what each column of the matrix gains along the key, and the decay.
#define CHANGE(S) (5 * (S) + 1)

// One sequence's tokens in order at one layer, a block of ROW_GROUPS * S threads a value head, layouts as in
// delta.rs: `width` floats from a token's channels in `projected` to the next's, `output_width` between its
// `output_gates`. Outputs normalize behind the next token's barrier. With `changes`, what each token but the last
// changes goes there and the state after them to `next_history` and `next_state`, else over the one before.
#define DELTA_SCAN(S, K)                                                                                           \
    KERNEL void delta_scan_##S(__global const float* restrict projected,                                           \
                               __global const float* restrict output_gates, __global const float* restrict gates,  \
                               __global const float* restrict conv, __global const float* restrict dt,             \
                               __global const float* restrict a, __global const float* restrict norm,              \
                               __global float* restrict history, __global float* restrict state,                   \
                               __global float* restrict y, int key_heads, int value_heads, int tokens, int width,  \
                               int output_width, float eps, __global float* restrict next_history,                 \
                               __global float* restrict next_state, __global float* restrict changes) {            \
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
            const bool next = t + 1 < tokens, keeps = next && changes != 0;                                        \
            __global float* const change = changes + ((size_t)t * value_heads + head) * CHANGE(S);                 \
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
                if (keeps) {                                                                                       \
                    change[tid] = x;                                                                               \
                    if (kind == 1) {                                                                               \
                        change[3 * S + at] = h;                                                                    \
                    }                                                                                              \
                }                                                                                                  \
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
                const float decay = exp(softplus * rate);                                                          \
                gated[p][1] = decay;                                                                               \
                if (keeps) {                                                                                       \
                    change[5 * S] = decay;                                                                         \
                }                                                                                                  \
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
            if (keeps && writes) {                                                                                 \
                change[4 * S + column] = delta;                                                                    \
            }                                                                                                      \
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
            o_before = o;                                                                                          \
            z_before = z;                                                                                          \
            x = x_next;                                                                                            \
            z = z_next;                                                                                            \
            b = b_next;                                                                                            \
            decay_in = decay_in_next;                                                                              \
        }                                                                                                          \
        __global float* const matrix_after = changes != 0 ? next_state + (matrix - state) : matrix;                \
        for (int r = 0; r < ROWS; ++r) {                                                                           \
            matrix_after[(size_t)r * S] = m[r];                                                                    \
        }                                                                                                          \
        if (convolves) {                                                                                           \
            __global float* const held_after = changes != 0 ? next_history + (held - history) : held;              \
            for (int i = 0; i < K - 1; ++i) {                                                                      \
                held_after[i * 3 * S] = window[i];                                                                 \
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

// Most tokens whose changes `delta_replay` takes.
#define REPLAYED 15

// The state after the first `tokens` tokens of a call from that before it and the tokens' `changes`, the bits
// `delta_scan` had then; a block of ROW_GROUPS * S threads a value head.
#define DELTA_REPLAY(S, K)                                                                                         \
    KERNEL_OF(ROW_GROUPS * S)                                                                                      \
    void delta_replay_##S(__global const float* restrict history, __global const float* restrict state,            \
                          __global const float* restrict changes, __global float* restrict next_history,           \
                          __global float* restrict next_state, int value_heads, int tokens) {                      \
        /* A token's key by row group, the groups apart as in `delta_scan`, then the gains and the decay. */       \
        const int ROWS = S / ROW_GROUPS, STRIDE = S / ROW_GROUPS + 4, KEY = ROW_GROUPS * (S / ROW_GROUPS + 4);     \
        const int UPDATE = 2 * S + 1;                                                                              \
        __local float updates[REPLAYED][ROW_GROUPS * (S / ROW_GROUPS + 4) + S + 1];                                \
        const int head = blockIdx_x, tid = threadIdx_x, lane = tid % 32, group = lane / WARP_COLUMNS;              \
        const int column = tid / 32 * WARP_COLUMNS + lane % WARP_COLUMNS;                                          \
        /* The head's part of a token's changes, and the floats from it to the next token's. */                    \
        __global const float* const change = changes + (size_t)head * CHANGE(S);                                   \
        const size_t to_next = (size_t)value_heads * CHANGE(S);                                                    \
        for (int i = tid; i < tokens * UPDATE; i += ROW_GROUPS * S) {                                              \
            const int t = i / UPDATE, at = i % UPDATE;                                                             \
            updates[t][at < S ? at / ROWS * STRIDE + at % ROWS : KEY + at - S] = change[t * to_next + 3 * S + at]; \
        }                                                                                                          \
        if (tid < 3 * S) {                                                                                         \
            const size_t held = (size_t)head * (K - 1) * 3 * S + tid;                                              \
            for (int i = 0; i < K - 1; ++i) {                                                                      \
                const int from = tokens + i;                                                                       \
                next_history[held + i * 3 * S] = from < K - 1 ? history[held + from * 3 * S]                       \
                                                              : change[(from - (K - 1)) * to_next + tid];          \
            }                                                                                                      \
        }                                                                                                          \
        const size_t matrix = (size_t)head * S * S + (size_t)group * ROWS * S + column;                            \
        float m[S / ROW_GROUPS];                                                                                   \
        for (int r = 0; r < ROWS; ++r) {                                                                           \
            m[r] = state[matrix + (size_t)r * S];                                                                  \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        for (int t = 0; t < tokens; ++t) {                                                                         \
            const float delta = updates[t][KEY + column], decay = updates[t][KEY + S];                             \
            for (int r = 0; r < ROWS; ++r) {                                                                       \
                m[r] = fma(updates[t][group * STRIDE + r], delta, m[r] * decay);                                   \
            }                                                                                                      \
        }                                                                                                          \
        for (int r = 0; r < ROWS; ++r) {                                                                           \
            next_state[matrix + (size_t)r * S] = m[r];                                                             \
        }                                                                                                          \
    }

DELTA_REPLAY(16, 4)
DELTA_REPLAY(128, 4)
