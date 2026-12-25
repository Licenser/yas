// The gated delta net's kernels: a causal convolution, then per value head a matrix by the delta rule.

#include "common.h"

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

// Writes the output of the token before `t`, normed by its squares over the head's warps, times `gate`, and gives it.
inline float delta_write(__global float* out, int t, int value_heads, int width, __local const float* squares,
                         int warps, float eps, float o, float scale, float gate) {
    const float by = rsqrt(sum_of(squares, warps) / width + eps);
    const float value = o * by * scale * gate;
    out[(size_t)(t - 1) * value_heads * width] = value;
    return value;
}

// Rounds the `width` outputs of `head` for token `t`, `written` a barrier before, to their groups of its int8 row.
inline void delta_round(__local const float* written, __global uchar* rows, int t, int head, int value_heads,
                        int width) {
    const int warp = threadIdx_x / 32, lane = threadIdx_x % 32, cols = value_heads * width;
    if (warp < width / 32) {
        round_group(written[warp * 32 + lane], rows + t * int8_row_bytes(cols), cols, head * (width / 32) + warp,
                    lane);
    }
}

// The channels a head convolves for a token, a query D wide and U keys and values, D and V wide. Floats of what the
// token changes at the head, as delta.rs lays it out: these channels' inputs, the keys, what each column of the matrix
// gains along each key, and the decay.
#define CHANNELS(D, V, U) ((D) + (U) * ((D) + (V)))
#define CHANGE(D, V, U) (CHANNELS(D, V, U) + (U) * ((D) + (V)) + 1)
// The channels a thread convolves, and the lanes of a warp that sum a head's squares.
#define PASSES(D, V, U, GROUPS) ((CHANNELS(D, V, U) + (GROUPS) * (V) - 1) / ((GROUPS) * (V)))
#define LANES_OF(D) ((D) < 32 ? (D) : 32)

// Floats from a value head's matrix to the one of the next row of a row group in the same column, and from the head's
// first to that of `row` and `column`: matrices lie row by row, but those of three updates a token as the scan's warps
// hold them, whose 32 lanes load a line of 8 groups' rows, 4 columns each, at a time.
#define MATRIX_ROW(V, U) ((U) == 3 ? 32 : (V))
#define MATRIX_AT(V, U, row, column)                                                                               \
    ((U) == 3 ? (size_t)((column) / 4 * 512 + (row) % 16 * 32 + (row) / 16 * 4 + (column) % 4)                     \
              : (size_t)(row) * (V) + (column))

// Most tokens whose changes `delta_replay` takes, and by updates a token most of the call before that a scan takes
// before its own.
#define REPLAYED 15
#define SCANNED_BACK(U) ((U) == 1 ? 6 : 0)

// Floats of a token's changes as a block takes a head's matrix through them: the keys by row group, a group's 4 floats
// past the one before's, the columns' gains, then the decay.
#define REPLAY_FLOATS(D, V, U, GROUPS) ((U) * ((GROUPS) * ((D) / (GROUPS) + 4) + (V)) + 1)

// Has a block's GROUPS * V threads stage the changes of `tokens` tokens in `updates`, `change` the head's of the first
// of them and `to_next` the floats to the next's; a barrier goes before `delta_rerun`.
inline void delta_stage(__local float* updates, __global const float* change, size_t to_next, int tokens, int D, int V,
                        int U, int GROUPS) {
    const int ROWS = D / GROUPS, KEY = GROUPS * (ROWS + 4), UPDATE = U * (D + V) + 1;
    for (int i = threadIdx_x; i < tokens * UPDATE; i += GROUPS * V) {
        const int t = i / UPDATE, at = i % UPDATE, r = at % D;
        const int to = at < U * D ? at / D * KEY + r / ROWS * (ROWS + 4) + r % ROWS : U * KEY + at - U * D;
        updates[t * REPLAY_FLOATS(D, V, U, GROUPS) + to] = change[t * to_next + CHANNELS(D, V, U) + at];
    }
}

// Takes a thread's rows `m` of `column` through the changes of `tokens` tokens, the bits `delta_scan` had then.
inline void delta_rerun(float* m, __local const float* updates, int group, int column, int tokens, int D, int V, int U,
                        int GROUPS) {
    const int ROWS = D / GROUPS, KEY = GROUPS * (ROWS + 4);
    for (int t = 0; t < tokens; ++t) {
        __local const float* const update = updates + t * REPLAY_FLOATS(D, V, U, GROUPS);
        const float decay = update[U * KEY + U * V];
        for (int u = 0; u < U; ++u) {
            const float delta = update[U * KEY + u * V + column];
            __local const float* const k = update + u * KEY + group * (ROWS + 4);
            for (int r = 0; r < ROWS; ++r) {
                m[r] = fma(k[r], delta, u == 0 ? m[r] * decay : m[r]);
            }
        }
    }
}

// One sequence's tokens in order at one layer, a block of GROUPS * V threads a value head, layouts as in delta.rs: a
// token's queries, keys, values and output gates in rows of their own widths. A token updates the D x V matrix by each
// of its U keys in turn, decays it before the first and reads it after the last. An output is gated by a sigmoid once
// it is normed or, with GATES_FIRST, by a SiLU before; a net that gates first norms each head by weights of its own.
// Outputs normalize behind the next token's barrier. With `changes`, what each token but the last changes goes there
// and the state after them to `next_history` and `next_state`, else over the one before. With `rows`, a token's outputs
// also go there as an int8 row, where a head is whole groups of 32. With `back`, history and matrix are first taken
// through the `changes` of that many tokens, and where a call of more tokens than one can be taken back, kept so.
#define DELTA_SCAN(NAME, D, V, U, K, GROUPS, GATES_FIRST)                                                          \
    KERNEL_OF(GROUPS * V)                                                                                          \
    void delta_scan_##NAME(__global const float* restrict queries, __global const float* restrict keys_in,         \
                           __global const float* restrict values_in, __global const float* restrict output_gates,  \
                           __global const float* restrict gates, __global const float* restrict conv,              \
                           __global const float* restrict dt, __global const float* restrict a,                    \
                           __global const float* restrict norm, __global float* restrict history,                  \
                           __global float* restrict state, __global float* restrict y, int key_heads,              \
                           int value_heads, int tokens, int query_width, int key_width, int value_width,           \
                           int gate_width, float key_eps, float eps, float least_decay,                            \
                           __global float* restrict next_history, __global float* restrict next_state,             \
                           __global float* restrict changes, __global uchar* restrict rows, int back) {            \
        /* Lanes COLUMNS apart hold rows of the same column, a warp COLUMNS columns. */                            \
        const int ROWS = D / GROUPS, COLUMNS = 32 / GROUPS, WARPS = V * GROUPS / 32, THREADS = GROUPS * V;         \
        const int LANES = LANES_OF(D), PARTS = D / LANES_OF(D);                                                    \
        const int ALL = CHANNELS(D, V, U), KEYED = (1 + U) * D;                                                    \
        /* A row group's queries or keys lie 4 floats past the group before's, so their loads take other banks. */ \
        const int STRIDE = D / GROUPS + 4;                                                                         \
        /* A token's q and ks by row group, vs, squares, gates and output squares, two of each by parity. */       \
        __local float keys[2][1 + U][GROUPS * (D / GROUPS + 4)];                                                   \
        __local float values[2][U][V];                                                                             \
        __local float squares[2][1 + U][D / LANES_OF(D)];                                                          \
        __local float gated[2][U + 1];                                                                             \
        __local float outputs[2][V * GROUPS / 32];                                                                 \
        /* Two tokens' outputs by parity, for the warps that round them. */                                        \
        __local float written[2][V];                                                                               \
        __local float updates[(SCANNED_BACK(U) + 1) * REPLAY_FLOATS(D, V, U, GROUPS)];                           \
        const int head = blockIdx_x, key = head % key_heads, tid = threadIdx_x;                                    \
        const int lane = tid % 32, warp = tid / 32, column = warp * COLUMNS + lane % COLUMNS;                      \
        const int group = lane / COLUMNS;                                                                          \
        /* The thread's channels: of the query, then of the keys, then of the values. */                           \
        __global const float* in[PASSES(D, V, U, GROUPS)];                                                         \
        __global float* held[PASSES(D, V, U, GROUPS)];                                                             \
        __local float* kept[PASSES(D, V, U, GROUPS)];                                                              \
        size_t width[PASSES(D, V, U, GROUPS)];                                                                     \
        int step[PASSES(D, V, U, GROUPS)];                                                                         \
        float x[PASSES(D, V, U, GROUPS)], w[PASSES(D, V, U, GROUPS)][K];                                           \
        float window[PASSES(D, V, U, GROUPS)][K - 1];                                                              \
        for (int n = 0; n < PASSES(D, V, U, GROUPS); ++n) {                                                        \
            const int c = tid + n * THREADS;                                                                       \
            if (c < ALL) {                                                                                         \
                const bool keyed = c < KEYED;                                                                      \
                const int kind = keyed ? c / D : (c - KEYED) / V, at = keyed ? c % D : (c - KEYED) % V;            \
                const int own = keyed ? (kind * key_heads + key) * D + at : (kind * value_heads + head) * V + at;  \
                const size_t channel = keyed ? (size_t)own : (size_t)KEYED * key_heads + own;                      \
                in[n] = !keyed ? values_in + own : kind == 0 ? queries + own : keys_in + (own - key_heads * D);    \
                width[n] = !keyed ? value_width : kind == 0 ? query_width : key_width;                             \
                kept[n] = keyed ? &keys[0][kind][at / ROWS * STRIDE + at % ROWS] : &values[0][kind][at];           \
                step[n] = keyed ? (1 + U) * GROUPS * STRIDE : U * V;                                               \
                held[n] = history + (size_t)head * (K - 1) * ALL + c;                                              \
                x[n] = *in[n];                                                                                     \
                /* A channel's taps, K of 4, in one load. */                                                       \
                const float4 taps = ((__global const float4*)conv)[channel];                                       \
                w[n][0] = taps.x, w[n][1] = taps.y, w[n][2] = taps.z, w[n][3] = taps.w;                            \
                for (int i = 0; i < K - 1; ++i) {                                                                  \
                    window[n][i] = held[n][i * ALL];                                                               \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        /* The threads after the last channel's each work out a beta, the first of them the decay too. */          \
        const int update = tid - ALL % THREADS;                                                                    \
        const bool gates_head = update >= 0 && update < U, decays = update == 0;                                   \
        const int beta_at = update * value_heads + head, decay_at = U * value_heads + head;                        \
        const float bias = decays ? dt[head] : 0.0f, rate = decays ? a[head] : 0.0f;                               \
        __global float* const matrix = state + (size_t)head * D * V + MATRIX_AT(V, U, group * ROWS, column);       \
        float m[D / GROUPS];                                                                                       \
        for (int r = 0; r < ROWS; ++r) {                                                                           \
            m[r] = matrix[r * MATRIX_ROW(V, U)];                                                                   \
        }                                                                                                          \
        if (SCANNED_BACK(U) > 0 && back > 0) {                                                                     \
            __global const float* const change = changes + (size_t)head * CHANGE(D, V, U);                         \
            const size_t to_next = (size_t)value_heads * CHANGE(D, V, U);                                          \
            delta_stage(updates, change, to_next, back, D, V, U, GROUPS);                                          \
            for (int n = 0; n < PASSES(D, V, U, GROUPS); ++n) {                                                    \
                const int c = tid + n * THREADS;                                                                   \
                if (c < ALL) {                                                                                     \
                    float after[K - 1];                                                                            \
                    for (int i = 0; i < K - 1; ++i) {                                                              \
                        const int from = back + i;                                                                 \
                        after[i] = from < K - 1 ? held[n][from * ALL] : change[(from - (K - 1)) * to_next + c];    \
                    }                                                                                              \
                    for (int i = 0; i < K - 1; ++i) {                                                              \
                        window[n][i] = after[i];                                                                   \
                        if (tokens > 1) {                                                                          \
                            held[n][i * ALL] = after[i];                                                           \
                        }                                                                                          \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            syncthreads();                                                                                         \
            delta_rerun(m, updates, group, column, back, D, V, U, GROUPS);                                         \
            if (tokens > 1) {                                                                                      \
                for (int r = 0; r < ROWS; ++r) {                                                                   \
                    matrix[r * MATRIX_ROW(V, U)] = m[r];                                                           \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        const bool writes = group == 0;                                                                            \
        const float scale = writes ? norm[(GATES_FIRST ? head * V : 0) + column] : 0.0f;                           \
        const int gate_at = head * V + column;                                                                     \
        __global float* const out = y + (size_t)head * V + column;                                                 \
        const float query_scale = rsqrt((float)D);                                                                 \
        /* Each token's inputs load while the token before runs; its output waits for the next token's barrier. */ \
        float z = writes ? output_gates[gate_at] : 0.0f;                                                           \
        float b = gates_head ? gates[beta_at] : 0.0f, decay_in = decays ? gates[decay_at] : 0.0f;                  \
        float o_before = 0.0f, z_before = 0.0f;                                                                    \
        for (int t = 0; t < tokens; ++t) {                                                                         \
            const int p = t & 1;                                                                                   \
            const bool next = t + 1 < tokens, keeps = next && changes != 0;                                        \
            __global float* const change = changes + ((size_t)t * value_heads + head) * CHANGE(D, V, U);           \
            const size_t after = t + 1;                                                                            \
            float x_next[PASSES(D, V, U, GROUPS)];                                                                 \
            for (int n = 0; n < PASSES(D, V, U, GROUPS); ++n) {                                                    \
                x_next[n] = tid + n * THREADS < ALL && next ? in[n][after * width[n]] : 0.0f;                      \
            }                                                                                                      \
            const float z_next = writes && next ? output_gates[after * gate_width + gate_at] : 0.0f;               \
            __global const float* const gates_next = gates + after * (U + 1) * value_heads;                        \
            const float b_next = gates_head && next ? gates_next[beta_at] : 0.0f;                                  \
            const float decay_in_next = decays && next ? gates_next[decay_at] : 0.0f;                              \
            for (int n = 0; n < PASSES(D, V, U, GROUPS); ++n) {                                                    \
                const int c = tid + n * THREADS;                                                                   \
                if (c < ALL) {                                                                                     \
                    float sum = w[n][K - 1] * x[n];                                                                \
                    for (int i = 0; i < K - 1; ++i) {                                                              \
                        sum = fma(w[n][i], window[n][i], sum);                                                     \
                    }                                                                                              \
                    for (int i = 0; i + 1 < K - 1; ++i) {                                                          \
                        window[n][i] = window[n][i + 1];                                                           \
                    }                                                                                              \
                    window[n][K - 2] = x[n];                                                                       \
                    const float h = native_divide(sum, 1.0f + native_exp(-sum));                                   \
                    kept[n][p * step[n]] = h;                                                                      \
                    if (keeps) {                                                                                   \
                        change[c] = x[n];                                                                          \
                        if (c >= D && c < KEYED) {                                                                 \
                            change[ALL + c - D] = h;                                                               \
                        }                                                                                          \
                    }                                                                                              \
                    if (c < KEYED) {                                                                               \
                        const float square = lanes_sum(h * h, LANES / 2, 1);                                       \
                        if (c % LANES == 0) {                                                                      \
                            squares[p][c / D][c % D / LANES] = square;                                             \
                        }                                                                                          \
                    }                                                                                              \
                    x[n] = x_next[n];                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            if (gates_head) {                                                                                      \
                gated[p][update] = sigmoid_of(b);                                                                  \
            }                                                                                                      \
            if (decays) {                                                                                          \
                const float into = decay_in + bias;                                                                \
                const float softplus = into > 20.0f ? into : log1p(exp(into));                                     \
                const float decay = exp(fmax(softplus * rate, least_decay));                                       \
                gated[p][U] = decay;                                                                               \
                if (keeps) {                                                                                       \
                    change[CHANGE(D, V, U) - 1] = decay;                                                           \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            if (writes && t > 0) {                                                                                 \
                const float value = delta_write(out, t, value_heads, V, outputs[(t - 1) & 1], WARPS, eps, o_before,\
                                                scale, GATES_FIRST ? 1.0f : sigmoid_of(z_before));                 \
                if (rows != 0) {                                                                                   \
                    written[(t - 1) & 1][column] = value;                                                          \
                }                                                                                                  \
            }                                                                                                      \
            if (rows != 0 && t > 1) {                                                                              \
                delta_round(written[t & 1], rows, t - 2, head, value_heads, V);                                    \
            }                                                                                                      \
            const float by_q = query_scale * rsqrt(sum_of(squares[p][0], PARTS) + key_eps);                        \
            __local const float* const q = &keys[p][0][group * STRIDE];                                            \
            const float decay = gated[p][U];                                                                       \
            float os[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                                \
            for (int u = 0; u < U; ++u) {                                                                          \
                const float by_k = rsqrt(sum_of(squares[p][1 + u], PARTS) + key_eps), beta = gated[p][u];          \
                __local const float* const k = &keys[p][1 + u][group * STRIDE];                                    \
                float reads[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                         \
                for (int c = 0; c < ROWS / 4; ++c) {                                                               \
                    const float4 k4 = vload4(c, k);                                                                \
                    reads[0] = fma(m[4 * c], k4.x, reads[0]);                                                      \
                    reads[1] = fma(m[4 * c + 1], k4.y, reads[1]);                                                  \
                    reads[2] = fma(m[4 * c + 2], k4.z, reads[2]);                                                  \
                    reads[3] = fma(m[4 * c + 3], k4.w, reads[3]);                                                  \
                }                                                                                                  \
                const float undecayed =                                                                            \
                    lanes_sum((reads[0] + reads[1]) + (reads[2] + reads[3]), 16, COLUMNS) * by_k;                  \
                const float read = u == 0 ? undecayed * decay : undecayed;                                         \
                const float delta = (values[p][u][column] - read) * beta * by_k;                                   \
                if (keeps && writes) {                                                                             \
                    change[ALL + U * D + u * V + column] = delta;                                                  \
                }                                                                                                  \
                for (int c = 0; c < ROWS / 4; ++c) {                                                               \
                    const float4 k4 = vload4(c, k);                                                                \
                    m[4 * c] = fma(k4.x, delta, u == 0 ? m[4 * c] * decay : m[4 * c]);                             \
                    m[4 * c + 1] = fma(k4.y, delta, u == 0 ? m[4 * c + 1] * decay : m[4 * c + 1]);                 \
                    m[4 * c + 2] = fma(k4.z, delta, u == 0 ? m[4 * c + 2] * decay : m[4 * c + 2]);                 \
                    m[4 * c + 3] = fma(k4.w, delta, u == 0 ? m[4 * c + 3] * decay : m[4 * c + 3]);                 \
                    if (u == U - 1) {                                                                              \
                        const float4 q4 = vload4(c, q);                                                            \
                        os[0] = fma(m[4 * c], q4.x, os[0]);                                                        \
                        os[1] = fma(m[4 * c + 1], q4.y, os[1]);                                                    \
                        os[2] = fma(m[4 * c + 2], q4.z, os[2]);                                                    \
                        os[3] = fma(m[4 * c + 3], q4.w, os[3]);                                                    \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            const float ungated = lanes_sum((os[0] + os[1]) + (os[2] + os[3]), 16, COLUMNS) * by_q;                \
            const float o = GATES_FIRST ? ungated * native_divide(z, 1.0f + native_exp(-z)) : ungated;             \
            const float o_squares = lanes_sum(o * o, COLUMNS / 2, 1);                                              \
            if (lane == 0) {                                                                                       \
                outputs[p][warp] = o_squares;                                                                      \
            }                                                                                                      \
            o_before = o;                                                                                          \
            z_before = z;                                                                                          \
            z = z_next;                                                                                            \
            b = b_next;                                                                                            \
            decay_in = decay_in_next;                                                                              \
        }                                                                                                          \
        __global float* const matrix_after = changes != 0 ? next_state + (matrix - state) : matrix;                \
        for (int r = 0; r < ROWS; ++r) {                                                                           \
            matrix_after[r * MATRIX_ROW(V, U)] = m[r];                                                             \
        }                                                                                                          \
        for (int n = 0; n < PASSES(D, V, U, GROUPS); ++n) {                                                        \
            if (tid + n * THREADS < ALL) {                                                                         \
                __global float* const held_after = changes != 0 ? next_history + (held[n] - history) : held[n];    \
                for (int i = 0; i < K - 1; ++i) {                                                                  \
                    held_after[i * ALL] = window[n][i];                                                            \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        if (writes) {                                                                                              \
            const float value = delta_write(out, tokens, value_heads, V, outputs[(tokens - 1) & 1], WARPS, eps,    \
                                            o_before, scale, GATES_FIRST ? 1.0f : sigmoid_of(z_before));           \
            if (rows != 0) {                                                                                       \
                written[(tokens - 1) & 1][column] = value;                                                         \
            }                                                                                                      \
        }                                                                                                          \
        if (rows != 0) {                                                                                           \
            if (tokens > 1) {                                                                                      \
                delta_round(written[tokens & 1], rows, tokens - 2, head, value_heads, V);                          \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            delta_round(written[(tokens - 1) & 1], rows, tokens - 1, head, value_heads, V);                        \
        }                                                                                                          \
    }

DELTA_SCAN(16, 16, 16, 1, 4, 4, 0)
DELTA_SCAN(128, 128, 128, 1, 4, 4, 0)
DELTA_SCAN(128_64_3, 128, 64, 3, 4, 8, 1)

// Where `delta_replay` takes a layer's state from and where it goes, as delta.rs lays it out: addresses of floats.
typedef struct {
    ulong history, state, changes, next_history, next_state;
} ReplayedLayer;

// The state of layer `blockIdx_y` of `layers` after the first `tokens` tokens of a call from that before it and the
// tokens' `changes`, the bits `delta_scan` had then; a block of GROUPS * V threads a value head.
#define DELTA_REPLAY(NAME, D, V, U, K, GROUPS)                                                                     \
    KERNEL_OF(GROUPS * V)                                                                                          \
    void delta_replay_##NAME(__global const ReplayedLayer* restrict layers, int value_heads, int tokens) {         \
        const ReplayedLayer layer = layers[blockIdx_y];                                                            \
        __global const float* const history = (__global const float*)layer.history;                                \
        __global const float* const state = (__global const float*)layer.state;                                    \
        __global const float* const changes = (__global const float*)layer.changes;                                \
        __global float* const next_history = (__global float*)layer.next_history;                                  \
        __global float* const next_state = (__global float*)layer.next_state;                                      \
        const int ROWS = D / GROUPS, COLUMNS = 32 / GROUPS, THREADS = GROUPS * V, ALL = CHANNELS(D, V, U);         \
        __local float updates[REPLAYED * REPLAY_FLOATS(D, V, U, GROUPS)];                                          \
        const int head = blockIdx_x, tid = threadIdx_x, lane = tid % 32, group = lane / COLUMNS;                   \
        const int column = tid / 32 * COLUMNS + lane % COLUMNS;                                                    \
        /* The head's part of a token's changes, and the floats from it to the next token's. */                    \
        __global const float* const change = changes + (size_t)head * CHANGE(D, V, U);                             \
        const size_t to_next = (size_t)value_heads * CHANGE(D, V, U);                                              \
        delta_stage(updates, change, to_next, tokens, D, V, U, GROUPS);                                            \
        for (int c = tid; c < ALL; c += THREADS) {                                                                 \
            const size_t held = (size_t)head * (K - 1) * ALL + c;                                                  \
            for (int i = 0; i < K - 1; ++i) {                                                                      \
                const int from = tokens + i;                                                                       \
                next_history[held + i * ALL] =                                                                     \
                    from < K - 1 ? history[held + from * ALL] : change[(from - (K - 1)) * to_next + c];            \
            }                                                                                                      \
        }                                                                                                          \
        const size_t matrix = (size_t)head * D * V + MATRIX_AT(V, U, group * ROWS, column);                        \
        float m[D / GROUPS];                                                                                       \
        for (int r = 0; r < ROWS; ++r) {                                                                           \
            m[r] = state[matrix + r * MATRIX_ROW(V, U)];                                                           \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        delta_rerun(m, updates, group, column, tokens, D, V, U, GROUPS);                                           \
        for (int r = 0; r < ROWS; ++r) {                                                                           \
            next_state[matrix + r * MATRIX_ROW(V, U)] = m[r];                                                      \
        }                                                                                                          \
    }

DELTA_REPLAY(16, 16, 16, 1, 4, 4)
DELTA_REPLAY(128, 128, 128, 1, 4, 4)
DELTA_REPLAY(128_64_3, 128, 64, 3, 4, 8)
