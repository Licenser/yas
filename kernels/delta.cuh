// The gated delta net's kernels: a causal convolution, then per value head a matrix by the delta rule.

#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

#include "architecture.cuh"
#include "halves.cuh"
#include "int8.cuh"
#include "reduce.cuh"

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

// Where a token's output is gated: by a sigmoid once it is normed, or by a SiLU before; a net that gates first norms
// each head by weights of its own.
enum class Gate { LAST, FIRST };

// The channels a head convolves for a token, a query D wide and U keys and values, D and V wide. Floats of what the
// token changes at the head, as delta.rs lays it out: these channels' inputs, the keys, what each column of the matrix
// gains along each key, and the decay.
template <int D, int V, int U>
constexpr int CHANNELS = D + U * (D + V);
template <int D, int V, int U>
constexpr int CHANGE = CHANNELS<D, V, U> + U * (D + V) + 1;

// A channel a thread convolves: its inputs, `width` floats from a token's to the next's, taps and inputs so far, and
// where its output goes, `step` floats further on for an odd token.
template <int K>
struct Channel {
    const float* in;
    float *held, *kept;
    size_t width;
    int step;
    float x, w[K], window[K - 1];
};

// Floats from a value head's matrix to the one of the next row of a row group in the same column, and from the head's
// first to that of `row` and `column`: matrices lie row by row, but those of three updates a token as the scan's warps
// hold them, whose 32 lanes load a line of 8 groups' rows, 4 columns each, at a time.
template <int V, int U>
constexpr int MATRIX_ROW = U == 3 ? 32 : V;
template <int V, int U>
__device__ __forceinline__ size_t matrix_at(int row, int column) {
    if constexpr (U == 3) {
        return column / 4 * 512 + row % 16 * 32 + row / 16 * 4 + column % 4;
    }
    return static_cast<size_t>(row) * V + column;
}

// Most tokens of the call before that a scan takes a head's matrix through again before its own, by updates a token: as
// many as it does in less time than `delta_replay` ahead of it.
template <int U>
constexpr int SCANNED_BACK = U == 1 ? 6 : 0;

// The changes of a call's first tokens as a block takes a head's matrix through them: each token's keys by row group, a
// group's 4 floats past the one before's so that the groups' loads take other banks, the columns' gains, the decay.
template <int D, int V, int U, int GROUPS>
struct Replay {
    static constexpr int ROWS = D / GROUPS, STRIDE = ROWS + 4, KEY = GROUPS * STRIDE, GAINS = U * KEY;
    static constexpr int FLOATS = GAINS + U * V + 1, UPDATE = U * (D + V) + 1;

    // Has the block's threads stage the changes of `tokens` tokens, `change` the head's of the first of them and
    // `to_next` the floats to the next's; a barrier goes before `run`.
    static __device__ __forceinline__ void stage(float (*updates)[FLOATS], const float* __restrict__ change,
                                                 size_t to_next, int tokens) {
        for (int i = threadIdx.x; i < tokens * UPDATE; i += GROUPS * V) {
            const int t = i / UPDATE, at = i % UPDATE, r = at % D;
            const int to = at < U * D ? at / D * KEY + r / ROWS * STRIDE + r % ROWS : GAINS + at - U * D;
            updates[t][to] = change[t * to_next + CHANNELS<D, V, U> + at];
        }
    }

    // Takes the thread's rows `m` of `column` through the changes of `tokens` tokens, the bits `delta_scan` had then.
    static __device__ __forceinline__ void run(float (&m)[ROWS], const float (*updates)[FLOATS], int group, int column,
                                               int tokens) {
        for (int t = 0; t < tokens; ++t) {
            const float decay = updates[t][GAINS + U * V];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const float delta = updates[t][GAINS + u * V + column];
                const float* const k = &updates[t][u * KEY + group * STRIDE];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    m[r] = fmaf(k[r], delta, u == 0 ? m[r] * decay : m[r]);
                }
            }
        }
    }
};

// One sequence's tokens in order at one layer, a block of GROUPS * V threads a value head, layouts as in delta.rs: a
// token's queries, keys, values and output gates in rows of their own widths. A token updates the D x V matrix by each
// of its U keys in turn, decays it before the first and reads it after the last. Outputs normalize behind the next
// token's barrier. With `changes`, what each token but the last changes goes there and the state after them to
// `next_history` and `next_state`, else over the one before. With `rows`, a token's outputs also go there as an int8
// row, where a head is whole groups of 32. With `kept`, history and matrix are first taken through the `changes` of
// that many tokens, and where a call of more tokens than one can be taken back, kept so.
template <int D, int V, int U, int K, int GROUPS, Gate GATE>
__device__ __forceinline__ void delta_scan(
    const float* __restrict__ queries, const float* __restrict__ keys_in, const float* __restrict__ values_in,
    const float* __restrict__ output_gates, const float* __restrict__ gates, const float* __restrict__ conv,
    const float* __restrict__ dt, const float* __restrict__ a, const float* __restrict__ norm,
    float* __restrict__ history, float* __restrict__ state, float* __restrict__ y, int key_heads, int value_heads,
    int tokens, int query_width, int key_width, int value_width, int gate_width, float key_eps, float eps,
    float least_decay, float* __restrict__ next_history, float* __restrict__ next_state,
    float* __restrict__ changes, uint8_t* __restrict__ rows, int kept) {
    static_assert(D % 16 == 0 && (D < 32 ? 32 % D == 0 : D % 32 == 0), "whole warps of a head");
    // Lanes COLUMNS apart hold rows of the same column, a warp COLUMNS columns.
    constexpr int ROWS = D / GROUPS, COLUMNS = 32 / GROUPS, WARPS = V / COLUMNS, THREADS = GROUPS * V;
    constexpr int LANES = D < 32 ? D : 32, PARTS = D / LANES;
    constexpr int ALL = CHANNELS<D, V, U>, PASSES = (ALL + THREADS - 1) / THREADS, KEYED = (1 + U) * D;
    static_assert(ALL % THREADS + U <= THREADS, "threads left for the gates");
    // A row group's queries or keys lie 4 floats past the group before's, so that the groups' loads take other banks.
    constexpr int STRIDE = ROWS + 4;
    // A token's q and ks by row group, vs, squares, gates and output squares, two of each by parity, apart from reads.
    __shared__ __align__(16) float keys[2][1 + U][GROUPS * STRIDE];
    __shared__ float values[2][U][V];
    __shared__ __align__(16) float squares[2][1 + U][PARTS];
    __shared__ float gated[2][U + 1];
    __shared__ __align__(16) float outputs[2][WARPS];
    // Two tokens' outputs by parity, for the warps that round them.
    __shared__ float written[2][V];
    using Back = Replay<D, V, U, GROUPS>;
    constexpr int BACK = SCANNED_BACK<U>;
    __shared__ __align__(16) float updates[BACK > 0 ? BACK : 1][Back::FLOATS];
    const int head = blockIdx.x, key = head % key_heads, tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32, column = warp * COLUMNS + lane % COLUMNS, group = lane / COLUMNS;

    // The thread's channels: of the query, then of the keys, then of the values.
    Channel<K> mine[PASSES] = {};
#pragma unroll
    for (int n = 0; n < PASSES; ++n) {
        const int c = tid + n * THREADS;
        if (c < ALL) {
            const bool keyed = c < KEYED;
            const int kind = keyed ? c / D : (c - KEYED) / V, at = keyed ? c % D : (c - KEYED) % V;
            const int own = keyed ? (kind * key_heads + key) * D + at : (kind * value_heads + head) * V + at;
            const size_t channel = keyed ? own : static_cast<size_t>(KEYED) * key_heads + own;
            Channel<K>& one = mine[n];
            one.in = !keyed ? values_in + own : kind == 0 ? queries + own : keys_in + (own - key_heads * D);
            one.width = !keyed ? value_width : kind == 0 ? query_width : key_width;
            one.kept = keyed ? &keys[0][kind][at / ROWS * STRIDE + at % ROWS] : &values[0][kind][at];
            one.step = keyed ? (1 + U) * GROUPS * STRIDE : U * V;
            one.held = history + static_cast<size_t>(head) * (K - 1) * ALL + c;
            one.x = *one.in;
            static_assert(K == 4, "a channel's taps in one load");
            const float4 taps = reinterpret_cast<const float4*>(conv)[channel];
            one.w[0] = taps.x, one.w[1] = taps.y, one.w[2] = taps.z, one.w[3] = taps.w;
#pragma unroll
            for (int i = 0; i < K - 1; ++i) {
                one.window[i] = one.held[i * ALL];
            }
        }
    }
    // The threads after the last channel's each work out a beta, the first of them the decay too.
    const int update = tid - ALL % THREADS;
    const bool gates_head = update >= 0 && update < U, decays = update == 0;
    const int beta_at = update * value_heads + head, decay_at = U * value_heads + head;
    const float bias = decays ? dt[head] : 0.0f, rate = decays ? a[head] : 0.0f;

    float* const matrix = state + static_cast<size_t>(head) * D * V + matrix_at<V, U>(group * ROWS, column);
    float m[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        m[r] = matrix[r * MATRIX_ROW<V, U>];
    }
    if (BACK > 0 && kept > 0) {
        const float* const change = changes + static_cast<size_t>(head) * CHANGE<D, V, U>;
        const size_t to_next = static_cast<size_t>(value_heads) * CHANGE<D, V, U>;
        Back::stage(updates, change, to_next, kept);
#pragma unroll
        for (int n = 0; n < PASSES; ++n) {
            const int c = tid + n * THREADS;
            if (c < ALL) {
                Channel<K>& one = mine[n];
                float after[K - 1];
#pragma unroll
                for (int i = 0; i < K - 1; ++i) {
                    const int from = kept + i;
                    after[i] = from < K - 1 ? one.held[from * ALL] : change[(from - (K - 1)) * to_next + c];
                }
#pragma unroll
                for (int i = 0; i < K - 1; ++i) {
                    one.window[i] = after[i];
                    if (tokens > 1) {
                        one.held[i * ALL] = after[i];
                    }
                }
            }
        }
        __syncthreads();
        Back::run(m, updates, group, column, kept);
        if (tokens > 1) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                matrix[r * MATRIX_ROW<V, U>] = m[r];
            }
        }
    }
    const bool writes = group == 0;
    const float scale = writes ? norm[(GATE == Gate::FIRST ? head * V : 0) + column] : 0.0f;
    const int gate_at = head * V + column;
    float* const out = y + static_cast<size_t>(head) * V + column;
    const float query_scale = rsqrtf(static_cast<float>(D));

    // Each token's inputs load while the token before runs; its output waits for the next token's barrier.
    float z = writes ? output_gates[gate_at] : 0.0f;
    float b = gates_head ? gates[beta_at] : 0.0f, decay_in = decays ? gates[decay_at] : 0.0f;
    float o_before = 0.0f, z_before = 0.0f;
    const auto write_before = [&](int t) {
        const float by = rsqrtf(sum_of<WARPS>(outputs[(t - 1) & 1]) / V + eps);
        const float normed = o_before * by * scale;
        const float value = GATE == Gate::LAST ? normed * sigmoid_of(z_before) : normed;
        out[static_cast<size_t>(t - 1) * value_heads * V] = value;
        if (rows != nullptr) {
            written[(t - 1) & 1][column] = value;
        }
    };
    // Rounds the head's outputs of token `t`, a barrier after they were written.
    const auto round_outputs = [&](int t) {
        if (warp < V / 32) {
            const int cols = value_heads * V;
            round_group(written[t & 1][warp * 32 + lane], rows + t * int8_row_bytes(cols), cols,
                        head * (V / 32) + warp, lane);
        }
    };
    for (int t = 0; t < tokens; ++t) {
        const int p = t & 1;
        const bool next = t + 1 < tokens, keeps = next && changes != nullptr;
        float* const change = changes + (static_cast<size_t>(t) * value_heads + head) * CHANGE<D, V, U>;
        const size_t after = t + 1;
        float x_next[PASSES];
#pragma unroll
        for (int n = 0; n < PASSES; ++n) {
            x_next[n] = tid + n * THREADS < ALL && next ? mine[n].in[after * mine[n].width] : 0.0f;
        }
        const float z_next = writes && next ? output_gates[after * gate_width + gate_at] : 0.0f;
        const float* const gates_next = gates + after * (U + 1) * value_heads;
        const float b_next = gates_head && next ? gates_next[beta_at] : 0.0f;
        const float decay_in_next = decays && next ? gates_next[decay_at] : 0.0f;

#pragma unroll
        for (int n = 0; n < PASSES; ++n) {
            const int c = tid + n * THREADS;
            if (c < ALL) {
                Channel<K>& one = mine[n];
                float sum = one.w[K - 1] * one.x;
#pragma unroll
                for (int i = 0; i < K - 1; ++i) {
                    sum = fmaf(one.w[i], one.window[i], sum);
                }
#pragma unroll
                for (int i = 0; i + 1 < K - 1; ++i) {
                    one.window[i] = one.window[i + 1];
                }
                one.window[K - 2] = one.x;
                const float h = __fdividef(sum, 1.0f + __expf(-sum));
                one.kept[p * one.step] = h;
                if (keeps) {
                    change[c] = one.x;
                    if (c >= D && c < KEYED) {
                        change[ALL + c - D] = h;
                    }
                }
                if (c < KEYED) {
                    const float square = lanes_sum<LANES / 2, 1>(h * h);
                    if (c % LANES == 0) {
                        squares[p][c / D][c % D / LANES] = square;
                    }
                }
                one.x = x_next[n];
            }
        }
        if (gates_head) {
            gated[p][update] = sigmoid_of(b);
        }
        if (decays) {
            const float in = decay_in + bias;
            const float softplus = in > 20.0f ? in : log1pf(expf(in));
            const float decay = expf(fmaxf(softplus * rate, least_decay));
            gated[p][U] = decay;
            if (keeps) {
                change[CHANGE<D, V, U> - 1] = decay;
            }
        }
        __syncthreads();

        if (writes && t > 0) {
            write_before(t);
        }
        if (rows != nullptr && t > 1) {
            round_outputs(t - 2);
        }
        const float by_q = query_scale * rsqrtf(sum_of<PARTS>(squares[p][0]) + key_eps);
        const float4* const q = reinterpret_cast<const float4*>(&keys[p][0][group * STRIDE]);
        const float decay = gated[p][U];
        float os[4] = {};
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float by_k = rsqrtf(sum_of<PARTS>(squares[p][1 + u]) + key_eps), beta = gated[p][u];
            const float4* const k = reinterpret_cast<const float4*>(&keys[p][1 + u][group * STRIDE]);
            float reads[4] = {};
#pragma unroll
            for (int c = 0; c < ROWS / 4; ++c) {
                const float4 k4 = k[c];
                reads[0] = fmaf(m[4 * c], k4.x, reads[0]);
                reads[1] = fmaf(m[4 * c + 1], k4.y, reads[1]);
                reads[2] = fmaf(m[4 * c + 2], k4.z, reads[2]);
                reads[3] = fmaf(m[4 * c + 3], k4.w, reads[3]);
            }
            const float undecayed = lanes_sum<16, COLUMNS>((reads[0] + reads[1]) + (reads[2] + reads[3])) * by_k;
            const float read = u == 0 ? undecayed * decay : undecayed;
            const float delta = (values[p][u][column] - read) * beta * by_k;
            if (keeps && writes) {
                change[ALL + U * D + u * V + column] = delta;
            }
#pragma unroll
            for (int c = 0; c < ROWS / 4; ++c) {
                const float4 k4 = k[c];
                const float by[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    m[4 * c + i] = fmaf(by[i], delta, u == 0 ? m[4 * c + i] * decay : m[4 * c + i]);
                }
                if (u == U - 1) {
                    const float4 q4 = q[c];
                    os[0] = fmaf(m[4 * c], q4.x, os[0]);
                    os[1] = fmaf(m[4 * c + 1], q4.y, os[1]);
                    os[2] = fmaf(m[4 * c + 2], q4.z, os[2]);
                    os[3] = fmaf(m[4 * c + 3], q4.w, os[3]);
                }
            }
        }
        const float ungated = lanes_sum<16, COLUMNS>((os[0] + os[1]) + (os[2] + os[3])) * by_q;
        const float o = GATE == Gate::FIRST ? ungated * __fdividef(z, 1.0f + __expf(-z)) : ungated;
        const float o_squares = lanes_sum<COLUMNS / 2, 1>(o * o);
        if (lane == 0) {
            outputs[p][warp] = o_squares;
        }
        o_before = o;
        z_before = z;
        z = z_next;
        b = b_next;
        decay_in = decay_in_next;
    }

    float* const matrix_after = changes != nullptr ? next_state + (matrix - state) : matrix;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        matrix_after[r * MATRIX_ROW<V, U>] = m[r];
    }
#pragma unroll
    for (int n = 0; n < PASSES; ++n) {
        if (tid + n * THREADS < ALL) {
            float* const held_after = changes != nullptr ? next_history + (mine[n].held - history) : mine[n].held;
#pragma unroll
            for (int i = 0; i < K - 1; ++i) {
                held_after[i * ALL] = mine[n].window[i];
            }
        }
    }
    __syncthreads();
    if (writes) {
        write_before(tokens);
    }
    if (rows != nullptr) {
        if (tokens > 1) {
            round_outputs(tokens - 2);
        }
        __syncthreads();
        round_outputs(tokens - 1);
    }
}

#define DELTA_SCAN(NAME, D, V, U, K, GROUPS, GATE)                                                                   \
    extern "C" __global__ void __launch_bounds__(GROUPS * V) delta_scan_##NAME(                                      \
        const float* __restrict__ queries, const float* __restrict__ keys, const float* __restrict__ values,         \
        const float* __restrict__ output_gates, const float* __restrict__ gates, const float* __restrict__ conv,     \
        const float* __restrict__ dt, const float* __restrict__ a, const float* __restrict__ norm,                   \
        float* __restrict__ history, float* __restrict__ state, float* __restrict__ y, int key_heads,                \
        int value_heads, int tokens, int query_width, int key_width, int value_width, int gate_width, float key_eps, \
        float eps, float least_decay, float* __restrict__ next_history, float* __restrict__ next_state,              \
        float* __restrict__ changes, uint8_t* __restrict__ rows, int kept) {                                         \
        delta_scan<D, V, U, K, GROUPS, GATE>(queries, keys, values, output_gates, gates, conv, dt, a, norm, history, \
                                             state, y, key_heads, value_heads, tokens, query_width, key_width,       \
                                             value_width, gate_width, key_eps, eps, least_decay, next_history,       \
                                             next_state, changes, rows, kept);                                       \
    }

DELTA_SCAN(16, 16, 16, 1, 4, 4, Gate::LAST)
DELTA_SCAN(128, 128, 128, 1, 4, 4, Gate::LAST)
DELTA_SCAN(128_64_3, 128, 64, 3, 4, 8, Gate::FIRST)

// Most tokens whose changes `delta_replay` takes.
constexpr int REPLAYED = 15;

// The state after the first `tokens` tokens of a call from that before it and the tokens' `changes`, the bits
// `delta_scan` had then; a block of GROUPS * V threads a value head.
template <int D, int V, int U, int K, int GROUPS>
__device__ __forceinline__ void delta_replay(const float* __restrict__ history, const float* __restrict__ state,
                                             const float* __restrict__ changes, float* __restrict__ next_history,
                                             float* __restrict__ next_state, int value_heads, int tokens) {
    constexpr int ROWS = D / GROUPS, COLUMNS = 32 / GROUPS, THREADS = GROUPS * V, ALL = CHANNELS<D, V, U>;
    constexpr int PASSES = (ALL + THREADS - 1) / THREADS;
    using Back = Replay<D, V, U, GROUPS>;
    __shared__ float updates[REPLAYED][Back::FLOATS];
    const int head = blockIdx.x, tid = threadIdx.x, lane = tid % 32, group = lane / COLUMNS;
    const int column = tid / 32 * COLUMNS + lane % COLUMNS;
    // The head's part of a token's changes, and the floats from it to the next token's.
    const float* const change = changes + static_cast<size_t>(head) * CHANGE<D, V, U>;
    const size_t to_next = static_cast<size_t>(value_heads) * CHANGE<D, V, U>;
    Back::stage(updates, change, to_next, tokens);
#pragma unroll
    for (int n = 0; n < PASSES; ++n) {
        const int c = tid + n * THREADS;
        if (c < ALL) {
            const size_t held = static_cast<size_t>(head) * (K - 1) * ALL + c;
#pragma unroll
            for (int i = 0; i < K - 1; ++i) {
                const int from = tokens + i;
                next_history[held + i * ALL] =
                    from < K - 1 ? history[held + from * ALL] : change[(from - (K - 1)) * to_next + c];
            }
        }
    }
    const size_t matrix = static_cast<size_t>(head) * D * V + matrix_at<V, U>(group * ROWS, column);
    float m[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        m[r] = state[matrix + r * MATRIX_ROW<V, U>];
    }
    __syncthreads();
    Back::run(m, updates, group, column, tokens);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        next_state[matrix + r * MATRIX_ROW<V, U>] = m[r];
    }
}

// Where `delta_replay` takes a layer's state from and where it goes, as delta.rs lays it out.
struct ReplayedLayer {
    const float *history, *state, *changes;
    float *next_history, *next_state;
};

// `delta_replay` of layer `blockIdx.y` of `layers`, value head `blockIdx.x` of it.
#define DELTA_REPLAY(NAME, D, V, U, K, GROUPS)                                                                       \
    extern "C" __global__ void __launch_bounds__(GROUPS * V)                                                         \
        delta_replay_##NAME(const ReplayedLayer* __restrict__ layers, int value_heads, int tokens) {                 \
        const ReplayedLayer layer = layers[blockIdx.y];                                                              \
        delta_replay<D, V, U, K, GROUPS>(layer.history, layer.state, layer.changes, layer.next_history,              \
                                         layer.next_state, value_heads, tokens);                                     \
    }

DELTA_REPLAY(16, 16, 16, 1, 4, 4)
DELTA_REPLAY(128, 128, 128, 1, 4, 4)
DELTA_REPLAY(128_64_3, 128, 64, 3, 4, 8)

// The chunked form, whose steps are the tokens' updates in order: D = (I + A)^-1 beta (v - e^G K M0), A[t][s] = beta_t
// e^(G_t - G_s) k_t.k_s for steps s < t, on the tensor cores; products that carry the matrix add hi.hi, hi.lo and lo.hi
// of f16 parts scaled to keep the lo parts normal.

// Queries and keys a chunk, and its tokens and steps where each token brings a query and U keys.
constexpr int CHUNK_ROWS = 64;
template <int U>
constexpr int CHUNK = CHUNK_ROWS / (1 + U);
template <int U>
constexpr int STEPS = U * CHUNK<U>;
// The scale of the f16 images of keys, queries and P, whose entries lie within 1.
constexpr float IMAGE_SCALE = 256.0f;

// x0 and x1 in f16, x0 in the low half.
__device__ __forceinline__ uint32_t halves(float x0, float x1) {
    const __half2 h = __floats2half2_rn(x0, x1);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// The f16 high parts of x0 and x1, and the f16 of what they leave.
__device__ __forceinline__ void split(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 back = __half22float2(h);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = halves(x0 - back.x, x1 - back.y);
}

// 2^e, for e within f32's normal range.
__device__ __forceinline__ float two_to(int e) { return __int_as_float((127 + e) << 23); }

// The power e that puts `most`, a largest magnitude, in [2^14, 2^15), kept within [-60, 60]; 0 for zero.
__device__ __forceinline__ int scale_for(float most) {
    if (!(most > 0.0f)) {
        return 0;
    }
    const int e = ((__float_as_int(most) >> 23) & 0xff) - 127;
    return max(-60, min(60, 14 - e));
}

// Chunk blockIdx.x of key head blockIdx.y: its keys and queries as f16 images, then for each value head reading it Tm,
// P and the steps' scalars, in the layouts `delta_chunks` stages; tokens past the call give zeros.
template <Architecture Arch, int D, int V, int U, int K>
__device__ __forceinline__ void delta_prep(const float* __restrict__ queries, const float* __restrict__ keys_in,
                                           const float* __restrict__ gates, const float* __restrict__ conv,
                                           const float* __restrict__ dt,
                                           const float* __restrict__ a, const float* __restrict__ history,
                                           __half* __restrict__ keys, __half* __restrict__ mats,
                                           float4* __restrict__ scalars, float2* __restrict__ ends, int key_heads,
                                           int value_heads, int tokens, size_t query_width, size_t key_width,
                                           float eps, float least_decay) {
    static_assert(D == 128, "a lane's float4 of a row, two warps' tiles of the Gram products");
    constexpr int C = CHUNK<U>, L = STEPS<U>, ROW = D + 4, THREADS = 2 * D, WARPS = THREADS / 32;
    constexpr int KINDS = 1 + U, CHANNELS_EACH = KINDS * D / THREADS, ALL = CHANNELS<D, V, U>;
    // Parts of 32 steps, a lane a step, and blocks of 16.
    constexpr int PARTS = (L + 31) / 32, BLOCKS = L / 16;
    static_assert(C <= 32 && L % 16 == 0, "a token a lane, the steps in blocks");
    static_assert(3 * L * (L + 1) <= CHUNK_ROWS * ROW, "a value head's matrices fit where the rows were");
    // The convolved queries by token, then the keys by step; then a value head's A, its inverse and what that takes.
    __shared__ __align__(16) float room[CHUNK_ROWS * ROW];
    // By warp, a value head's betas by step and sums of log decays by token, and the largest entry of an inverse.
    __shared__ float betas[WARPS][L], totals[WARPS][C], mosts[WARPS];
    float(*const rows)[ROW] = reinterpret_cast<float(*)[ROW]>(room);
    const int chunk = blockIdx.x, key = blockIdx.y, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int t0 = chunk * C, n = min(C, tokens - t0);
    // The channels of `kind`, the query or an update's key, at the call's first token, and the floats to the next's.
    const auto in = [&](int kind) {
        return kind == 0 ? queries + key * D : keys_in + ((kind - 1) * key_heads + key) * D;
    };
    const auto width = [&](int kind) { return kind == 0 ? query_width : key_width; };
    // The row of `kind` and the chunk's token `i`.
    const auto row_of = [](int kind, int i) { return kind == 0 ? i : C + i * U + kind - 1; };

    // The chunk's query and key inputs land in the rows, zeros past the call.
    for (int p = tid; p < CHUNK_ROWS * D / 4; p += THREADS) {
        const int row = p / (D / 4), piece = p % (D / 4), step = row - C;
        const int kind = row < C ? 0 : 1 + step % U, i = row < C ? row : step / U;
        const float* const from = in(kind) + min(t0 + i, tokens - 1) * width(kind);
        Arch::copy_16(&rows[row][4 * piece], from + 4 * piece, i < n ? 16 : 0);
    }
    Arch::copies_grouped();
    // Each warp's first value head's gates, read meanwhile: the betas by step, the decay by token.
    const int heads = value_heads / key_heads;
    float beta_in[PARTS] = {}, decay_in = 0.0f;
    const auto gates_of = [&](int head) {
        const float* const g = gates + static_cast<size_t>(t0) * (U + 1) * value_heads + head;
        if (lane < n) {
            decay_in = g[(static_cast<size_t>(lane) * (U + 1) + U) * value_heads];
        }
#pragma unroll
        for (int part = 0; part < PARTS; ++part) {
            const int step = 32 * part + lane;
            if (step < U * n) {
                beta_in[part] = g[(static_cast<size_t>(step / U) * (U + 1) + step % U) * value_heads];
            }
        }
    };
    if (warp < heads) {
        gates_of(key + warp * key_heads);
    }
    // Queries and keys convolved in place: the inputs before the chunk come from the call's rows or the history.
    {
        float w[CHANNELS_EACH][K], before[CHANNELS_EACH][K - 1];
#pragma unroll
        for (int c = 0; c < CHANNELS_EACH; ++c) {
            const int kind = (tid + c * THREADS) / D, at = tid % D, channel = (kind * key_heads + key) * D + at;
#pragma unroll
            for (int i = 0; i < K; ++i) {
                w[c][i] = conv[static_cast<size_t>(channel) * K + i];
            }
#pragma unroll
            for (int i = 0; i < K - 1; ++i) {
                const int t = t0 - (K - 1) + i;
                before[c][i] = t >= 0 ? in(kind)[t * width(kind) + at]
                                      : history[(static_cast<size_t>(key) * (K - 1) + i) * ALL + kind * D + at];
            }
        }
        Arch::copies_landed();
        __syncthreads();
#pragma unroll
        for (int c = 0; c < CHANNELS_EACH; ++c) {
            const int kind = (tid + c * THREADS) / D, at = tid % D;
            float x[C];
#pragma unroll
            for (int i = 0; i < C; ++i) {
                x[i] = rows[row_of(kind, i)][at];
            }
#pragma unroll
            for (int i = 0; i < C; ++i) {
                float sum = w[c][K - 1] * x[i];
#pragma unroll
                for (int j = 0; j < K - 1; ++j) {
                    sum = fmaf(w[c][j], i + j >= K - 1 ? x[i + j - (K - 1)] : before[c][i + j], sum);
                }
                rows[row_of(kind, i)][at] = i < n ? __fdividef(sum, 1.0f + __expf(-sum)) : 0.0f;
            }
        }
    }
    __syncthreads();

    // Each row normalized, and its f16 images written: the keys' high parts, their low parts, the queries' high parts.
    __half* const image = keys + (static_cast<size_t>(chunk) * key_heads + key) * (2 * L + C) * D;
    for (int r = warp; r < CHUNK_ROWS; r += WARPS) {
        float4 v = reinterpret_cast<float4*>(rows[r])[lane];
        const float squares = lanes_sum<16, 1>(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        const float by = (r < C ? rsqrtf(static_cast<float>(D)) : 1.0f) * rsqrtf(squares + eps);
        v = make_float4(v.x * by, v.y * by, v.z * by, v.w * by);
        reinterpret_cast<float4*>(rows[r])[lane] = v;
        uint2 hi, lo;
        split(v.x * IMAGE_SCALE, v.y * IMAGE_SCALE, hi.x, lo.x);
        split(v.z * IMAGE_SCALE, v.w * IMAGE_SCALE, hi.y, lo.y);
        uint2* const at = reinterpret_cast<uint2*>(image + 4 * lane);
        if (r < C) {
            at[(2 * L + r) * D / 4] = hi;
        } else {
            at[(r - C) * D / 4] = hi;
            at[(L + r - C) * D / 4] = lo;
        }
    }
    __syncthreads();

    // The Gram products of the queries, then the keys, with the keys, a tile of 4 rows by L / 16 steps a thread.
    constexpr int WIDE = L / 16;
    static_assert(CHUNK_ROWS / 4 * 16 == THREADS, "a tile a thread");
    const int tile_row = tid / 16 * 4, tile_step = tid % 16 * WIDE;
    float grams[4][WIDE] = {};
#pragma unroll 4
    for (int e = 0; e < D; e += 4) {
        float4 l[4], r[WIDE];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            l[i] = *reinterpret_cast<const float4*>(&rows[tile_row + i][e]);
        }
#pragma unroll
        for (int j = 0; j < WIDE; ++j) {
            r[j] = *reinterpret_cast<const float4*>(&rows[C + tile_step + j][e]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < WIDE; ++j) {
                grams[i][j] = fmaf(l[i].x, r[j].x, grams[i][j]);
                grams[i][j] = fmaf(l[i].y, r[j].y, grams[i][j]);
                grams[i][j] = fmaf(l[i].z, r[j].z, grams[i][j]);
                grams[i][j] = fmaf(l[i].w, r[j].w, grams[i][j]);
            }
        }
    }

    float(*const am)[L + 1] = reinterpret_cast<float(*)[L + 1]>(room);
    float(*const inverse)[L + 1] = am + L;
    float(*const product)[L + 1] = inverse + L;
    for (int r = 0; r < heads; ++r) {
        const int slot = r % WARPS, head = key + r * key_heads;
        // Each warp works out a value head's scalars, for as many heads as there are warps.
        if (slot == 0) {
            const int own = r + warp, own_head = key + own * key_heads;
            if (own < heads) {
                if (r > 0) {
                    gates_of(own_head);
                }
                const float in = decay_in + dt[own_head];
                const float softplus = in > 20.0f ? in : log1pf(expf(in));
                float until = lane < n ? fmaxf(softplus * a[own_head], least_decay) : 0.0f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float before = __shfl_up_sync(0xffffffffu, until, offset);
                    until += lane >= offset ? before : 0.0f;
                }
                const float last = __shfl_sync(0xffffffffu, until, 31);
                if (lane < C) {
                    totals[warp][lane] = until;
                }
                const size_t at = static_cast<size_t>(chunk) * value_heads + own_head;
#pragma unroll
                for (int part = 0; part < PARTS; ++part) {
                    const int step = 32 * part + lane;
                    const float total = U == 1 ? until : __shfl_sync(0xffffffffu, until, step / U);
                    if (step < L) {
                        const float beta = step < U * n ? sigmoid_of(beta_in[part]) : 0.0f;
                        betas[warp][step] = beta;
                        scalars[at * L + step] = make_float4(beta, expf(total), expf(last - total), 0.0f);
                    }
                }
            }
        }
        __syncthreads();

        // A, and P in f16, from the thread's tile of the Gram products.
        const size_t at = static_cast<size_t>(chunk) * value_heads + head;
        __half* const tm = mats + at * (2 * L + C) * L;
        __half* const p = tm + 2 * L * L;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = tile_row + i;
            const bool query = row < C;
            // The last step the row reads: a query its token's last update, a key its own.
            const int step = query ? U * row + U - 1 : row - C;
            const float total = totals[slot][step / U], beta = query ? IMAGE_SCALE : betas[slot][step];
#pragma unroll
            for (int j = 0; j < WIDE; ++j) {
                const int s = tile_step + j;
                const float ratio = s <= step ? expf(total - totals[slot][s / U]) : 0.0f;
                const float scaled = beta * ratio * grams[i][j];
                if (query) {
                    p[row * L + s] = __float2half_rn(scaled);
                } else {
                    am[step][s] = s < step ? scaled : 0.0f;
                }
            }
        }
        __syncthreads();

        // Tm = (I + A)^-1 in blocks of 16 steps: those on the diagonal by substitution, a warp a block and a lane a
        // column, then X_ij = -X_ii (A_ij X_jj + ... + A_i,i-1 X_i-1,j) by the gap between i and j.
        float most = 0.0f;
        if (warp < BLOCKS && lane < 16) {
            const int from = 16 * warp;
            float x[16];
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                float sum = t == lane ? 1.0f : 0.0f;
#pragma unroll
                for (int s = 0; s < t; ++s) {
                    sum = fmaf(-am[from + t][from + s], x[s], sum);
                }
                x[t] = sum;
                most = fmaxf(most, fabsf(sum));
            }
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                inverse[from + t][from + lane] = x[t];
            }
        }
        const int t = tid / 16, s = tid % 16;
#pragma unroll
        for (int gap = 1; gap < BLOCKS; ++gap) {
            __syncthreads();
#pragma unroll
            for (int j = 0; j < BLOCKS - gap; ++j) {
                const int row = 16 * (j + gap) + t, column = 16 * j + s;
                float sum = 0.0f;
#pragma unroll
                for (int k = 16 * j; k < 16 * (j + gap); ++k) {
                    sum = fmaf(am[row][k], inverse[k][column], sum);
                }
                product[row][column] = sum;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < BLOCKS - gap; ++j) {
                const int from = 16 * (j + gap), column = 16 * j + s;
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    sum = fmaf(inverse[from + t][from + k], product[from + k][column], sum);
                }
                inverse[from + t][column] = -sum;
                most = fmaxf(most, fabsf(sum));
            }
        }
        most = warp_max(most);
        if (lane == 0) {
            mosts[warp] = most;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            most = fmaxf(most, mosts[w]);
        }
        const int et = scale_for(most);
        const float up = two_to(et);
#pragma unroll
        for (int i = tid; i < L * L; i += THREADS) {
            const int row = i / L, column = i % L;
            const float x = column / 16 <= row / 16 ? inverse[row][column] * up : 0.0f;
            const __half hi = __float2half_rn(x);
            tm[i] = hi;
            tm[L * L + i] = __float2half_rn(x - __half2float(hi));
        }
        if (tid == 0) {
            ends[at] = make_float2(two_to(-et), expf(totals[slot][C - 1]));
        }
        __syncthreads();
    }
}

// Bytes of a row of keys and of a matrix by step in shared memory, 16 past the row: ldmatrix rows take other banks.
template <int D>
constexpr int KEY_ROW = 2 * D + 16;
template <int U>
constexpr int MAT_ROW = 2 * STEPS<U> + 16;

// Rows of a chunk's images, and of its matrices at a value head: high and low parts by step, then those by token.
template <int U>
constexpr int IMAGE_ROWS = 2 * STEPS<U> + CHUNK<U>;

// Bytes of a chunk's staged inputs: the key and query images, Tm and P, the steps' scalars, then the chunk's own.
template <int D, int U>
constexpr int STAGE_BYTES = IMAGE_ROWS<U> * (KEY_ROW<D> + MAT_ROW<U>) + 16 * STEPS<U> + 16;

// The stages of a `delta_chunks` block: two where a chunk's inputs land while the one before runs, else one.
template <Architecture Arch>
constexpr int CHUNK_STAGES = Arch::STAGES - 1;

// Shared memory of a `delta_chunks` block: its stages, the warps' value channels, and output squares by token and warp.
template <Architecture Arch, int D, int V, int U>
constexpr int CHUNKS_BYTES =
    CHUNK_STAGES<Arch> * STAGE_BYTES<D, U> + V * STEPS<U> * 4 + CHUNK<U> * (V / 16) * 4;

// The split A fragments of a 16-wide step of the matrix in accumulator tiles `lower` and `upper`, times `up`.
__device__ __forceinline__ void split_fragments(const float (&lower)[4], const float (&upper)[4], float up,
                                                uint32_t (&hi)[4], uint32_t (&lo)[4]) {
    split(lower[0] * up, lower[1] * up, hi[0], lo[0]);
    split(lower[2] * up, lower[3] * up, hi[1], lo[1]);
    split(upper[0] * up, upper[1] * up, hi[2], lo[2]);
    split(upper[2] * up, upper[3] * up, hi[3], lo[3]);
}

// A sequence's tokens in chunks, a block of V / 16 warps a value head; warp w holds the matrix's columns 16 w on as
// accumulator tiles of its transpose. History and matrix are those of `delta_scan`.
template <Architecture Arch, int D, int V, int U, int K, Gate GATE>
__device__ __forceinline__ void delta_chunks(const float* __restrict__ queries, const float* __restrict__ keys_in,
                                             const float* __restrict__ values_in,
                                             const float* __restrict__ output_gates, const float* __restrict__ conv,
                                             const float* __restrict__ norm, const __half* __restrict__ keys,
                                             const __half* __restrict__ mats, const float4* __restrict__ scalars,
                                             const float2* __restrict__ ends, float* __restrict__ history,
                                             float* __restrict__ state, Written y, int key_heads,
                                             int value_heads, int tokens, size_t query_width, size_t key_width,
                                             size_t value_width, size_t gate_width, float eps) {
    constexpr int C = CHUNK<U>, L = STEPS<U>, HALF = C / 2, WARPS = V / 16, THREADS = 32 * WARPS, TILES = D / 8;
    constexpr int ALL = CHANNELS<D, V, U>, KEYED = (1 + U) * D;
    constexpr int KEYS = IMAGE_ROWS<U> * KEY_ROW<D>, MATS = IMAGE_ROWS<U> * MAT_ROW<U>, STAGE = STAGE_BYTES<D, U>;
    constexpr int STAGES = CHUNK_STAGES<Arch>;
    static_assert(C % 16 == 0 && L < THREADS, "tokens and steps in tiles, a thread a scalar");
    extern __shared__ __align__(16) unsigned char room[];
    const int head = blockIdx.x, key = head % key_heads, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int gid = lane / 4, tig = lane % 4;
    const int chunks = (tokens + C - 1) / C;
    const int columns[2] = {16 * warp + gid, 16 * warp + gid + 8};
    float* const values = reinterpret_cast<float*>(room + STAGES * STAGE) + warp * L * 16;
    float* const partials = reinterpret_cast<float*>(room + STAGES * STAGE + V * L * 4);

    // Stages chunk `c`'s inputs from `delta_prep`, and this warp's raw value rows of it, a row a step.
    const auto stage = [&](int c) {
        unsigned char* const at = room + c % STAGES * STAGE;
        const __half* const image = keys + (static_cast<size_t>(c) * key_heads + key) * IMAGE_ROWS<U> * D;
        for (int p = tid; p < IMAGE_ROWS<U> * D / 8; p += THREADS) {
            Arch::copy_16(at + p / (D / 8) * KEY_ROW<D> + p % (D / 8) * 16, image + p * 8, 16);
        }
        const size_t own = static_cast<size_t>(c) * value_heads + head;
        for (int p = tid; p < IMAGE_ROWS<U> * L / 8; p += THREADS) {
            Arch::copy_16(at + KEYS + p / (L / 8) * MAT_ROW<U> + p % (L / 8) * 16,
                          mats + own * IMAGE_ROWS<U> * L + p * 8, 16);
        }
        if (tid < L) {
            Arch::copy_16(at + KEYS + MATS + 16 * tid, scalars + own * L + tid, 16);
        } else if (tid == L) {
            Arch::copy_8(at + KEYS + MATS + 16 * L, ends + own);
        }
    };
    const auto stage_values = [&](int c) {
        for (int p = lane; p < 4 * L; p += 32) {
            const int step = p / 4, t = c * C + step / U;
            const bool on = t < tokens;
            const float* const from =
                values_in + (on ? t : 0) * value_width + (step % U * value_heads + head) * V + 16 * warp;
            Arch::copy_16(values + 4 * p, from + 4 * (p % 4), on ? 16 : 0);
        }
    };

    float m[TILES][4];
    {
        const float* const matrix = state + static_cast<size_t>(head) * D * V;
#pragma unroll
        for (int n = 0; n < TILES; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                m[n][e] = matrix[matrix_at<V, U>(8 * n + 2 * tig + (e & 1), columns[e / 2])];
            }
        }
    }
    // Lane l convolves value column l % 16 of every update over the chunk's tokens HALF * (l / 16) on.
    const int column = 16 * warp + lane % 16, half = lane / 16;
    float w[U][K], window[U][K - 1];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const size_t channel = static_cast<size_t>(KEYED) * key_heads + (u * value_heads + head) * V + column;
#pragma unroll
        for (int i = 0; i < K; ++i) {
            w[u][i] = conv[channel * K + i];
        }
#pragma unroll
        for (int i = 0; i < K - 1; ++i) {
            window[u][i] = history[(static_cast<size_t>(head) * (K - 1) + i) * ALL + KEYED + u * V + column];
        }
    }
    const float* const norms = norm + (GATE == Gate::FIRST ? head * V : 0);
    const float scale[2] = {norms[columns[0]], norms[columns[1]]};
    stage(0);
    stage_values(0);
    Arch::copies_grouped();

    for (int c = 0; c < chunks; ++c) {
        const int t0 = c * C, n = min(C, tokens - t0);
        const unsigned char* const at = room + c % STAGES * STAGE;
        const float4* const step_scalars = reinterpret_cast<const float4*>(at + KEYS + MATS);
        Arch::copies_landed();
        __syncthreads();
        const float2 own = *reinterpret_cast<const float2*>(at + KEYS + MATS + 16 * L);
        if (STAGES > 1 && c + 1 < chunks) {
            stage(c + 1);
        }
        // The output gates of the lane's outputs, read at the chunk's end.
        float z[C / 8][4];
#pragma unroll
        for (int nt = 0; nt < C / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = 8 * nt + 2 * tig + (e & 1);
                z[nt][e] = t < n ? output_gates[(t0 + t) * gate_width + head * V + columns[e / 2]] : 0.0f;
            }
        }

        // The values convolved in place, then read in the layout of X.
        {
            float x[U][HALF], before[U][K - 1];
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int i = 0; i < HALF; ++i) {
                    x[u][i] = values[((HALF * half + i) * U + u) * 16 + lane % 16];
                }
#pragma unroll
                for (int i = 0; i < K - 1; ++i) {
                    before[u][i] =
                        half == 0 ? window[u][i] : values[((HALF - (K - 1) + i) * U + u) * 16 + lane % 16];
                }
            }
            __syncwarp();
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int i = 0; i < HALF; ++i) {
                    float sum = w[u][K - 1] * x[u][i];
#pragma unroll
                    for (int j = 0; j < K - 1; ++j) {
                        sum = fmaf(w[u][j], i + j >= K - 1 ? x[u][i + j - (K - 1)] : before[u][i + j], sum);
                    }
                    values[((HALF * half + i) * U + u) * 16 + lane % 16] = __fdividef(sum, 1.0f + __expf(-sum));
                }
#pragma unroll
                for (int i = 0; i < K - 1; ++i) {
                    window[u][i] = __shfl_sync(0xffffffffu, x[u][HALF - (K - 1) + i], lane % 16 + 16);
                }
            }
        }
        __syncwarp();
        float v[L / 8][4];
#pragma unroll
        for (int nt = 0; nt < L / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                v[nt][e] = values[(8 * nt + 2 * tig + (e & 1)) * 16 + gid + 8 * (e / 2)];
            }
        }
        __syncwarp();
        if (c + 1 < chunks) {
            stage_values(c + 1);
        }
        Arch::copies_grouped();

        // X and the queries' read of M0, from the matrix times 2^es and the images times IMAGE_SCALE.
        float most = 0.0f;
#pragma unroll
        for (int t = 0; t < TILES; ++t) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                most = fmaxf(most, fabsf(m[t][e]));
            }
        }
        const int es = scale_for(warp_max(most));
        float x[L / 8][4] = {}, qs[C / 8][4] = {};
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            uint32_t hi[4], lo[4];
            split_fragments(m[2 * kk], m[2 * kk + 1], two_to(es), hi, lo);
#pragma unroll
            for (int pair = 0; pair < L / 16; ++pair) {
                const int row = 8 * (2 * pair + lane / 16) + lane % 8, at_key = 16 * kk + 8 * (lane / 8 % 2);
                const unsigned char* const from = at + row * KEY_ROW<D> + 2 * at_key;
                uint32_t khi[4], klo[4], qhi[4];
                Arch::ldmatrix_x4(khi, from);
                Arch::ldmatrix_x4(klo, from + L * KEY_ROW<D>);
                if (pair < C / 16) {
                    Arch::ldmatrix_x4(qhi, from + 2 * L * KEY_ROW<D>);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float(&xt)[4] = x[2 * pair + h];
                    Arch::mma_f16(xt, hi, khi[2 * h], khi[2 * h + 1]);
                    Arch::mma_f16(xt, hi, klo[2 * h], klo[2 * h + 1]);
                    Arch::mma_f16(xt, lo, khi[2 * h], khi[2 * h + 1]);
                    if (pair < C / 16) {
                        Arch::mma_f16(qs[2 * pair + h], hi, qhi[2 * h], qhi[2 * h + 1]);
                    }
                }
            }
        }

        // Y, in place of X.
        const float down = two_to(-es) / IMAGE_SCALE;
        most = 0.0f;
#pragma unroll
        for (int nt = 0; nt < L / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float4 step = step_scalars[8 * nt + 2 * tig + (e & 1)];
                x[nt][e] = step.x * (v[nt][e] - step.y * x[nt][e] * down);
                most = fmaxf(most, fabsf(x[nt][e]));
            }
        }

        // D = Tm Y: Tm is zero above its diagonal, so 16 steps take no Y past their last.
        const int ey = scale_for(warp_max(most));
        float d[L / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < L / 16; ++ks) {
            uint32_t hi[4], lo[4];
            split_fragments(x[2 * ks], x[2 * ks + 1], two_to(ey), hi, lo);
#pragma unroll
            for (int pair = ks; pair < L / 16; ++pair) {
                const int step = 8 * (2 * pair + lane / 16) + lane % 8, other = 16 * ks + 8 * (lane / 8 % 2);
                const unsigned char* const from = at + KEYS + step * MAT_ROW<U> + 2 * other;
                uint32_t thi[4], tlo[4];
                Arch::ldmatrix_x4(thi, from);
                Arch::ldmatrix_x4(tlo, from + L * MAT_ROW<U>);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float(&dt)[4] = d[2 * pair + h];
                    Arch::mma_f16(dt, hi, thi[2 * h], thi[2 * h + 1]);
                    Arch::mma_f16(dt, hi, tlo[2 * h], tlo[2 * h + 1]);
                    Arch::mma_f16(dt, lo, thi[2 * h], thi[2 * h + 1]);
                }
            }
        }
        most = 0.0f;
        const float d_down = two_to(-ey) * own.x;
#pragma unroll
        for (int nt = 0; nt < L / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                d[nt][e] *= d_down;
                most = fmaxf(most, fabsf(d[nt][e]));
            }
        }
        const float d_most = warp_max(most);
        const int ed = scale_for(d_most);

        // The outputs: the queries' read of M0, and P D on one pass, in place of the read; 16 tokens read the steps up
        // to the last of their own.
        {
            float pd[C / 8][4] = {};
#pragma unroll
            for (int ks = 0; ks < L / 16; ++ks) {
                uint32_t hi[4], lo[4];
                split_fragments(d[2 * ks], d[2 * ks + 1], two_to(ed), hi, lo);
#pragma unroll
                for (int pair = ks / U; pair < C / 16; ++pair) {
                    const int token = 8 * (2 * pair + lane / 16) + lane % 8, other = 16 * ks + 8 * (lane / 8 % 2);
                    uint32_t phi[4];
                    Arch::ldmatrix_x4(phi, at + KEYS + (2 * L + token) * MAT_ROW<U> + 2 * other);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        Arch::mma_f16(pd[2 * pair + h], hi, phi[2 * h], phi[2 * h + 1]);
                    }
                }
            }
            const float pd_down = two_to(-ed) / IMAGE_SCALE;
#pragma unroll
            for (int nt = 0; nt < C / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float4 step = step_scalars[(8 * nt + 2 * tig + (e & 1)) * U];
                    qs[nt][e] = step.y * qs[nt][e] * down + pd[nt][e] * pd_down;
                    if (GATE == Gate::FIRST) {
                        qs[nt][e] *= __fdividef(z[nt][e], 1.0f + __expf(-z[nt][e]));
                    }
                }
            }
        }

        // Each token's output normalized over the head's columns.
#pragma unroll
        for (int nt = 0; nt < C / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float squares =
                    lanes_sum<16, 4>(qs[nt][e] * qs[nt][e] + qs[nt][e + 2] * qs[nt][e + 2]);
                if (gid == 0) {
                    partials[(8 * nt + 2 * tig + e) * WARPS + warp] = squares;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < C / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int t = 8 * nt + 2 * tig + e;
                if (t < n) {
                    const float by = rsqrtf(sum_of<WARPS>(partials + t * WARPS) / V + eps);
                    const size_t out = (t0 + t) * static_cast<size_t>(value_heads) * V + head * V;
#pragma unroll
                    for (int side = 0; side < 2; ++side) {
                        const float normed = qs[nt][e + 2 * side] * by * scale[side];
                        y.put(out + columns[side],
                              GATE == Gate::LAST ? normed * sigmoid_of(z[nt][e + 2 * side]) : normed);
                    }
                }
            }
        }

        // M = e^G_L M0 + K^T (e^(G_L - G) D), the matrix times 2^(ed + 8) while the product adds to it.
        float lift = own.y;
        if (d_most > 0.0f) {
            lift *= two_to(ed) * IMAGE_SCALE;
        }
#pragma unroll
        for (int t = 0; t < TILES; ++t) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                m[t][e] *= lift;
            }
        }
        if (d_most > 0.0f) {
#pragma unroll
            for (int nt = 0; nt < L / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    d[nt][e] *= step_scalars[8 * nt + 2 * tig + (e & 1)].z;
                }
            }
#pragma unroll
            for (int ks = 0; ks < L / 16; ++ks) {
                uint32_t hi[4], lo[4];
                split_fragments(d[2 * ks], d[2 * ks + 1], two_to(ed), hi, lo);
#pragma unroll
                for (int pair = 0; pair < D / 16; ++pair) {
                    const int step = 16 * ks + 8 * (lane / 8 % 2) + lane % 8, row = 8 * (2 * pair + lane / 16);
                    const unsigned char* const from = at + step * KEY_ROW<D> + 2 * row;
                    uint32_t khi[4], klo[4];
                    Arch::ldmatrix_x4_trans(khi, from);
                    Arch::ldmatrix_x4_trans(klo, from + L * KEY_ROW<D>);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float(&mt)[4] = m[2 * pair + h];
                        Arch::mma_f16(mt, hi, khi[2 * h], khi[2 * h + 1]);
                        Arch::mma_f16(mt, hi, klo[2 * h], klo[2 * h + 1]);
                        Arch::mma_f16(mt, lo, khi[2 * h], khi[2 * h + 1]);
                    }
                }
            }
            const float drop = two_to(-ed) / IMAGE_SCALE;
#pragma unroll
            for (int t = 0; t < TILES; ++t) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    m[t][e] *= drop;
                }
            }
        }
        if (STAGES == 1 && c + 1 < chunks) {
            __syncthreads();
            stage(c + 1);
        }
    }

    float* const matrix = state + static_cast<size_t>(head) * D * V;
#pragma unroll
    for (int n = 0; n < TILES; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            matrix[matrix_at<V, U>(8 * n + 2 * tig + (e & 1), columns[e / 2])] = m[n][e];
        }
    }
    // The history: the last K - 1 rows' query, key and value channels.
    for (int i = tid; i < (K - 1) * ALL; i += THREADS) {
        const int tap = i / ALL, at = i % ALL;
        const size_t row = tokens - (K - 1) + tap;
        float* const held = history + (static_cast<size_t>(head) * (K - 1) + tap) * ALL + at;
        if (at < D) {
            *held = queries[row * query_width + key * D + at];
        } else if (at < KEYED) {
            *held = keys_in[row * key_width + ((at / D - 1) * key_heads + key) * D + at % D];
        } else {
            *held = values_in[row * value_width + ((at - KEYED) / V * value_heads + head) * V + (at - KEYED) % V];
        }
    }
}

#define DELTA_CHUNKS(Arch, NAME, D, V, U, K, GATE)                                                                   \
    extern "C" __global__ void __launch_bounds__(2 * D, 2)                                                           \
        delta_prep_##NAME(const float* __restrict__ queries, const float* __restrict__ keys_in,                      \
                          const float* __restrict__ gates, const float* __restrict__ conv,                           \
                          const float* __restrict__ dt, const float* __restrict__ a,                                 \
                          const float* __restrict__ history, __half* __restrict__ keys, __half* __restrict__ mats,   \
                          float4* __restrict__ scalars, float2* __restrict__ ends, int key_heads, int value_heads,   \
                          int tokens, int query_width, int key_width, float eps, float least_decay) {                \
        delta_prep<Arch, D, V, U, K>(queries, keys_in, gates, conv, dt, a, history, keys, mats, scalars, ends,       \
                                     key_heads, value_heads, tokens, query_width, key_width, eps, least_decay);      \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(2 * V, 1)                                                           \
        delta_chunks_##NAME(const float* __restrict__ queries, const float* __restrict__ keys_in,                    \
                            const float* __restrict__ values_in, const float* __restrict__ output_gates,             \
                            const float* __restrict__ conv, const float* __restrict__ norm,                          \
                            const __half* __restrict__ keys, const __half* __restrict__ mats,                        \
                            const float4* __restrict__ scalars, const float2* __restrict__ ends,                     \
                            float* __restrict__ history, float* __restrict__ state, Written y,                       \
                            int key_heads, int value_heads, int tokens, int query_width, int key_width,              \
                            int value_width, int gate_width, float eps) {                                            \
        delta_chunks<Arch, D, V, U, K, GATE>(queries, keys_in, values_in, output_gates, conv, norm, keys, mats,      \
                                             scalars, ends, history, state, y, key_heads, value_heads, tokens,       \
                                             query_width, key_width, value_width, gate_width, eps);                  \
    }
