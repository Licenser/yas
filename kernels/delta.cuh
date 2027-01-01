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

// A token's decay at a head from its product `in`, the head's bias in it, by the head's `rate`.
__device__ __forceinline__ float decay_of(float in, float rate, float least_decay) {
    const float softplus = in > 20.0f ? in : log1pf(expf(in));
    return expf(fmaxf(softplus * rate, least_decay));
}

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

    // The SiLU of the taps' sum over the inputs so far and this token's, which joins them.
    __device__ __forceinline__ float convolve() {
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
        return __fdividef(sum, 1.0f + __expf(-sum));
    }

    // Moves its inputs so far, `apart` floats from one to the next, past the first `kept` tokens of the call before,
    // whose inputs lie from `inputs` on, `to_next` floats from a token's to the next's.
    __device__ __forceinline__ void take_back(int apart, const float* inputs, size_t to_next, int kept) {
        float after[K - 1];
#pragma unroll
        for (int i = 0; i < K - 1; ++i) {
            const int from = kept + i;
            after[i] = from < K - 1 ? held[from * apart] : inputs[(from - (K - 1)) * to_next];
        }
#pragma unroll
        for (int i = 0; i < K - 1; ++i) {
            window[i] = after[i];
        }
    }

    // Stores its inputs so far at `to`, `apart` floats from one to the next.
    __device__ __forceinline__ void store(float* to, int apart) const {
#pragma unroll
        for (int i = 0; i < K - 1; ++i) {
            to[i * apart] = window[i];
        }
    }
};

// What the channels of a layer's heads are convolved from: their rows, the floats from a token's to the next's, the
// taps and the inputs so far.
struct Convolved {
    const float *queries, *keys, *values, *conv;
    float* history;
    int key_heads, value_heads, query_width, key_width, value_width;

    // Channel `c` of value head `head` with its first token's input: the query's, then the keys', then the values'.
    template <int D, int V, int U, int K>
    __device__ __forceinline__ void load(Channel<K>& one, int c, int head) const {
        constexpr int KEYED = (1 + U) * D, ALL = CHANNELS<D, V, U>;
        const bool keyed = c < KEYED;
        const int kind = keyed ? c / D : (c - KEYED) / V, at = keyed ? c % D : (c - KEYED) % V;
        const int own = keyed ? (kind * key_heads + head % key_heads) * D + at : (kind * value_heads + head) * V + at;
        const size_t channel = keyed ? own : static_cast<size_t>(KEYED) * key_heads + own;
        one.in = !keyed ? values + own : kind == 0 ? queries + own : keys + (own - key_heads * D);
        one.width = !keyed ? value_width : kind == 0 ? query_width : key_width;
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
};

// Floats from a matrix's row to the next of its row group, and from the first to that of `row` and `column`: by rows,
// or with three updates a token by lines of 32 that a warp of `delta_scan` loads, 4 columns of each of 8 row groups.
template <int V, int U>
constexpr int MATRIX_ROW = U == 3 ? 32 : V;
template <int D, int V, int U>
__device__ __forceinline__ size_t matrix_at(int row, int column) {
    if constexpr (U == 3) {
        constexpr int ROWS = D / 8;
        static_assert(D % 8 == 0 && V % 4 == 0, "whole lines");
        return column / 4 * (4 * D) + row % ROWS * 32 + row / ROWS * 4 + column % 4;
    }
    return static_cast<size_t>(row) * V + column;
}

// Takes a thread's rows `m` of a column of a head's matrix through a token, and gives the column's output before its
// gate, in each lane of the warp that holds the column. The token's q and ks lie by row group in `keys`, a group's
// STRIDE floats past the one before's, and the parts of their squares in `squares`; `gated` holds its betas and the
// decay, `value(u)` gives the column's u-th value, `gains(u, delta)` takes what the column gains along the u-th key.
template <int U, int COLUMNS, int ROWS, int STRIDE, int FLOATS, int PARTS>
__device__ __forceinline__ float delta_token(float (&m)[ROWS], const float (&keys)[1 + U][FLOATS],
                                             const float (&squares)[1 + U][PARTS], const float (&gated)[U + 1],
                                             int group, float query_scale, float key_eps, const auto& value,
                                             const auto& gains) {
    const float by_q = query_scale * rsqrtf(sum_of<PARTS>(squares[0]) + key_eps);
    const float4* const q = reinterpret_cast<const float4*>(&keys[0][group * STRIDE]);
    const float decay = gated[U];
    float os[4] = {};
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float by_k = rsqrtf(sum_of<PARTS>(squares[1 + u]) + key_eps), beta = gated[u];
        const float4* const k = reinterpret_cast<const float4*>(&keys[1 + u][group * STRIDE]);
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
        const float delta = (value(u) - read) * beta * by_k;
        gains(u, delta);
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
    return lanes_sum<16, COLUMNS>((os[0] + os[1]) + (os[2] + os[3])) * by_q;
}

// Most tokens of the call before that a scan has room to take a head's state through again before its own.
constexpr int SCANNED_BACK = 7;

// The changes of a call's first tokens as a block takes a head's matrix through them: each token's keys by row group, a
// group's 4 floats past the one before's so that the groups' loads take other banks, the columns' gains, the decay.
template <int D, int V, int U, int GROUPS>
struct Replay {
    static constexpr int ROWS = D / GROUPS, STRIDE = ROWS + 4, KEY = GROUPS * STRIDE, GAINS = U * KEY;
    static constexpr int FLOATS = GAINS + U * V + 1, UPDATE = U * (D + V) + 1;

    // Has the block's `threads` threads stage the changes of `tokens` tokens, `change` the head's of the first of them
    // and `to_next` the floats to the next's; a barrier goes before `run`.
    static __device__ __forceinline__ void stage(float (*updates)[FLOATS], const float* __restrict__ change,
                                                 size_t to_next, int tokens, int threads) {
        for (int i = threadIdx.x; i < tokens * UPDATE; i += threads) {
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
// that many tokens, and before several tokens stored, for this call to be taken back to them.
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
    static_assert(U != 3 || GROUPS == 8, "row groups as `matrix_at` lays them");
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
    __shared__ __align__(16) float updates[SCANNED_BACK][Back::FLOATS];
    const int head = blockIdx.x, tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32, column = warp * COLUMNS + lane % COLUMNS, group = lane / COLUMNS;

    const Convolved from = {queries,   keys_in,     values_in,   conv,      history,
                            key_heads, value_heads, query_width, key_width, value_width};
    Channel<K> mine[PASSES] = {};
#pragma unroll
    for (int n = 0; n < PASSES; ++n) {
        const int c = tid + n * THREADS;
        if (c < ALL) {
            const bool keyed = c < KEYED;
            const int kind = keyed ? c / D : (c - KEYED) / V, at = keyed ? c % D : (c - KEYED) % V;
            from.template load<D, V, U, K>(mine[n], c, head);
            mine[n].kept = keyed ? &keys[0][kind][at / ROWS * STRIDE + at % ROWS] : &values[0][kind][at];
            mine[n].step = keyed ? (1 + U) * GROUPS * STRIDE : U * V;
        }
    }
    // The threads after the last channel's each work out a beta, the first of them the decay too.
    const int update = tid - ALL % THREADS;
    const bool gates_head = update >= 0 && update < U, decays = update == 0;
    const int beta_at = update * value_heads + head, decay_at = U * value_heads + head;
    const float bias = decays ? dt[head] : 0.0f, rate = decays ? a[head] : 0.0f;

    float* const matrix = state + static_cast<size_t>(head) * D * V + matrix_at<D, V, U>(group * ROWS, column);
    float m[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        m[r] = matrix[r * MATRIX_ROW<V, U>];
    }
    if (kept > 0) {
        const float* const change = changes + static_cast<size_t>(head) * CHANGE<D, V, U>;
        const size_t to_next = static_cast<size_t>(value_heads) * CHANGE<D, V, U>;
        Back::stage(updates, change, to_next, kept, THREADS);
#pragma unroll
        for (int n = 0; n < PASSES; ++n) {
            const int c = tid + n * THREADS;
            if (c < ALL) {
                mine[n].take_back(ALL, change + c, to_next, kept);
                if (tokens > 1) {
                    mine[n].store(mine[n].held, ALL);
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
    // TODO: round the outputs of several tokens at once by all warps: about 0.02 to 0.04 ms of a 4-token pass on an A40.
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
                const float h = one.convolve();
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
            const float decay = decay_of(decay_in + bias, rate, least_decay);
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
        const float ungated = delta_token<U, COLUMNS, ROWS, STRIDE>(
            m, keys[p], squares[p], gated[p], group, query_scale, key_eps, [&](int u) { return values[p][u][column]; },
            [&](int u, float delta) {
                if (keeps && writes) {
                    change[ALL + U * D + u * V + column] = delta;
                }
            });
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
            mine[n].store(changes != nullptr ? next_history + (mine[n].held - history) : mine[n].held, ALL);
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

// The kernel NAME in blocks of up to THREADS threads: the scan by the form of `delta_scan` that follows them.
#define DELTA_SCAN(NAME, THREADS, ...)                                                                               \
    extern "C" __global__ void __launch_bounds__(THREADS) NAME(                                                      \
        const float* __restrict__ queries, const float* __restrict__ keys, const float* __restrict__ values,         \
        const float* __restrict__ output_gates, const float* __restrict__ gates, const float* __restrict__ conv,     \
        const float* __restrict__ dt, const float* __restrict__ a, const float* __restrict__ norm,                   \
        float* __restrict__ history, float* __restrict__ state, float* __restrict__ y, int key_heads,                \
        int value_heads, int tokens, int query_width, int key_width, int value_width, int gate_width, float key_eps, \
        float eps, float least_decay, float* __restrict__ next_history, float* __restrict__ next_state,              \
        float* __restrict__ changes, uint8_t* __restrict__ rows, int kept) {                                         \
        __VA_ARGS__(queries, keys, values, output_gates, gates, conv, dt, a, norm, history, state, y, key_heads,     \
                    value_heads, tokens, query_width, key_width, value_width, gate_width, key_eps, eps, least_decay, \
                    next_history, next_state, changes, rows, kept);                                                  \
    }

DELTA_SCAN(delta_scan_16, 4 * 16, delta_scan<16, 16, 1, 4, 4, Gate::LAST>)
DELTA_SCAN(delta_scan_128, 4 * 128, delta_scan<128, 128, 1, 4, 4, Gate::LAST>)
DELTA_SCAN(delta_scan_128_64_3, 8 * 64, delta_scan<128, 64, 3, 4, 8, Gate::FIRST>)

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
    Back::stage(updates, change, to_next, tokens, THREADS);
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
    const size_t matrix = static_cast<size_t>(head) * D * V + matrix_at<D, V, U>(group * ROWS, column);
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
// TODO: time rows of their own bytes whose 16-byte chunks trade places by row, as `swizzled` in matrix.cuh does.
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

// Brings the inputs of a value head's chunks from `delta_prep` to the stages in `room`, a thread of THREADS its pieces:
// by copies, or through registers while the one stage is in use; the images only with HOLDS_KEYS, else once it is free.
template <Architecture Arch, int D, int U, int THREADS, bool HOLDS_KEYS>
struct ChunkInputs {
    static constexpr int L = STEPS<U>, ROWS = IMAGE_ROWS<U>, KEY_PIECES = D / 8, MAT_PIECES = L / 8;
    static constexpr int KEY_ROWS = THREADS / KEY_PIECES, KEYS_EACH = (ROWS * KEY_PIECES + THREADS - 1) / THREADS;
    static constexpr int MATS_EACH = (ROWS * MAT_PIECES + THREADS - 1) / THREADS;
    static constexpr int IMAGES = ROWS * KEY_ROW<D>, MATS = ROWS * MAT_ROW<U>;
    static_assert(THREADS % KEY_PIECES == 0 && L < THREADS, "whole rows of the images at once, and a thread a scalar");
    const __half *keys, *mats;
    const float4* scalars;
    const float2* ends;
    int key_heads, value_heads, head, thread;
    unsigned char* room;
    uint4 held[CHUNK_STAGES<Arch> == 1 ? KEYS_EACH + MATS_EACH + 1 : 1];
    float2 held_ends;

    // Calls `move` with each of the thread's pieces of chunk `c`: its number, where it goes, where it lies and whether
    // it is one; and `move_ends` with the places of the chunk's own scalars.
    __device__ __forceinline__ void each(int c, const auto& move, const auto& move_ends) const {
        unsigned char* const at = room + c % CHUNK_STAGES<Arch> * STAGE_BYTES<D, U>;
        const __half* const image = keys + (static_cast<size_t>(c) * key_heads + head % key_heads) * ROWS * D;
#pragma unroll
        for (int i = 0; i < KEYS_EACH; ++i) {
            const int r = i * KEY_ROWS + thread / KEY_PIECES, piece = thread % KEY_PIECES;
            move(i, at + r * KEY_ROW<D> + piece * 16, image + r * D + piece * 8, r < ROWS);
        }
        const size_t own = static_cast<size_t>(c) * value_heads + head;
        const __half* const mat = mats + own * ROWS * L;
#pragma unroll
        for (int i = 0; i < MATS_EACH; ++i) {
            const int p = i * THREADS + thread;
            move(KEYS_EACH + i, at + IMAGES + p / MAT_PIECES * MAT_ROW<U> + p % MAT_PIECES * 16, mat + p * 8,
                 p < ROWS * MAT_PIECES);
        }
        move(KEYS_EACH + MATS_EACH, at + IMAGES + MATS + 16 * thread, scalars + own * L + thread, thread < L);
        if (thread == L) {
            move_ends(at + IMAGES + MATS + 16 * L, ends + own);
        }
    }
    // Starts to copy chunk `c`'s to its stage.
    __device__ __forceinline__ void copy(int c) const {
        each(
            c,
            [](int, unsigned char* to, const void* from, bool on) {
                if (on) {
                    Arch::copy_16(to, from, 16);
                }
            },
            [](unsigned char* to, const float2* from) { Arch::copy_8(to, from); });
    }
    // `copy` by loops over the pieces: it leaves the walk after a first chunk more registers, and takes 4 to 7% off
    // `delta_chunks` for every chunk on an A40.
    __device__ __forceinline__ void copy_in_loops(int c) const {
        unsigned char* const at = room + c % CHUNK_STAGES<Arch> * STAGE_BYTES<D, U>;
        const __half* const image = keys + (static_cast<size_t>(c) * key_heads + head % key_heads) * ROWS * D;
        for (int p = thread; p < ROWS * KEY_PIECES; p += THREADS) {
            Arch::copy_16(at + p / KEY_PIECES * KEY_ROW<D> + p % KEY_PIECES * 16, image + p * 8, 16);
        }
        const size_t own = static_cast<size_t>(c) * value_heads + head;
        for (int p = thread; p < ROWS * MAT_PIECES; p += THREADS) {
            Arch::copy_16(at + IMAGES + p / MAT_PIECES * MAT_ROW<U> + p % MAT_PIECES * 16,
                          mats + own * ROWS * L + p * 8, 16);
        }
        if (thread < L) {
            Arch::copy_16(at + IMAGES + MATS + 16 * thread, scalars + own * L + thread, 16);
        } else if (thread == L) {
            Arch::copy_8(at + IMAGES + MATS + 16 * L, ends + own);
        }
    }
    // Whether the `i`-th piece waits in a register.
    __device__ __forceinline__ static bool holds(int i) { return HOLDS_KEYS || i >= KEYS_EACH; }
    // Starts to load those of chunk `c` that wait in registers.
    __device__ __forceinline__ void hold(int c) {
        each(
            c,
            [&](int i, unsigned char*, const void* from, bool on) {
                if (holds(i)) {
                    held[i] = on ? *static_cast<const uint4*>(from) : make_uint4(0, 0, 0, 0);
                }
            },
            [&](unsigned char*, const float2* from) { held_ends = *from; });
    }
    // Puts chunk `c`'s in its stage, those from registers and the rest.
    __device__ __forceinline__ void place(int c) const {
        each(
            c,
            [&](int i, unsigned char* to, const void* from, bool on) {
                if (on && holds(i)) {
                    *reinterpret_cast<uint4*>(to) = held[i];
                } else if (on) {
                    Arch::copy_16(to, from, 16);
                }
            },
            [&](unsigned char* to, const float2*) { *reinterpret_cast<float2*>(to) = held_ends; });
    }
};

// Brings a warp's raw value rows of a value head's chunks to `room`, a row a step, by copies or through registers: of
// each PIECES times 4 floats, 16 / PIECES apart from column `first` on.
template <Architecture Arch, int V, int U, int PIECES>
struct ChunkValues {
    static constexpr int EACH = PIECES * STEPS<U> / 32;
    const float* values;
    size_t width;
    int value_heads, head, tokens, first, lane;
    float* room;
    uint4 held[CHUNK_STAGES<Arch> == 1 ? EACH : 1];

    // The lane's `i`-th piece of chunk `c`, or none past the last token.
    __device__ __forceinline__ const float* piece(int c, int i) const {
        const int p = 32 * i + lane, step = p / PIECES, t = c * CHUNK<U> + step / U;
        const float* const row = values + t * width + (step % U * value_heads + head) * V + first;
        return t < tokens ? row + 16 / PIECES * (p % PIECES) : nullptr;
    }
    // Starts to copy chunk `c`'s to `room`.
    __device__ __forceinline__ void copy(int c) const {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const float* const from = piece(c, i);
            Arch::copy_16(room + 4 * (32 * i + lane), from ? from : values, from ? 16 : 0);
        }
    }
    // Starts to load chunk `c`'s into registers.
    __device__ __forceinline__ void hold(int c) {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const float* const from = piece(c, i);
            held[i] = from ? *reinterpret_cast<const uint4*>(from) : make_uint4(0, 0, 0, 0);
        }
    }
    // Puts those from registers in `room`.
    __device__ __forceinline__ void place() const {
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            *reinterpret_cast<uint4*>(room + 4 * (32 * i + lane)) = held[i];
        }
    }
};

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

    ChunkInputs<Arch, D, U, THREADS, false> inputs{keys, mats, scalars, ends, key_heads, value_heads, head, tid, room};
    ChunkValues<Arch, V, U, 4> rows{values_in, value_width, value_heads, head, tokens, 16 * warp, lane, values};

    float m[TILES][4];
    {
        const float* const matrix = state + static_cast<size_t>(head) * D * V;
#pragma unroll
        for (int n = 0; n < TILES; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                m[n][e] = matrix[matrix_at<D, V, U>(8 * n + 2 * tig + (e & 1), columns[e / 2])];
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
    inputs.copy_in_loops(0);
    rows.copy(0);
    Arch::copies_grouped();

    for (int c = 0; c < chunks; ++c) {
        const int t0 = c * C, n = min(C, tokens - t0);
        const unsigned char* const at = room + c % STAGES * STAGE;
        const float4* const step_scalars = reinterpret_cast<const float4*>(at + KEYS + MATS);
        Arch::copies_landed();
        __syncthreads();
        const float2 own = *reinterpret_cast<const float2*>(at + KEYS + MATS + 16 * L);
        // Where there is one stage, the next chunk's rows are loaded into registers while it is read.
        // TODO: written out in the walk, the same steps take Flash-Next's 7,168 tokens in 2,398 us for 2,478 (RTX 2080 Ti).
        const bool next = c + 1 < chunks;
        if (next) {
            if constexpr (STAGES > 1) {
                inputs.copy_in_loops(c + 1);
            } else {
                inputs.hold(c + 1);
                rows.hold(c + 1);
            }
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
        if (next) {
            if constexpr (STAGES > 1) {
                rows.copy(c + 1);
            } else {
                rows.place();
            }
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
        if (STAGES == 1 && next) {
            __syncthreads();
            inputs.place(c + 1);
        }
    }

    float* const matrix = state + static_cast<size_t>(head) * D * V;
#pragma unroll
    for (int n = 0; n < TILES; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            matrix[matrix_at<D, V, U>(8 * n + 2 * tig + (e & 1), columns[e / 2])] = m[n][e];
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

// The forms below split a value head's columns over blocks that all run at once, for GPUs with more multiprocessors
// than value heads. A warp holds 8 columns as accumulator tiles; warps 2 p and 2 p + 1 hold 16 neighbouring ones, one
// the first and third four of them and one the others, and share the scales of their f16 products.

// Shared memory of a `delta_walk` block: its stages, the columns' values by step, a pair of warps' sums of squares by
// token, and four magnitudes a warp.
template <Architecture Arch, int D, int U, int COLUMNS>
constexpr int WALK_BYTES = CHUNK_STAGES<Arch> * STAGE_BYTES<D, U> + COLUMNS * STEPS<U> * 4 +
                           COLUMNS / 16 * CHUNK<U> * 16 + COLUMNS / 8 * 16;

// Shared memory of a `delta_helped` block: its stages, the columns' values by step, two chunks' reads of the matrix by
// token, and four magnitudes a warp.
template <Architecture Arch, int D, int U, int COLUMNS>
constexpr int HELPED_BYTES = CHUNK_STAGES<Arch> * STAGE_BYTES<D, U> + COLUMNS * STEPS<U> * 4 +
                             2 * COLUMNS * CHUNK<U> * 4 + COLUMNS / 8 * 16;

// Waits for the 64 threads of the block's two warps that wait at its barrier `number`, from 1 on, and what a block
// does before its first.
#ifdef __HIP__
__device__ __forceinline__ void start_pair_barriers() { start_wave_barriers(); }
__device__ __forceinline__ void two_warps_sync(int number) { waves_sync(number, 2); }
#else
__device__ __forceinline__ void start_pair_barriers() {}
__device__ __forceinline__ void two_warps_sync(int number) {
    asm volatile("barrier.sync.aligned %0, 64;" ::"r"(number) : "memory");
}
#endif

// `h`, a lane's two columns of two rows of a product's 16 x 8 result in f16, as the B fragment of a next product.
__device__ __forceinline__ void as_right(const uint32_t (&h)[2], uint32_t (&b)[2]) {
    const int lane = threadIdx.x % 32, from = 8 * (lane % 4) + lane / 8;
    const uint32_t halves_of = lane / 4 % 2 ? 0x7632 : 0x5410;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t row = __shfl_sync(0xffffffffu, h[i], from), next = __shfl_sync(0xffffffffu, h[i], from + 4);
        b[i] = __byte_perm(row, next, halves_of);
    }
}

// The split B fragments of the 16 x 8 values that a warp holds as a product's result, times `up`.
__device__ __forceinline__ void split_right(const float (&c)[4], float up, uint32_t (&hi)[2], uint32_t (&lo)[2]) {
    uint32_t high[2], low[2];
    split(c[0] * up, c[1] * up, high[0], low[0]);
    split(c[2] * up, c[3] * up, high[1], low[1]);
    as_right(high, hi);
    as_right(low, lo);
}

// The largest magnitude of `tiles`, over the warp's lanes.
template <int N>
__device__ __forceinline__ float most_of(const float (&tiles)[N][4]) {
    float most = 0.0f;
#pragma unroll
    for (int n = 0; n < N; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            most = fmaxf(most, fabsf(tiles[n][e]));
        }
    }
    return warp_max(most);
}

// Has the warp's tiles `m` of its 8 columns hold those of `matrix`, or the other way round where `back`; `two` is the
// first of the lane's two columns.
template <int D, int V, int U>
__device__ __forceinline__ void move_tiles(float (&m)[D / 16][4], float* matrix, int two, bool back) {
    const int row = threadIdx.x % 32 / 4;
#pragma unroll
    for (int n = 0; n < D / 16; ++n) {
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
            float2& held = *reinterpret_cast<float2*>(matrix + matrix_at<D, V, U>(16 * n + row + 4 * e, two));
            if (back) {
                held = {m[n][e], m[n][e + 1]};
            } else {
                const float2 both = held;
                m[n][e] = both.x;
                m[n][e + 1] = both.y;
            }
        }
    }
}

// What the queries of the chunk staged at `at` read in the warp's columns, `qs`, and what its steps add, `d`, from the
// matrix `m` before it, times 2^`es` in its products, and the steps' values `v`; gives the largest magnitude of `d`.
// `joint` gives the larger of a magnitude of the warp's, by its number, and the other's of its pair.
template <Architecture Arch, int D, int U, typename Joint>
__device__ __forceinline__ float chunk_reads(const float (&m)[D / 16][4], const unsigned char* at, int es,
                                             const float (&v)[STEPS<U> / 16][4], const Joint& joint,
                                             float (&qs)[CHUNK<U> / 16][4], float (&d)[STEPS<U> / 16][4]) {
    constexpr int C = CHUNK<U>, L = STEPS<U>;
    const unsigned char* const mats = at + IMAGE_ROWS<U> * KEY_ROW<D>;
    const float4* const scalars = reinterpret_cast<const float4*>(mats + IMAGE_ROWS<U> * MAT_ROW<U>);
    const float grown = reinterpret_cast<const float2*>(scalars + L)->x;
    const int lane = threadIdx.x % 32, row = lane / 4;
    const int tile_row = 8 * (lane / 8 % 2) + lane % 8, tile_column = 8 * (lane / 16);

    // X and the queries' read of M0, from the matrix times 2^es and the images times IMAGE_SCALE.
    float x[L / 16][4] = {};
#pragma unroll
    for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            qs[nt][e] = 0.0f;
        }
    }
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        uint32_t hi[2], lo[2];
        split_right(m[kk], two_to(es), hi, lo);
#pragma unroll
        for (int nt = 0; nt < L / 16; ++nt) {
            const unsigned char* const from = at + (16 * nt + tile_row) * KEY_ROW<D> + 2 * (16 * kk + tile_column);
            uint32_t khi[4], klo[4];
            Arch::ldmatrix_x4(khi, from);
            Arch::ldmatrix_x4(klo, from + L * KEY_ROW<D>);
            Arch::mma_f16(x[nt], khi, hi[0], hi[1]);
            Arch::mma_f16(x[nt], klo, hi[0], hi[1]);
            Arch::mma_f16(x[nt], khi, lo[0], lo[1]);
            if (nt < C / 16) {
                uint32_t qhi[4];
                Arch::ldmatrix_x4(qhi, from + 2 * L * KEY_ROW<D>);
                Arch::mma_f16(qs[nt], qhi, hi[0], hi[1]);
            }
        }
    }

    // Y, in place of X.
    const float down = two_to(-es) / IMAGE_SCALE;
#pragma unroll
    for (int nt = 0; nt < L / 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float4 step = scalars[16 * nt + row + 8 * (e / 2)];
            x[nt][e] = step.x * (v[nt][e] - step.y * x[nt][e] * down);
            d[nt][e] = 0.0f;
        }
    }
    const int ey = scale_for(joint(1, most_of(x)));

    // D = Tm Y: Tm is zero above its diagonal, so 16 steps take no Y past their last.
#pragma unroll
    for (int ks = 0; ks < L / 16; ++ks) {
        uint32_t hi[2], lo[2];
        split_right(x[ks], two_to(ey), hi, lo);
#pragma unroll
        for (int nt = ks; nt < L / 16; ++nt) {
            const unsigned char* const from = mats + (16 * nt + tile_row) * MAT_ROW<U> + 2 * (16 * ks + tile_column);
            uint32_t thi[4], tlo[4];
            Arch::ldmatrix_x4(thi, from);
            Arch::ldmatrix_x4(tlo, from + L * MAT_ROW<U>);
            Arch::mma_f16(d[nt], thi, hi[0], hi[1]);
            Arch::mma_f16(d[nt], tlo, hi[0], hi[1]);
            Arch::mma_f16(d[nt], thi, lo[0], lo[1]);
        }
    }
    const float d_down = two_to(-ey) * grown;
#pragma unroll
    for (int nt = 0; nt < L / 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            d[nt][e] *= d_down;
        }
    }
    const float d_most = joint(2, most_of(d));

    // What the queries read: of M0, and P D on one pass; 16 tokens read the steps up to the last of their own.
    const float up = two_to(scale_for(d_most)), pd_down = two_to(-scale_for(d_most)) / IMAGE_SCALE;
    float pd[C / 16][4] = {};
#pragma unroll
    for (int ks = 0; ks < L / 16; ++ks) {
        const uint32_t h[2] = {halves(d[ks][0] * up, d[ks][1] * up), halves(d[ks][2] * up, d[ks][3] * up)};
        uint32_t hi[2];
        as_right(h, hi);
#pragma unroll
        for (int nt = ks / U; nt < C / 16; ++nt) {
            uint32_t phi[4];
            Arch::ldmatrix_x4(phi, mats + (2 * L + 16 * nt + tile_row) * MAT_ROW<U> + 2 * (16 * ks + tile_column));
            Arch::mma_f16(pd[nt], phi, hi[0], hi[1]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float decay = scalars[(16 * nt + row + 8 * (e / 2)) * U].y;
            qs[nt][e] = decay * qs[nt][e] * down + pd[nt][e] * pd_down;
        }
    }
    return d_most;
}

// Takes the matrix `m` past the chunk staged at `at`, whose steps add `d`, `d_most` its largest magnitude over the
// pair: M = e^G_L M0 + K^T (e^(G_L - G) D), the matrix times 2^(ed + 8) while the product adds to it.
template <Architecture Arch, int D, int U>
__device__ __forceinline__ void chunk_updates(float (&m)[D / 16][4], const unsigned char* at,
                                              float (&d)[STEPS<U> / 16][4], float d_most) {
    constexpr int L = STEPS<U>;
    const float4* const scalars =
        reinterpret_cast<const float4*>(at + IMAGE_ROWS<U> * (KEY_ROW<D> + MAT_ROW<U>));
    const int lane = threadIdx.x % 32, row = lane / 4, ed = scale_for(d_most);
    float lift = reinterpret_cast<const float2*>(scalars + L)->y;
    if (d_most > 0.0f) {
        lift *= two_to(ed) * IMAGE_SCALE;
    }
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            m[kk][e] *= lift;
        }
    }
    if (d_most > 0.0f) {
#pragma unroll
        for (int nt = 0; nt < L / 16; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                d[nt][e] *= scalars[16 * nt + row + 8 * (e / 2)].z;
            }
        }
        const int step = 8 * (lane / 16) + lane % 8, dim = 8 * (lane / 8 % 2);
#pragma unroll
        for (int ks = 0; ks < L / 16; ++ks) {
            uint32_t hi[2], lo[2];
            split_right(d[ks], two_to(ed), hi, lo);
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                const unsigned char* const from = at + (16 * ks + step) * KEY_ROW<D> + 2 * (16 * kk + dim);
                uint32_t khi[4], klo[4];
                Arch::ldmatrix_x4_trans(khi, from);
                Arch::ldmatrix_x4_trans(klo, from + L * KEY_ROW<D>);
                Arch::mma_f16(m[kk], khi, hi[0], hi[1]);
                Arch::mma_f16(m[kk], klo, hi[0], hi[1]);
                Arch::mma_f16(m[kk], khi, lo[0], lo[1]);
            }
        }
        const float drop = two_to(-ed) / IMAGE_SCALE;
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                m[kk][e] *= drop;
            }
        }
    }
}

// Leaves the history of `head` after `tokens` tokens, their last K - 1 rows, by a block whose columns start at `first`:
// its values' of each thread's `column`, and by the head's first block the queries' and keys'.
template <int D, int V, int U, int K, int THREADS>
__device__ __forceinline__ void leave_history(float* __restrict__ history, const float* __restrict__ queries,
                                              const float* __restrict__ keys_in, const float* __restrict__ values_in,
                                              int head, int key, int key_heads, int value_heads, int tokens,
                                              size_t query_width, size_t key_width, size_t value_width, int first,
                                              int column) {
    constexpr int ALL = CHANNELS<D, V, U>, KEYED = (1 + U) * D;
    float* const own = history + static_cast<size_t>(head) * (K - 1) * ALL;
    const int lane = threadIdx.x % 32;
    if (lane < 8 * (K - 1)) {
        const size_t tap = lane / 8, last = tokens - (K - 1) + tap;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            own[tap * ALL + KEYED + u * V + column] =
                values_in[last * value_width + (u * value_heads + head) * V + column];
        }
    }
    if (first == 0) {
        for (int i = threadIdx.x; i < (K - 1) * KEYED; i += THREADS) {
            const int tap = i / KEYED, c = i % KEYED;
            const size_t last = tokens - (K - 1) + tap;
            own[tap * ALL + c] = c < D ? queries[last * query_width + key * D + c]
                                       : keys_in[last * key_width + ((c / D - 1) * key_heads + key) * D + c % D];
        }
    }
}

// A sum of squares with the number of the chunk it is of, which a block posts to those that hold the head's other
// columns. A chunk's lie by value head, token and 16 columns, after those of the chunk whose number has the other
// parity; the numbers go on from call to call, so none of an earlier one passes for this one's.
struct Posted {
    float sum;
    uint32_t chunk;
};

// Posts `value`, seen by all blocks as a whole.
__device__ __forceinline__ void post(Posted* at, Posted value) {
    const uint64_t bits = static_cast<uint64_t>(value.chunk) << 32 | __float_as_uint(value.sum);
#ifdef __HIP__
    hip_store_relaxed(reinterpret_cast<uint64_t*>(at), bits);
#else
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(at), "l"(bits) : "memory");
#endif
}

// The sum over a head's V columns of the V / 16 sums from `at` on, once all are of chunk `chunk`, in each lane of a
// group of V / 32.
template <int V>
__device__ __forceinline__ float posted(const Posted* at, uint32_t chunk) {
    at += threadIdx.x % (V / 32) * 2;
    uint64_t a, b;
    do {
#ifdef __HIP__
        a = hip_load_relaxed(reinterpret_cast<const uint64_t*>(at));
        b = hip_load_relaxed(reinterpret_cast<const uint64_t*>(at + 1));
#else
        asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(at) : "memory");
#endif
    } while (static_cast<uint32_t>(a >> 32) != chunk || static_cast<uint32_t>(b >> 32) != chunk);
    float sum = __uint_as_float(static_cast<uint32_t>(a)) + __uint_as_float(static_cast<uint32_t>(b));
#pragma unroll
    for (int offset = 1; offset < V / 32; offset *= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    return sum;
}

// Where chunk `number` posts the sums of `head`.
template <int V, int U>
__device__ __forceinline__ Posted* posts_of(Posted* sums, uint32_t number, int head, int value_heads) {
    return sums + (static_cast<size_t>(number % 2) * value_heads + head) * CHUNK<U> * (V / 16);
}

// The number of the last chunk of the call before, the later of the two that the block's own first sums stand at.
template <int V, int U>
__device__ __forceinline__ uint32_t last_posted(Posted* sums, int head, int value_heads, int first) {
    const uint32_t even = posts_of<V, U>(sums, 0, head, value_heads)[first / 16].chunk;
    const uint32_t odd = posts_of<V, U>(sums, 1, head, value_heads)[first / 16].chunk;
    return static_cast<int32_t>(even - odd) > 0 ? even : odd;
}

// A sequence's tokens in chunks as `delta_chunks` takes them, to its bits, for a net that gates last: a block takes
// COLUMNS of a value head's columns, a warp 8, and each chunk the head's blocks norm its outputs by the sums they post.
template <Architecture Arch, int D, int V, int U, int K, int COLUMNS>
__device__ __forceinline__ void delta_walk(const float* __restrict__ queries, const float* __restrict__ keys_in,
                                           const float* __restrict__ values_in,
                                           const float* __restrict__ output_gates, const float* __restrict__ conv,
                                           const float* __restrict__ norm, const __half* __restrict__ keys,
                                           const __half* __restrict__ mats, const float4* __restrict__ scalars,
                                           const float2* __restrict__ ends, float* __restrict__ history,
                                           float* __restrict__ state, Written y, int key_heads, int value_heads,
                                           int tokens, size_t query_width, size_t key_width, size_t value_width,
                                           size_t gate_width, float eps, Posted* sums) {
    constexpr int C = CHUNK<U>, L = STEPS<U>, PART = C / 4, WARPS = COLUMNS / 8, THREADS = 32 * WARPS;
    constexpr int ALL = CHANNELS<D, V, U>, KEYED = (1 + U) * D;
    constexpr int IMAGES = IMAGE_ROWS<U> * KEY_ROW<D>, MATS = IMAGE_ROWS<U> * MAT_ROW<U>;
    constexpr int STAGE = STAGE_BYTES<D, U>, STAGES = CHUNK_STAGES<Arch>;
    static_assert(C % 16 == 0 && L < THREADS && PART >= K - 1 && WARPS % 2 == 0, "tiles, and a thread a scalar");
    static_assert(V % COLUMNS == 0, "blocks of one head");
    extern __shared__ __align__(16) unsigned char room[];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, row = lane / 4, pair = 2 * (lane % 4);
    const int head = blockIdx.x / (V / COLUMNS), key = head % key_heads, first = blockIdx.x % (V / COLUMNS) * COLUMNS;
    // The first of the warp's columns, the thread's of the convolution, and the first of its two of the products.
    const int column0 = first + 16 * (warp / 2) + 4 * (warp % 2), quarter = lane / 8;
    const int column = column0 + lane % 8 + lane % 8 / 4 * 4, two = column0 + pair + pair / 4 * 4;
    const int chunks = (tokens + C - 1) / C;
    float* const values = reinterpret_cast<float*>(room + STAGES * STAGE) + warp * L * 8;
    float2* const halves_of = reinterpret_cast<float2*>(room + STAGES * STAGE + COLUMNS * L * 4) + warp / 2 * C * 2;
    float* const mosts = reinterpret_cast<float*>(room + STAGES * STAGE + COLUMNS * L * 4 + COLUMNS / 16 * C * 16);

    ChunkInputs<Arch, D, U, THREADS, true> inputs{keys, mats, scalars, ends, key_heads, value_heads, head, tid, room};
    ChunkValues<Arch, V, U, 2> rows{values_in, value_width, value_heads, head, tokens, column0, lane, values};
    // Shows the warp's magnitude `most` of kind `kind` to its pair, whose larger one `larger` gives a barrier later.
    const auto show = [&](int kind, float most) {
        if (lane == 0) {
            mosts[4 * warp + kind] = most;
        }
    };
    const auto larger = [&](int kind, float most) { return fmaxf(most, mosts[4 * (warp ^ 1) + kind]); };
    const auto joint = [&](int kind, float most) {
        show(kind, most);
        two_warps_sync(1 + warp / 2);
        return larger(kind, most);
    };

    start_pair_barriers();
    float m[D / 16][4];
    float* const matrix = state + static_cast<size_t>(head) * D * V;
    move_tiles<D, V, U>(m, matrix, two, false);
    // Lane l convolves value column l % 8 of every update over the chunk's tokens PART * (l / 8) on.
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
    const float scale[2] = {norm[two], norm[two + 1]};
    const uint32_t before = last_posted<V, U>(sums, head, value_heads, first);
    inputs.copy_in_loops(0);
    rows.copy(0);
    Arch::copies_grouped();

    for (int c = 0; c < chunks; ++c) {
        const int t0 = c * C, n = min(C, tokens - t0);
        const uint32_t number = before + 1 + c;
        const unsigned char* const at = room + c % STAGES * STAGE;
        const float m_most = most_of(m);
        show(0, m_most);
        Arch::copies_landed();
        __syncthreads();
        const int es = scale_for(larger(0, m_most));
        // Where there is one stage, the next chunk's rows are loaded into registers while it is read.
        // TODO: find what 24 tokens pay for it: 22.9 us for 21.9 without, 48 tokens 36.8 for 36.3 (Qwen4-35B, RTX 2080 Ti).
        const bool next = c + 1 < chunks;
        if (next) {
            if constexpr (STAGES > 1) {
                inputs.copy(c + 1);
            } else {
                rows.hold(c + 1);
            }
        }

        // The values convolved in place, then read in the layout of the products.
        {
            float x[U][PART], earlier[U][K - 1];
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int i = 0; i < PART; ++i) {
                    x[u][i] = values[((PART * quarter + i) * U + u) * 8 + lane % 8];
                }
#pragma unroll
                for (int i = 0; i < K - 1; ++i) {
                    earlier[u][i] = quarter == 0 ? window[u][i]
                                                 : values[((PART * quarter - (K - 1) + i) * U + u) * 8 + lane % 8];
                }
            }
            __syncwarp();
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int i = 0; i < PART; ++i) {
                    float sum = w[u][K - 1] * x[u][i];
#pragma unroll
                    for (int j = 0; j < K - 1; ++j) {
                        sum = fmaf(w[u][j], i + j >= K - 1 ? x[u][i + j - (K - 1)] : earlier[u][i + j], sum);
                    }
                    values[((PART * quarter + i) * U + u) * 8 + lane % 8] = __fdividef(sum, 1.0f + __expf(-sum));
                }
#pragma unroll
                for (int i = 0; i < K - 1; ++i) {
                    window[u][i] = __shfl_sync(0xffffffffu, x[u][PART - (K - 1) + i], 24 + lane % 8);
                }
            }
        }
        __syncwarp();
        float v[L / 16][4];
#pragma unroll
        for (int nt = 0; nt < L / 16; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                const float2 both = *reinterpret_cast<const float2*>(values + (16 * nt + row + 4 * e) * 8 + pair);
                v[nt][e] = both.x;
                v[nt][e + 1] = both.y;
            }
        }
        __syncwarp();
        if (next) {
            if constexpr (STAGES > 1) {
                rows.copy(c + 1);
            } else {
                rows.place();
            }
        }
        Arch::copies_grouped();

        // The output gates of the lane's outputs.
        float z[C / 16][4];
#pragma unroll
        for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = 16 * nt + row + 8 * (e / 2);
                z[nt][e] = t < n ? output_gates[(t0 + t) * gate_width + head * V + two + e % 2] : 0.0f;
            }
        }
        float qs[C / 16][4], d[L / 16][4];
        const float d_most = chunk_reads<Arch, D, U>(m, at, es, v, joint, qs, d);
        if (STAGES == 1 && next) {
            inputs.hold(c + 1);
        }

        // Each token's squares summed over the pair's 16 columns: those 8 apart, then 4, 2 and 1 apart.
        float squares[C / 16][4];
#pragma unroll
        for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float other = __shfl_xor_sync(0xffffffffu, qs[nt][e], 2);
                squares[nt][e] = fmaf(qs[nt][e], qs[nt][e], other * other);
            }
            if (warp % 2 == 1 && lane % 4 < 2) {
#pragma unroll
                for (int e = 0; e < 4; e += 2) {
                    halves_of[(16 * nt + row + 4 * e) * 2 + lane % 4] = {squares[nt][e], squares[nt][e + 1]};
                }
            }
        }
        two_warps_sync(1 + warp / 2);
        Posted* const posts = posts_of<V, U>(sums, number, head, value_heads);
        if (warp % 2 == 0) {
#pragma unroll
            for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; e += 2) {
                    const int t = 16 * nt + row + 4 * e;
                    const float2 others = halves_of[t * 2 + lane % 2];
                    float a = squares[nt][e] + others.x, b = squares[nt][e + 1] + others.y;
                    a += __shfl_xor_sync(0xffffffffu, a, 1);
                    b += __shfl_xor_sync(0xffffffffu, b, 1);
                    if (lane % 4 == 0) {
                        post(posts + t * (V / 16) + column0 / 16, {a + b, number});
                    }
                }
            }
        }
        chunk_updates<Arch, D, U>(m, at, d, d_most);

        // Each token's output normed over the head's columns, once all of them are posted.
#pragma unroll
        for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                const int t = 16 * nt + row + 4 * e;
                const float sum = posted<V>(posts + t * (V / 16), number);
                if (t < n) {
                    const float by = rsqrtf(sum / V + eps);
                    y.put_pair(((t0 + t) * static_cast<size_t>(value_heads) + head) * V + two,
                               qs[nt][e] * by * scale[0] * sigmoid_of(z[nt][e]),
                               qs[nt][e + 1] * by * scale[1] * sigmoid_of(z[nt][e + 1]));
                }
            }
        }
        if (STAGES == 1 && next) {
            __syncthreads();
            inputs.place(c + 1);
        }
    }

    move_tiles<D, V, U>(m, matrix, two, true);
    leave_history<D, V, U, K, THREADS>(history, queries, keys_in, values_in, head, key, key_heads, value_heads, tokens,
                                       query_width, key_width, value_width, first, column);
}

// `delta_walk` for a net that gates first, in blocks whose first COLUMNS / 8 warps go through the chunks and are helped
// by as many: these stage the next chunk's inputs, convolve its values and write the outputs of the one before.
template <Architecture Arch, int D, int V, int U, int K, int COLUMNS>
__device__ __forceinline__ void delta_helped(
    const float* __restrict__ queries, const float* __restrict__ keys_in, const float* __restrict__ values_in,
    const float* __restrict__ output_gates, const float* __restrict__ conv, const float* __restrict__ norm,
    const __half* __restrict__ keys, const __half* __restrict__ mats, const float4* __restrict__ scalars,
    const float2* __restrict__ ends, float* __restrict__ history, float* __restrict__ state, Written y, int key_heads,
    int value_heads, int tokens, size_t query_width, size_t key_width, size_t value_width, size_t gate_width, float eps,
    Posted* sums) {
    constexpr int C = CHUNK<U>, L = STEPS<U>, PART = C / 4, TURNS = C / 16, WARPS = COLUMNS / 8, THREADS = 32 * WARPS;
    constexpr int ALL = CHANNELS<D, V, U>, KEYED = (1 + U) * D;
    constexpr int IMAGES = IMAGE_ROWS<U> * KEY_ROW<D>, MATS = IMAGE_ROWS<U> * MAT_ROW<U>;
    constexpr int STAGE = STAGE_BYTES<D, U>, STAGES = CHUNK_STAGES<Arch>;
    static_assert(C % 16 == 0 && L < THREADS && PART >= K - 1 && WARPS % 2 == 0, "tiles, and a thread a scalar");
    static_assert(V % COLUMNS == 0, "blocks of one head");
    extern __shared__ __align__(16) unsigned char room[];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32 % WARPS, row = lane / 4, pair = 2 * (lane % 4);
    const int head = blockIdx.x / (V / COLUMNS), key = head % key_heads, first = blockIdx.x % (V / COLUMNS) * COLUMNS;
    // The first column of the warp's pair, the thread's of the convolution, and the first of its two of the products.
    const int column0 = first + 16 * (warp / 2), quarter = lane / 8;
    const int column = column0 + 4 * (warp % 2) + lane % 8 + lane % 8 / 4 * 4;
    const int two = column0 + 4 * (warp % 2) + pair + pair / 4 * 4;
    const int chunks = (tokens + C - 1) / C;
    // The warp's convolved values by step, its pair's reads of the matrix in two chunks by token, and the magnitudes.
    float* const values = reinterpret_cast<float*>(room + STAGES * STAGE) + warp * L * 8;
    float* const reads = reinterpret_cast<float*>(room + STAGES * STAGE + COLUMNS * L * 4) + warp / 2 * C * 16;
    float* const mosts = reinterpret_cast<float*>(room + STAGES * STAGE + COLUMNS * L * 4 + 2 * COLUMNS * C * 4);
    // Waits for the warp that takes this one's values or gives it them.
    const auto hand_sync = [&] { two_warps_sync(1 + WARPS / 2 + warp); };

    start_pair_barriers();
    if (threadIdx.x / 32 >= WARPS) {
        const int helper = threadIdx.x - THREADS;
        // Where there is one stage, a chunk's inputs wait in registers for it.
        ChunkInputs<Arch, D, U, THREADS, true> inputs{keys,        mats, scalars, ends, key_heads,
                                                      value_heads, head, helper,  room};
        const auto fetch = [&](int c) {
            if constexpr (STAGES > 1) {
                inputs.copy(c);
                Arch::copies_grouped();
            } else {
                inputs.hold(c);
            }
        };

        // Lane l convolves value column l % 8 of every update over the chunk's tokens PART * (l / 8) on.
        float w[U][K], window[U][K - 1], x[U][PART];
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
        const auto load_values = [&](int c) {
#pragma unroll
            for (int i = 0; i < PART; ++i) {
                const int t = c * C + PART * quarter + i;
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    x[u][i] = t < tokens ? values_in[t * value_width + (u * value_heads + head) * V + column] : 0.0f;
                }
            }
        };
        const auto convolve = [&] {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                float earlier[K - 1], sum[PART];
#pragma unroll
                for (int i = 0; i < K - 1; ++i) {
                    const float last = __shfl_sync(0xffffffffu, x[u][PART - (K - 1) + i], (lane + 24) % 32);
                    earlier[i] = quarter == 0 ? window[u][i] : last;
                    window[u][i] = last;
                }
#pragma unroll
                for (int i = 0; i < PART; ++i) {
                    sum[i] = w[u][K - 1] * x[u][i];
#pragma unroll
                    for (int j = 0; j < K - 1; ++j) {
                        sum[i] = fmaf(w[u][j], i + j >= K - 1 ? x[u][i + j - (K - 1)] : earlier[i + j], sum[i]);
                    }
                }
#pragma unroll
                for (int i = 0; i < PART; ++i) {
                    x[u][i] = __fdividef(sum[i], 1.0f + __expf(-sum[i]));
                }
            }
        };
        const auto put_values = [&] {
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int i = 0; i < PART; ++i) {
                    values[((PART * quarter + i) * U + u) * 8 + lane % 8] = x[u][i];
                }
            }
        };

        // The outputs: lanes 4 r on hold those of token 8 (warp % 2) + r, or 16 further on, in columns `of_head`, the
        // next, and 8 further on.
        const int token0 = 8 * (warp % 2) + row, of_head = column0 + pair;
        const float* const norms = norm + head * V + of_head;
        const float scale[4] = {norms[0], norms[1], norms[8], norms[9]};
        float z[TURNS][4], o[TURNS][4];
        const auto load_gates = [&](int c) {
#pragma unroll
            for (int n = 0; n < TURNS; ++n) {
                const int t = c * C + 16 * n + token0;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    z[n][e] = t < tokens ? output_gates[t * gate_width + head * V + of_head + e % 2 + e / 2 * 8] : 0.0f;
                }
            }
        };
        const auto gate_and_post = [&](int c, uint32_t number) {
            Posted* const posts = posts_of<V, U>(sums, number, head, value_heads);
#pragma unroll
            for (int n = 0; n < TURNS; ++n) {
                const int t = 16 * n + token0;
                const float2* const from = reinterpret_cast<const float2*>(reads + c % 2 * COLUMNS * C + t * 16 + pair);
                const float2 low = from[0], high = from[4];
                o[n][0] = low.x, o[n][1] = low.y, o[n][2] = high.x, o[n][3] = high.y;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    o[n][e] *= __fdividef(z[n][e], 1.0f + __expf(-z[n][e]));
                }
                // The squares of the pair's 16 columns: those 8 apart, then 4, 2 and 1 apart.
                float a = fmaf(o[n][0], o[n][0], o[n][2] * o[n][2]), b = fmaf(o[n][1], o[n][1], o[n][3] * o[n][3]);
#pragma unroll
                for (int offset = 2; offset > 0; offset /= 2) {
                    a += __shfl_xor_sync(0xffffffffu, a, offset);
                    b += __shfl_xor_sync(0xffffffffu, b, offset);
                }
                if (lane % 4 == 0) {
                    post(posts + t * (V / 16) + column0 / 16, {a + b, number});
                }
            }
        };
        const auto put_outputs = [&](int c, uint32_t number) {
            const Posted* const posts = posts_of<V, U>(sums, number, head, value_heads);
#pragma unroll
            for (int n = 0; n < TURNS; ++n) {
                const int t = 16 * n + token0;
                const float sum = posted<V>(posts + t * (V / 16), number);
                if (c * C + t < tokens) {
                    const float by = rsqrtf(sum / V + eps);
                    const size_t to = (static_cast<size_t>(c * C + t) * value_heads + head) * V + of_head;
                    y.put_pair(to, o[n][0] * by * scale[0], o[n][1] * by * scale[1]);
                    y.put_pair(to + 8, o[n][2] * by * scale[2], o[n][3] * by * scale[3]);
                }
            }
        };

        const uint32_t before = last_posted<V, U>(sums, head, value_heads, first);
        fetch(0);
        load_values(0);
        convolve();
        put_values();
        if (STAGES == 1) {
            inputs.place(0);
        }
        for (int c = 0; c <= chunks; ++c) {
            Arch::copies_landed();
            __syncthreads();
            const bool next = c + 1 < chunks;
            if (next) {
                fetch(c + 1);
                load_values(c + 1);
            }
            if (c > 0) {
                gate_and_post(c - 1, before + c);
            }
            if (next) {
                convolve();
            }
            if (c < chunks) {
                load_gates(c);
                hand_sync();
            }
            if (next) {
                put_values();
            }
            if (c > 0) {
                put_outputs(c - 1, before + c);
            }
            if (STAGES == 1 && next) {
                __syncthreads();
                inputs.place(c + 1);
            }
        }
        return;
    }

    // Shows the warp's magnitude `most` of kind `kind` to its pair, whose larger one `larger` gives a barrier later.
    const auto show = [&](int kind, float most) {
        if (lane == 0) {
            mosts[4 * warp + kind] = most;
        }
    };
    const auto larger = [&](int kind, float most) { return fmaxf(most, mosts[4 * (warp ^ 1) + kind]); };
    const auto joint = [&](int kind, float most) {
        show(kind, most);
        two_warps_sync(1 + warp / 2);
        return larger(kind, most);
    };
    float m[D / 16][4];
    float* const matrix = state + static_cast<size_t>(head) * D * V;
    move_tiles<D, V, U>(m, matrix, two, false);
    for (int c = 0; c < chunks; ++c) {
        const unsigned char* const at = room + c % STAGES * STAGE;
        const float m_most = most_of(m);
        show(0, m_most);
        __syncthreads();
        const int es = scale_for(larger(0, m_most));
        float v[L / 16][4], qs[C / 16][4], d[L / 16][4];
#pragma unroll
        for (int nt = 0; nt < L / 16; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                const float2 both = *reinterpret_cast<const float2*>(values + (16 * nt + row + 4 * e) * 8 + pair);
                v[nt][e] = both.x;
                v[nt][e + 1] = both.y;
            }
        }
        hand_sync();
        const float d_most = chunk_reads<Arch, D, U>(m, at, es, v, joint, qs, d);
#pragma unroll
        for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                float* const to = reads + c % 2 * COLUMNS * C + (16 * nt + row + 4 * e) * 16 + two % 16;
                *reinterpret_cast<float2*>(to) = {qs[nt][e], qs[nt][e + 1]};
            }
        }
        chunk_updates<Arch, D, U>(m, at, d, d_most);
        if (STAGES == 1 && c + 1 < chunks) {
            __syncthreads();
        }
    }
    __syncthreads();
    move_tiles<D, V, U>(m, matrix, two, true);
    leave_history<D, V, U, K, THREADS>(history, queries, keys_in, values_in, head, key, key_heads, value_heads, tokens,
                                       query_width, key_width, value_width, first, column);
}

// The kernel of FORM, `delta_walk` or `delta_helped`, in blocks of THREADS threads.
#define DELTA_WALK(Arch, NAME, FORM, THREADS, D, V, U, K, COLUMNS)                                                   \
    extern "C" __global__ void __launch_bounds__(THREADS, 1) delta_walk_##NAME(                                      \
        const float* __restrict__ queries, const float* __restrict__ keys_in, const float* __restrict__ values_in,   \
        const float* __restrict__ output_gates, const float* __restrict__ conv, const float* __restrict__ norm,      \
        const __half* __restrict__ keys, const __half* __restrict__ mats, const float4* __restrict__ scalars,        \
        const float2* __restrict__ ends, float* __restrict__ history, float* __restrict__ state, Written y,          \
        int key_heads, int value_heads, int tokens, int query_width, int key_width, int value_width, int gate_width, \
        float eps, Posted* sums) {                                                                                   \
        FORM<Arch, D, V, U, K, COLUMNS>(queries, keys_in, values_in, output_gates, conv, norm, keys, mats, scalars,  \
                                        ends, history, state, y, key_heads, value_heads, tokens, query_width,        \
                                        key_width, value_width, gate_width, eps, sums);                              \
    }
