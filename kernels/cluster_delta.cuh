// A few tokens of the gated delta net with each value head shared by a cluster of blocks, for the architectures that
// have them.
//
// Derived from Aether's `gdn_window.cu`, which is Basalt's file, under the MIT licences in `third_party/aether/LICENSE`
// and `third_party/basalt/LICENSE`.

#pragma once

#include "architecture.cuh"
#include "delta.cuh"

// Most tokens of a call that a cluster takes, delta.rs's `STEP`.
constexpr int CLUSTERED_TOKENS = 16;

// `delta_scan` of value head `blockIdx.y` by the cluster of `gridDim.x` blocks that this one is in, to the same bits:
// each takes as many columns of the matrix, whole groups of 32, and convolves the head's queries and keys itself. The
// blocks give each other their outputs' squares, by which all outputs are normed after the last token.
// TODO: take a head's 64 columns in four blocks too, which would round an int8 group in two.
template <Architecture Arch, int D, int V, int U, int K, int GROUPS, Gate GATE>
__device__ __forceinline__ void delta_scan_in_cluster(
    const float* __restrict__ queries, const float* __restrict__ keys_in, const float* __restrict__ values_in,
    const float* __restrict__ output_gates, const float* __restrict__ gates, const float* __restrict__ conv,
    const float* __restrict__ dt, const float* __restrict__ a, const float* __restrict__ norm,
    float* __restrict__ history, float* __restrict__ state, float* __restrict__ y, int key_heads, int value_heads,
    int tokens, int query_width, int key_width, int value_width, int gate_width, float key_eps, float eps,
    float least_decay, float* __restrict__ next_history, float* __restrict__ next_state,
    float* __restrict__ changes, uint8_t* __restrict__ rows, int kept) {
    constexpr int ROWS = D / GROUPS, COLUMNS = 32 / GROUPS, WARPS = V / COLUMNS, PARTS = D / 32, STRIDE = ROWS + 4;
    constexpr int ALL = CHANNELS<D, V, U>, KEYED = (1 + U) * D;
    // The threads of the smallest block, which has 32 columns, and the most channels that a thread convolves in any.
    constexpr int FEWEST = GROUPS * 32, PASSES = (KEYED + U * 32 + FEWEST - 1) / FEWEST;
    static_assert(D % 32 == 0 && V % 32 == 0, "whole warps of a head, and whole int8 groups");
    static_assert((KEYED + U * 32) % FEWEST + U <= FEWEST, "threads left for the gates");
    static_assert(V / 32 <= COLUMNS, "a lane of the first row group to tell each block of a warp's squares");
    // As those of `delta_scan`, the values the block's own.
    __shared__ __align__(16) float keys[2][1 + U][GROUPS * STRIDE];
    __shared__ float values[2][U][V];
    __shared__ __align__(16) float squares[2][1 + U][PARTS];
    __shared__ float gated[2][U + 1];
    using Back = Replay<D, V, U, GROUPS>;
    __shared__ __align__(16) float updates[SCANNED_BACK][Back::FLOATS];
    // Each token's outputs in the block's columns, what gates them last, and the squares of the whole head's by warps.
    __shared__ float outputs[CLUSTERED_TOKENS][V], gates_last[GATE == Gate::LAST ? CLUSTERED_TOKENS : 1][V];
    __shared__ __align__(16) float output_squares[CLUSTERED_TOKENS][WARPS];
    const int blocks = gridDim.x, part = blockIdx.x, head = blockIdx.y, threads = blockDim.x, tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32, group = lane / COLUMNS;
    const int own = V / blocks, at = warp * COLUMNS + lane % COLUMNS, column = part * own + at;
    Arch::follow();

    // The block's channels: the head's queries and keys, whose changes and inputs the first block stores, then the
    // values of its columns; -1 for none.
    const int all = KEYED + U * own;
    const Convolved from = {queries,   keys_in,     values_in,   conv,      history,
                            key_heads, value_heads, query_width, key_width, value_width};
    Channel<K> mine[PASSES] = {};
    int channels[PASSES];
#pragma unroll
    for (int n = 0; n < PASSES; ++n) {
        const int c = tid + n * threads, value = c - KEYED;
        channels[n] = c >= all ? -1 : c < KEYED ? c : KEYED + value / own * V + part * own + value % own;
        if (c < all) {
            from.template load<D, V, U, K>(mine[n], channels[n], head);
            mine[n].kept = c < KEYED ? &keys[0][c / D][c % D / ROWS * STRIDE + c % ROWS]
                                     : &values[0][value / own][value % own];
            mine[n].step = c < KEYED ? (1 + U) * GROUPS * STRIDE : U * V;
        }
    }
    const auto stores = [&](int n) { return channels[n] >= (part == 0 ? 0 : KEYED); };
    const int update = tid - all % threads;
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
        Back::stage(updates, change, to_next, kept, threads);
#pragma unroll
        for (int n = 0; n < PASSES; ++n) {
            if (channels[n] >= 0) {
                mine[n].take_back(ALL, change + channels[n], to_next, kept);
            }
        }
    }
    // All blocks have read the history and the changes before one stores its own, and run before one writes to another.
    Arch::cluster_arrive();
    Arch::cluster_wait();
    if (kept > 0) {
        Back::run(m, updates, group, column, kept);
        if (tokens > 1) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                matrix[r * MATRIX_ROW<V, U>] = m[r];
            }
#pragma unroll
            for (int n = 0; n < PASSES; ++n) {
                if (stores(n)) {
                    mine[n].store(mine[n].held, ALL);
                }
            }
        }
    }
    const bool writes = group == 0;
    const float scale = writes ? norm[(GATE == Gate::FIRST ? head * V : 0) + column] : 0.0f;
    const int gate_at = head * V + column;
    const float query_scale = rsqrtf(static_cast<float>(D));

    // Each token's inputs load while the token before runs.
    float z = writes ? output_gates[gate_at] : 0.0f;
    float b = gates_head ? gates[beta_at] : 0.0f, decay_in = decays ? gates[decay_at] : 0.0f;
    for (int t = 0; t < tokens; ++t) {
        const int p = t & 1;
        const bool next = t + 1 < tokens, keeps = next && changes != nullptr;
        float* const change = changes + (static_cast<size_t>(t) * value_heads + head) * CHANGE<D, V, U>;
        const size_t after = t + 1;
        float x_next[PASSES];
#pragma unroll
        for (int n = 0; n < PASSES; ++n) {
            x_next[n] = channels[n] >= 0 && next ? mine[n].in[after * mine[n].width] : 0.0f;
        }
        const float z_next = writes && next ? output_gates[after * gate_width + gate_at] : 0.0f;
        const float* const gates_next = gates + after * (U + 1) * value_heads;
        const float b_next = gates_head && next ? gates_next[beta_at] : 0.0f;
        const float decay_in_next = decays && next ? gates_next[decay_at] : 0.0f;

#pragma unroll
        for (int n = 0; n < PASSES; ++n) {
            const int c = channels[n];
            if (c >= 0) {
                Channel<K>& one = mine[n];
                const float h = one.convolve();
                one.kept[p * one.step] = h;
                if (keeps && stores(n)) {
                    change[c] = one.x;
                    if (c >= D && c < KEYED) {
                        change[ALL + c - D] = h;
                    }
                }
                if (c < KEYED) {
                    const float square = lanes_sum<16, 1>(h * h);
                    if (lane == 0) {
                        squares[p][c / D][c % D / 32] = square;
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
            if (keeps && part == 0) {
                change[CHANGE<D, V, U> - 1] = decay;
            }
        }
        __syncthreads();

        const float ungated = delta_token<U, COLUMNS, ROWS, STRIDE>(
            m, keys[p], squares[p], gated[p], group, query_scale, key_eps, [&](int u) { return values[p][u][at]; },
            [&](int u, float delta) {
                if (keeps && writes) {
                    change[ALL + U * D + u * V + column] = delta;
                }
            });
        const float o = GATE == Gate::FIRST ? ungated * __fdividef(z, 1.0f + __expf(-z)) : ungated;
        const float o_squares = lanes_sum<COLUMNS / 2, 1>(o * o);
        if (lane < blocks) {
            *Arch::of_block(&output_squares[t][part * (WARPS / blocks) + warp], lane) = o_squares;
        }
        if (writes) {
            outputs[t][at] = o;
            if constexpr (GATE == Gate::LAST) {
                gates_last[t][at] = z;
            }
        }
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
        if (stores(n)) {
            mine[n].store(changes != nullptr ? next_history + (mine[n].held - history) : mine[n].held, ALL);
        }
    }
    Arch::cluster_arrive();
    Arch::cluster_wait();
    if (writes) {
        for (int t = 0; t < tokens; ++t) {
            const float by = rsqrtf(sum_of<WARPS>(output_squares[t]) / V + eps);
            float value = outputs[t][at] * by * scale;
            if constexpr (GATE == Gate::LAST) {
                value *= sigmoid_of(gates_last[t][at]);
            }
            y[(static_cast<size_t>(t) * value_heads + head) * V + column] = value;
            outputs[t][at] = value;
        }
    }
    if (rows != nullptr) {
        __syncthreads();
        const int cols = value_heads * V, groups = own / 32;
        for (int i = warp; i < tokens * groups; i += threads / 32) {
            const int t = i / groups, nth = i % groups;
            round_group(outputs[t][nth * 32 + lane], rows + t * int8_row_bytes(cols), cols,
                        head * (V / 32) + part * groups + nth, lane);
        }
    }
}
