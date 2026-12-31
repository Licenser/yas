// The read of Qwen4's streams in two launches, the first by clusters of blocks that share out the streams, for the
// architectures that have them.
//
// Derived from Aether's `hc8_gr.cu`, which is Basalt's file, under the MIT licences in `third_party/aether/LICENSE` and
// `third_party/basalt/LICENSE`.

#pragma once

#include "architecture.cuh"
#include "qwen4.cuh"

// Rows of the down projection that a cluster takes, the host's `CLUSTER_ROWS`.
constexpr int CLUSTER_ROWS = 8;

// Column `j` of stream `c` of token `t` once `write` is added, where one waits, as hyper_write adds it.
template <int COPIES, int DIM, int PICKS>
__device__ __forceinline__ float written_column(const WaitingWrite<PICKS>& write, int t, int c, int j) {
    const float value = write.streams[(static_cast<size_t>(t) * COPIES + c) * DIM + j];
    if (write.out == nullptr) {
        return value;
    }
    const float share = write.injections[static_cast<size_t>(t) * write.stride + write.from + c];
    return value + write.column(DIM, t, j) * write_weight(share, COPIES);
}

// What a block of `hyper_down_in_cluster` holds: its streams' int8 rows and the sums of their squares by warps, the
// tokens of a stream together; then of the rows that it adds up, sent by all blocks for each 64 columns, the scaled
// dots of each token, the rows' scales and minimums, and the tokens' sums.
template <typename Down, int COPIES, int DIM>
struct StreamShared {
    static constexpr int ACROSS = COPIES * DIM / 64;
    __align__(16) uint8_t rows[COPIES][int8_row_bytes(DIM)];
    float squares[COPIES][NORM_WARPS];
    float2 dots[CLUSTER_ROWS][PAIRS<Down>][ACROSS];
    float2 scales[CLUSTER_ROWS][PAIRS<Down>][ACROSS];
    float2 minimums[SUMMED<Down> ? CLUSTER_ROWS : 1][ACROSS];
    float2 sums[SUMMED<Down> ? COPIES : 1][ACROSS];
};

// Cluster (CLUSTER_ROWS rows of `down`, as many tokens as it has blocks) of `gridDim.x` blocks: the rows' products with
// the normed streams of `tokens` tokens after `write`, the bits of `persist_down`, into the tokens' rows of
// `projected`, and from the first rows' clusters the streams' norm factors. A block norms and rounds its share of the
// streams, each thread multiplies 64 columns of a row, and the blocks share out the rows whose dots they add up.
// TODO: kernels for two tokens alone, for yas to time, as Ampere's: a read by rows in 11.14 us for 11.44 there (A40, Qwen4-35B).
// TODO: route the tokens in `hyper_mix_few` too, as Ampere's routed read does: 6.68 ms a token for 6.74 there (A40).
template <Architecture Arch, typename Down, int COPIES, int DIM, int PICKS>
__device__ __forceinline__ void hyper_down_in_cluster(const float* __restrict__ weight,
                                                      const typename Down::Block* __restrict__ down,
                                                      float* __restrict__ projected, float* __restrict__ factors,
                                                      int down_rows, float eps, int tokens,
                                                      const WaitingWrite<PICKS>& write) {
    constexpr int WIDTH = COPIES * DIM, SPAN = 32 * NORM_WARPS, LOADS = DIM / SPAN, OWN_PAIRS = DIM / 64;
    constexpr int WARPS = CLUSTER_ROWS * OWN_PAIRS / 32, STEPS = WIDTH / DOWN_STEP;
    static_assert(DIM % SPAN == 0 && WARPS >= NORM_WARPS && WARPS >= CLUSTER_ROWS, "warps for the norms and the sums");
    static_assert(WIDTH % DOWN_STEP == 0 && CLUSTER_ROWS * OWN_PAIRS % 32 == 0, "whole steps and warps");
    __shared__ StreamShared<Down, COPIES, DIM> shared;
    Arch::cluster_arrive();
    const int blocks = gridDim.x, part = blockIdx.x, own = COPIES / blocks, first_stream = part * own;
    const int first_row = CLUSTER_ROWS * blockIdx.y, first_token = blocks * blockIdx.z;
    const int count = min(blocks, tokens - first_token);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, r = tid / OWN_PAIRS, pair = tid % OWN_PAIRS;
    const auto* const row = down + static_cast<size_t>(min(first_row + r, down_rows - 1)) * (WIDTH / Down::VALUES);
    // The first stream's weights, which no kernel writes, load while the kernel before ends and the streams are normed.
    typename Down::Words words;
    Down::load(row, first_stream * DIM + 64 * pair, words);
    Arch::follow();
    const bool norms = warp < NORM_WARPS;
    for (int s = 0; s < own; ++s) {
        const int c = first_stream + s;
        float values[COPIES][LOADS], scales[LOADS];
#pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            scales[k] = norms ? weight[c * DIM + tid + k * SPAN] : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < COPIES; ++t) {
            if (norms && t < count) {
#pragma unroll
                for (int k = 0; k < LOADS; ++k) {
                    values[t][k] = written_column<COPIES, DIM>(write, first_token + t, c, tid + k * SPAN);
                }
            }
        }
        // All tokens' loads are on their way before the first sum waits for one.
#pragma unroll
        for (int t = 0; t < COPIES; ++t) {
            if (norms && t < count) {
                float squares = 0.0f;
#pragma unroll
                for (int k = 0; k < LOADS; ++k) {
                    squares += values[t][k] * values[t][k];
                }
                squares = warp_sum(squares);
                if (lane == 0) {
                    shared.squares[s * blocks + t][warp] = squares;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < COPIES; ++t) {
            if (norms && t < count) {
                const int at = s * blocks + t;
                const float part_of_sum = lane < NORM_WARPS ? shared.squares[at][lane] : 0.0f;
                const float factor = rsqrtf(warp_sum(part_of_sum) / DIM + eps);
#pragma unroll
                for (int k = 0; k < LOADS; ++k) {
                    round_group(values[t][k] * factor * scales[k], shared.rows[at], DIM, warp + k * NORM_WARPS, lane);
                }
                if (blockIdx.y == 0 && tid == 0) {
                    factors[static_cast<size_t>(first_token + t) * COPIES + c] = factor;
                }
            }
        }
    }
    __syncthreads();
    // Every block runs before one writes to another.
    Arch::cluster_wait();
    const int to = r % blocks, slot = r / blocks;
    for (int s = 0; s < own; ++s) {
        const int c = first_stream + s, col = c * DIM + 64 * pair, at = c * OWN_PAIRS + pair;
        if (s > 0) {
            Down::load(row, col, words);
        }
        int q[16];
        float d[64 / Down::SCALE], m[64 / Down::SCALE];
        Down::unpack(words, col, q, d, m);
#pragma unroll
        for (int k = 0; k < PAIRS<Down>; ++k) {
            *Arch::of_block(&shared.scales[slot][k][at], to) = make_float2(d[2 * k], d[2 * k + 1]);
        }
        if constexpr (SUMMED<Down>) {
            *Arch::of_block(&shared.minimums[slot][at], to) = make_float2(m[0], m[1]);
        }
#pragma unroll
        for (int t = 0; t < COPIES; ++t) {
            if (t < count) {
                const uint8_t* x = shared.rows[s * blocks + t];
                const float* x_scales = reinterpret_cast<const float*>(x + DIM) + 2 * pair;
                int levels[16];
                token_levels(x, nullptr, false, 64 * pair, levels);
                float2 dots[PAIRS<Down>];
                scaled_dots<Down>(q, levels, x_scales, dots);
#pragma unroll
                for (int k = 0; k < PAIRS<Down>; ++k) {
                    *Arch::of_block(&shared.dots[slot * blocks + t][k][at], to) = dots[k];
                }
                if constexpr (SUMMED<Down>) {
                    if (r < blocks) {
                        const float2 sums = make_float2(x_scales[DIM / 32], x_scales[DIM / 32 + 1]);
                        *Arch::of_block(&shared.sums[t][at], r) = sums;
                    }
                }
            }
        }
    }
    Arch::cluster_arrive();
    Arch::cluster_wait();
    // Warp `blocks * slot + t` adds up token t's product with the block's row `slot`, its steps in order.
    const int nth = warp / blocks, t = warp % blocks, of = first_row + nth * blocks + part;
    if (warp < CLUSTER_ROWS && t < count && of < down_rows) {
        float sum = 0.0f;
#pragma unroll
        for (int step = 0; step < STEPS; ++step) {
            const int at = lane + 32 * step;
            float2 less = {};
            const float* sums = nullptr;
            if constexpr (SUMMED<Down>) {
                less = shared.minimums[nth][at];
                sums = &shared.sums[t][at].x;
            }
#pragma unroll
            for (int k = 0; k < PAIRS<Down>; ++k) {
                add_scaled<Down>(shared.dots[warp][k][at], shared.scales[nth][k][at], less, sums, sum);
            }
        }
        sum = row_sum(sum, 32);
        if (lane == 0) {
            projected[static_cast<size_t>(first_token + t) * down_rows + of] = sum;
        }
    }
}

// Columns that a block of `hyper_down_in_cluster_floats` multiplies at a time, the times whose weights are on their way
// or in use, and the most shared memory that it takes, in bytes: the host's `FLOATS_IN_CLUSTER`.
constexpr int CLUSTER_STEP = 512, CLUSTER_RING = 4;
constexpr size_t FLOATS_IN_CLUSTER = 65664;

// What such a block holds: its normed streams, the tokens of a stream together, the sums of their squares by warps, a
// step's columns of all tokens, and the weights of its rows, by steps.
template <typename Rows, int COPIES, int DIM>
struct FloatsShared {
    static constexpr int ROW_QUADS = Rows::bytes(CLUSTER_STEP) / 16;
    float x[COPIES][DIM], partial[COPIES][NORM_WARPS];
    __align__(16) float columns[COPIES][CLUSTER_STEP];
    uint4 ring[CLUSTER_RING][COPIES * ROW_QUADS];
};

// `hyper_down_in_cluster` through `down` in `Rows`, in floats, with COPIES rows to each block of a cluster: the bits of
// `hyper_read_floats`. A block norms its share of the streams; then a warp multiplies a row with a token, whose columns
// the block fetches step by step from the blocks that hold them.
template <typename Arch, typename Rows, int COPIES, int DIM, int PICKS>
__device__ __forceinline__ void hyper_down_in_cluster_floats(const float* __restrict__ weight,
                                                             const typename Rows::Value* __restrict__ down,
                                                             float* __restrict__ projected,
                                                             float* __restrict__ factors, int down_rows, float eps,
                                                             int tokens, const WaitingWrite<PICKS>& write) {
    using Shared = FloatsShared<Rows, COPIES, DIM>;
    constexpr int WIDTH = COPIES * DIM, THREADS = 128 * COPIES, STEP = CLUSTER_STEP, STEPS = WIDTH / STEP;
    constexpr int NORM = 32 * NORM_WARPS, EACH = DIM / NORM, AT_ONCE = THREADS / NORM, ROUNDS = COPIES / AT_ONCE;
    constexpr int ROW_QUADS = Shared::ROW_QUADS, WEIGHTS = COPIES * ROW_QUADS, QUADS = STEP / 4, RING = CLUSTER_RING;
    static_assert(DIM % NORM == 0 && DIM % STEP == 0 && COPIES % AT_ONCE == 0, "whole rounds of norms, whole steps");
    static_assert(WEIGHTS <= THREADS && COPIES * QUADS == THREADS, "a thread for each quad of a step");
    static_assert(sizeof(Shared) <= FLOATS_IN_CLUSTER && RING <= STEPS, "what a launch gives a block");
    extern __shared__ __align__(16) uint8_t memory[];
    auto& shared = *reinterpret_cast<Shared*>(memory);
    const int blocks = gridDim.x, part = blockIdx.x, own = COPIES / blocks, first_stream = part * own;
    const int first_row = COPIES * (blocks * blockIdx.y + part), first_token = blocks * blockIdx.z;
    const int count = min(blocks, tokens - first_token);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    // Copies the thread's quad of a step's weights to its place in the ring, or nothing past the last.
    const auto copy = [&](int step) {
        const int row = first_row + tid / ROW_QUADS;
        if (step < STEPS && tid < WEIGHTS && row < down_rows) {
            const auto* from = down + static_cast<size_t>(row) * (Rows::bytes(WIDTH) / sizeof(typename Rows::Value));
            const int quad = ROW_QUADS * step + tid % ROW_QUADS;
            Arch::copy_16(&shared.ring[step % RING][tid], reinterpret_cast<const uint4*>(from) + quad, 16);
        }
        Arch::copies_grouped();
    };
#pragma unroll
    for (int s = 0; s < RING; ++s) {
        copy(s);
    }
    // The weights, which no kernel writes, are on their way while the kernel before ends.
    Arch::follow();
    // The threads norm AT_ONCE places of `x` a round: place `blocks * s + t` is the block's stream s of token t.
    float values[ROUNDS][EACH], scales[ROUNDS][EACH];
#pragma unroll
    for (int i = 0; i < ROUNDS * EACH; ++i) {
        const int at = i / EACH * AT_ONCE + tid / NORM, t = at % blocks, c = first_stream + at / blocks;
        const int j = tid % NORM + i % EACH * NORM;
        const bool here = t < count;
        values[i / EACH][i % EACH] = here ? written_column<COPIES, DIM>(write, first_token + t, c, j) : 0.0f;
        scales[i / EACH][i % EACH] = here ? weight[c * DIM + j] : 0.0f;
    }
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        float squares = 0.0f;
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            squares = fmaf(values[r][k], values[r][k], squares);
        }
        squares = warp_sum(squares);
        if (lane == 0) {
            shared.partial[r * AT_ONCE + tid / NORM][warp % NORM_WARPS] = squares;
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int at = r * AT_ONCE + tid / NORM, t = at % blocks, c = first_stream + at / blocks;
        const float part_of_sum = lane < NORM_WARPS ? shared.partial[at][lane] : 0.0f;
        const float factor = rsqrtf(warp_sum(part_of_sum) / DIM + eps);
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            shared.x[at][tid % NORM + k * NORM] = renormed(values[r][k], factor, scales[r][k]);
        }
        if (t < count && blockIdx.y == 0 && tid % NORM == 0) {
            factors[static_cast<size_t>(first_token + t) * COPIES + c] = factor;
        }
    }
    // All blocks' streams are normed before one reads another's.
    Arch::cluster_arrive();
    Arch::cluster_wait();
    const int token = tid / QUADS, column = 4 * (tid % QUADS);
    const auto fetch = [&](int step) {
        if (step >= STEPS || token >= count) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const int col = STEP * step + column, c = col / DIM;
        float* at = &shared.x[c % own * blocks + token][col % DIM];
        return *reinterpret_cast<const float4*>(Arch::of_block(at, c / own));
    };
    const int t = warp / COPIES, r = warp % COPIES, row = first_row + r;
    const bool multiplies = t < count && row < down_rows;
    float4 next = fetch(0);
    float sum = 0.0f;
    for (int step = 0; step < STEPS; ++step) {
        *reinterpret_cast<float4*>(&shared.columns[token][column]) = next;
        // The next step's columns come while this one's are multiplied.
        next = fetch(step + 1);
        Arch::template copies_pending<RING - 1>();
        __syncthreads();
        if (multiplies) {
            Rows::template add_lane<STEP>(shared.ring[step % RING] + ROW_QUADS * r, shared.columns[t], sum);
        }
        __syncthreads();
        copy(step + RING);
    }
    if (multiplies) {
        sum = warp_sum(sum);
        if (lane == 0) {
            projected[static_cast<size_t>(first_token + t) * down_rows + row] = sum;
        }
    }
    // A block's streams stay until all have read them.
    Arch::cluster_arrive();
    Arch::cluster_wait();
}

// An up projection in floats of `Rows` on `Arch`, for `hyper_mix_few`.
template <typename Arch, typename Rows>
struct InFloats {
    using Block = typename Rows::Value;
    template <int COPIES, int DIM, int RANK>
    using Read = FloatRead<Arch, Rows, COPIES, DIM, RANK>;
};
template <typename Up>
constexpr bool IN_FLOATS = false;
template <typename Arch, typename Rows>
constexpr bool IN_FLOATS<InFloats<Arch, Rows>> = true;

// Warps of a block of `hyper_mix_few` through `Up`.
template <typename Up>
__host__ __device__ constexpr int mix_warps(int copies, int rank) {
    return IN_FLOATS<Up> ? 4 * copies : persist_warps(copies, rank);
}

// What a block of `hyper_mix_few` holds: the normed streams' columns, and what `persist_mix_few` keeps of a round.
template <typename Up, int COPIES, int DIM, int RANK>
struct MixShared {
    struct Low {
        float sums[UpRows<COPIES, RANK>::SUMS][32];
        __align__(16) uint8_t row[int8_row_bytes(RANK)];
    };
    float mixing[PERSIST_TOKENS][COPIES][32];
    Low low[PERSIST_ROUND];
};

// And in floats: each token's bottleneck and gates.
template <typename Arch, typename Rows, int COPIES, int DIM, int RANK>
struct MixShared<InFloats<Arch, Rows>, COPIES, DIM, RANK> {
    float mixing[PERSIST_TOKENS][COPIES][32];
    typename FloatRead<Arch, Rows, COPIES, DIM, RANK>::Mix mix[PERSIST_TOKENS];
};

// As `persist_mix_few` through `up` in floats, all tokens at a time: the bits of `hyper_read_floats`.
template <typename Up, int COPIES, int DIM, int RANK>
__device__ __forceinline__ void mix_floats_few(const float* projected, const typename Up::Block* __restrict__ up,
                                               const auto& held, float* __restrict__ mixed, uint8_t* __restrict__ rows,
                                               int stride, int tokens, MixShared<Up, COPIES, DIM, RANK>& shared) {
    using Read = typename Up::template Read<COPIES, DIM, RANK>;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    typename Read::FewUps ups;
    Read::load_few_ups(up, ups);
    held(shared.mixing);
    for (int i = threadIdx.x; i < tokens * RANK; i += Read::THREADS) {
        const int t = i / RANK, col = i % RANK;
        shared.mix[t].low[col] = silu(__ldcg(projected + static_cast<size_t>(t) * stride + col) / COPIES);
    }
    __syncthreads();
    for (int t = 0; t < tokens; ++t) {
        Read::put_few_gates(ups, shared.mix[t].low, shared.mix[t].gates);
    }
    __syncthreads();
    if (warp < tokens) {
        uint8_t* its_rows = rows == nullptr ? nullptr : rows + warp * int8_row_bytes(DIM);
        Read::mix(shared.mix[warp].gates, mixed + static_cast<size_t>(warp) * DIM, its_rows,
                  [&](int c) { return shared.mixing[warp][c][lane]; });
    }
}

// Adds up the injections of `tokens` tokens to `injected`, to the bits of `hyper_read_persistent`: a warp multiplies
// the weights `into` of an injection's row at the block's 32 columns with some tokens' `normed` streams, and the last
// block of the launch to put its sums in `parts` joins them. `arrived` counts the blocks, zero between launches.
template <int COPIES, int DIM, int WARPS>
__device__ __forceinline__ void inject_few(const float (&into)[COPIES],
                                           const float (&normed)[PERSIST_TOKENS][COPIES][32], float* parts,
                                           float* __restrict__ injected, unsigned* arrived, int tokens) {
    constexpr int PARTS = DIM / 32, TURNS = WARPS / COPIES;
    static_assert(WARPS % COPIES == 0, "a warp an injection of each of its tokens");
    __shared__ bool last;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, copy = warp % COPIES;
    for (int t = warp / COPIES; t < tokens; t += TURNS) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < COPIES; ++c) {
            sum = fmaf(into[c], normed[t][c][lane], sum);
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            parts[(t * COPIES + copy) * PARTS + blockIdx.x] = sum;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // The block's sums are in place before it counts, and those of all blocks before the last one reads them.
        __threadfence();
        last = atomicAdd(arrived, 1u) == PARTS - 1;
        __threadfence();
        if (last) {
            *arrived = 0;
        }
    }
    __syncthreads();
    for (int at = warp; last && at < tokens * COPIES; at += WARPS) {
        float sum = 0.0f;
#pragma unroll
        for (int part = lane; part < PARTS; part += 32) {
            sum += __ldcg(parts + at * PARTS + part);
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            injected[at] = sum;
        }
    }
}

// Block (32 columns): adds `write` to the streams, where one waits, and mixes `tokens` tokens' as `persist_mix_few`
// or `mix_floats_few` does, from the `projected` rows and norm `factors` of `hyper_down_in_cluster`; with APART it also
// takes its part of their products with `inject`, as `inject_few` does.
template <typename Up, int COPIES, int DIM, int RANK, bool APART, int PICKS>
__device__ __forceinline__ void hyper_mix_few(const float* __restrict__ weight,
                                              const typename Up::Block* __restrict__ up,
                                              const uint16_t* __restrict__ inject,
                                              const float* __restrict__ projected, const float* __restrict__ factors,
                                              float* __restrict__ mixed, uint8_t* __restrict__ rows,
                                              float* __restrict__ injected, float* parts, unsigned* arrived,
                                              int down_rows, int tokens, const WaitingWrite<PICKS>& write) {
    // The streams of all tokens that a warp takes one of at a time.
    constexpr int WARPS = mix_warps<Up>(COPIES, RANK), TURNS = (PERSIST_TOKENS * COPIES + WARPS - 1) / WARPS;
    __shared__ MixShared<Up, COPIES, DIM, RANK> shared;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, col = 32 * blockIdx.x + lane;
    float into[COPIES];
#pragma unroll
    for (int c = 0; c < COPIES; ++c) {
        if constexpr (APART) {
            into[c] = from_bf16(inject[warp % COPIES * (COPIES * DIM) + c * DIM + col]);
        }
    }
    const auto held = [&](float (&normed)[PERSIST_TOKENS][COPIES][32]) {
        float values[TURNS], by[TURNS], scales[TURNS];
        // All of the warp's loads are on their way before it stores the first stream.
#pragma unroll
        for (int turn = 0; turn < TURNS; ++turn) {
            const int i = warp + turn * WARPS, c = i % COPIES;
            const bool here = i < tokens * COPIES;
            values[turn] = here ? written_column<COPIES, DIM>(write, i / COPIES, c, col) : 0.0f;
            by[turn] = here ? factors[i] : 0.0f;
            scales[turn] = here ? weight[c * DIM + col] : 0.0f;
        }
#pragma unroll
        for (int turn = 0; turn < TURNS; ++turn) {
            const int i = warp + turn * WARPS;
            if (i < tokens * COPIES) {
                if (write.out != nullptr) {
                    write.streams[static_cast<size_t>(i) * DIM + col] = values[turn];
                }
                normed[i / COPIES][i % COPIES][lane] = values[turn] * by[turn] * scales[turn];
            }
        }
    };
    if constexpr (IN_FLOATS<Up>) {
        mix_floats_few<Up, COPIES, DIM, RANK>(projected, up, held, mixed, rows, down_rows, tokens, shared);
    } else {
        typename Up::Words unused;
        persist_mix_few<PERSIST_ROUND, false, Up, COPIES, DIM, RANK>(projected, up, unused, held, mixed, rows,
                                                                     down_rows, tokens, shared);
    }
    if constexpr (APART) {
        inject_few<COPIES, DIM, WARPS>(into, shared.mixing, parts, injected, arrived, tokens);
    }
}

// The down projection through `Down` of a read in clusters, after a write of up to `picks` picked experts a token.
#define HYPER_DOWN_IN_CLUSTER(Arch, down_name, Down, copies, dim, picks)                                               \
    extern "C" __global__ void __launch_bounds__(CLUSTER_ROWS * dim / 64)                                              \
        hyper_down_in_cluster_##down_name##_##copies##_##dim(                                                          \
            float* streams, const float* __restrict__ weight, const Down::Block* __restrict__ down,                    \
            float* __restrict__ projected, float* __restrict__ factors, int down_rows, float eps, int tokens,          \
            const float* __restrict__ out, const float* __restrict__ gates, const float* __restrict__ picked,          \
            const float* __restrict__ injections, int stride, int from) {                                              \
        hyper_down_in_cluster<Arch, Down, copies, dim>(                                                                \
            weight, down, projected, factors, down_rows, eps, tokens,                                                  \
            WaitingWrite<picks>{streams, out, gates, picked, injections, stride, from});                               \
    }

// The same through a matrix of `Rows` in floats.
#define HYPER_DOWN_IN_CLUSTER_FLOATS(Arch, down_name, Rows, copies, dim, picks)                                        \
    extern "C" __global__ void __launch_bounds__(128 * copies)                                                         \
        hyper_down_in_cluster_##down_name##_##copies##_##dim(                                                          \
            float* streams, const float* __restrict__ weight, const Rows::Value* __restrict__ down,                    \
            float* __restrict__ projected, float* __restrict__ factors, int down_rows, float eps, int tokens,          \
            const float* __restrict__ out, const float* __restrict__ gates, const float* __restrict__ picked,          \
            const float* __restrict__ injections, int stride, int from) {                                              \
        hyper_down_in_cluster_floats<Arch, Rows, copies, dim>(                                                         \
            weight, down, projected, factors, down_rows, eps, tokens,                                                  \
            WaitingWrite<picks>{streams, out, gates, picked, injections, stride, from});                               \
    }

// The mix of that read through `Up`, where `apart` with the injections by a matrix of their own.
#define HYPER_MIX_FEW(up_name, Up, copies, dim, rank, apart, picks, suffix)                                            \
    extern "C" __global__ void __launch_bounds__(32 * mix_warps<Up>(copies, rank))                                     \
        hyper_mix_few_##up_name##_##copies##_##dim##_##rank##suffix(                                                   \
            float* streams, const float* __restrict__ weight, const Up::Block* __restrict__ up,                        \
            const uint16_t* __restrict__ inject, const float* __restrict__ projected,                                  \
            const float* __restrict__ factors, float* __restrict__ mixed, uint8_t* __restrict__ rows,                  \
            float* __restrict__ injected, float* parts, unsigned* arrived, int down_rows, int tokens,                  \
            const float* __restrict__ out, const float* __restrict__ gates, const float* __restrict__ picked,          \
            const float* __restrict__ injections, int stride, int from) {                                              \
        hyper_mix_few<Up, copies, dim, rank, apart>(                                                                   \
            weight, up, inject, projected, factors, mixed, rows, injected, parts, arrived, down_rows, tokens,          \
            WaitingWrite<picks>{streams, out, gates, picked, injections, stride, from});                               \
    }
