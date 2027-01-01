// Reads of a few tokens' streams by columns: a block norms and rounds the columns that one lane of `single_product`
// multiplies, for every token, and multiplies them by a share of the down projection's rows on the tensor cores.

#pragma once

#include "qwen4.cuh"

// Warps of a block, whose first thread waits at the grid's barriers.
constexpr int COLUMN_WARPS = 16;
// Blocks that share out the rows of the down projection for the same columns, and with every lane's the blocks of it.
constexpr int COLUMN_SHARES = 2, COLUMN_BLOCKS = 32 * COLUMN_SHARES;
// Copies of the bottleneck's int8 rows that the mixing blocks share out.
constexpr int LOW_COPIES = 4;

// What lane t of every four loads and unpacks of a row of `Levels` for `Arch::mma_k32`: levels 8t to 8t + 7 of each 32
// columns, in PAIRS pairs of 32 whose first bytes `at` gives. SPLITS scales weigh the levels of 32 columns.
template <typename Levels, int PAIRS>
struct RowFragments;

template <int PAIRS>
struct RowFragments<Q8_0Levels, PAIRS> {
    static constexpr int SPLITS = 1;
    static constexpr bool MINIMUMS = false;
    // Of a pair's 68 bytes, each half's levels and the scale in front where this lane's words hold it.
    uint32_t words[PAIRS][5];

    __device__ __forceinline__ void load(const auto& at, int t) {
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const uint32_t* from = reinterpret_cast<const uint32_t*>(at(p)) + 2 * t;
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                words[p][k] = from[k < 3 ? k : 6 + k];
            }
        }
    }

    __device__ __forceinline__ void unpack(int p, int t, uint32_t (&q)[2][2], float (&d)[2][1], float (&)[2]) const {
        const auto& w = words[p];
        // Lane 0 holds the first scale and lane 3 the second, which the four share.
        uint32_t scales = t == 0 ? w[0] & 0xFFFFu : t == 3 ? w[2] & 0xFFFF0000u : 0u;
        scales |= __shfl_xor_sync(0xffffffffu, scales, 3);
        scales |= __shfl_xor_sync(0xffffffffu, scales, 1);
        d[0][0] = __half2float(__ushort_as_half(static_cast<uint16_t>(scales)));
        d[1][0] = __half2float(__ushort_as_half(static_cast<uint16_t>(scales >> 16)));
        q[0][0] = __byte_perm(w[0], w[1], 0x5432);
        q[0][1] = __byte_perm(w[1], w[2], 0x5432);
        q[1][0] = w[3];
        q[1][1] = w[4];
    }
};

// The levels, scales and minimums of a lane's `nibbles` of pair `p` of a block that starts with `head`.
__device__ __forceinline__ void unpack_q4_k(uint4 head, uint2 nibbles, int p, uint32_t (&q)[2][2], float (&d)[2][1],
                                            float (&m)[2]) {
    const float scale = __half2float(__ushort_as_half(static_cast<uint16_t>(head.x)));
    const float min_scale = __half2float(__ushort_as_half(static_cast<uint16_t>(head.x >> 16)));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int shift = 8 * (2 * (p % 2) + h);
        const uint32_t first = head.y >> shift, second = head.z >> shift, third = head.w >> shift;
        const uint32_t of = p < 2 ? first & 63 : (third & 0xF) | (first >> 6 & 3) << 4;
        const uint32_t min = p < 2 ? second & 63 : (third >> 4 & 0xF) | (second >> 6 & 3) << 4;
        d[h][0] = scale * static_cast<float>(of);
        m[h] = min_scale * static_cast<float>(min);
        q[h][0] = nibbles.x >> (4 * h) & 0x0F0F0F0Fu;
        q[h][1] = nibbles.y >> (4 * h) & 0x0F0F0F0Fu;
    }
}

// The levels and scales of a lane's bytes `fours` and `twos` of a pair of a Q6_K block that takes the nibbles `nibble`
// of them, by the block's `scale` and the pair's four scale bytes `of`.
__device__ __forceinline__ void unpack_q6_k(const uint32_t (&fours)[2][2], const uint32_t (&twos)[2], int nibble,
                                            float scale, uint32_t of, uint32_t (&q)[2][2], float (&d)[2][2]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint32_t level = (fours[h][e] >> (4 * nibble) & 0x0F0F0F0Fu) |
                                   (twos[e] >> (2 * (2 * nibble + h)) & 0x03030303u) << 4;
            // Each byte less 32, borrowing nothing from the next.
            q[h][e] = ((level | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            d[h][e] = scale * static_cast<float>(static_cast<int8_t>(of >> (8 * (2 * h + e))));
        }
    }
}

template <>
struct RowFragments<Q4KLevels, 4> {
    static constexpr int SPLITS = 1;
    static constexpr bool MINIMUMS = true;
    uint4 head;
    uint2 nibbles[4];

    __device__ __forceinline__ void load(const auto& at, int t) {
        const uint8_t* block = at(0);
        head = *reinterpret_cast<const uint4*>(block);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            nibbles[p] = *reinterpret_cast<const uint2*>(block + 16 + 32 * p + 8 * t);
        }
    }

    __device__ __forceinline__ void unpack(int p, int, uint32_t (&q)[2][2], float (&d)[2][1], float (&m)[2]) const {
        unpack_q4_k(head, nibbles[p], p, q, d, m);
    }
};

template <>
struct RowFragments<Q6KLevels, 4> {
    static constexpr int SPLITS = 2;
    static constexpr bool MINIMUMS = false;
    // What `load_around` gives of the lane's bytes and of the scales with the block's own behind them.
    uint32_t low[4][4], high[2][4], scales[6];

    __device__ __forceinline__ void load(const auto& at, int t) {
        const uint8_t* block = at(0);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            load_around<2>(block + 32 * k + 8 * t, low[k]);
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            load_around<2>(block + 128 + 32 * k + 8 * t, high[k]);
        }
        load_around<4>(block + 192, scales);
    }

    __device__ __forceinline__ void unpack(int p, int, uint32_t (&q)[2][2], float (&d)[2][2], float (&)[2]) const {
        const int half = p / 2, nibble = p % 2;
        const float scale = __half2float(__ushort_as_half(static_cast<uint16_t>(scales[4] >> scales[5])));
        const uint32_t of = __funnelshift_r(scales[p], scales[p + 1], scales[5]);
        uint32_t fours[2][2], twos[2];
        shift_words(high[half], twos);
        shift_words(low[2 * half], fours[0]);
        shift_words(low[2 * half + 1], fours[1]);
        unpack_q6_k(fours, twos, nibble, scale, of, q, d);
    }
};

// As `RowFragments`, for pairs a step of the down projection apart: `at` gives each one's block of the weights, where
// all lie at the place of the 64 columns that the block of threads multiplies.
template <typename Levels, int PAIRS>
struct StepFragments;

template <int PAIRS>
struct StepFragments<Q8_0Levels, PAIRS> : RowFragments<Q8_0Levels, PAIRS> {};

template <int PAIRS>
struct StepFragments<Q4KLevels, PAIRS> {
    static constexpr int SPLITS = 1;
    static constexpr bool MINIMUMS = true;
    uint4 heads[PAIRS];
    uint2 nibbles[PAIRS];

    __device__ __forceinline__ static int pair() { return blockIdx.x % 4; }

    __device__ __forceinline__ void load(const auto& at, int t) {
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            heads[p] = *reinterpret_cast<const uint4*>(at(p));
            nibbles[p] = *reinterpret_cast<const uint2*>(at(p) + 16 + 32 * pair() + 8 * t);
        }
    }

    __device__ __forceinline__ void unpack(int p, int, uint32_t (&q)[2][2], float (&d)[2][1], float (&m)[2]) const {
        unpack_q4_k(heads[p], nibbles[p], pair(), q, d, m);
    }
};

template <int PAIRS>
struct StepFragments<Q6KLevels, PAIRS> {
    static constexpr int SPLITS = 2;
    static constexpr bool MINIMUMS = false;
    // The aligned words that the lane's bytes and the pair's scales lie in, the block's scale, and the bits that all of
    // them are shifted by, as the blocks lie whole words apart.
    uint32_t low[PAIRS][2][3], high[PAIRS][3], scales[PAIRS][2], shift;
    __half units[PAIRS];

    __device__ __forceinline__ static int pair() { return blockIdx.x % 4; }

    __device__ __forceinline__ void load(const auto& at, int t) {
        const int half = pair() / 2;
        const uint32_t misaligned = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at(0)) & 2);
        shift = 8 * misaligned;
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const uint32_t* words = reinterpret_cast<const uint32_t*>(at(p) - misaligned);
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                low[p][0][k] = words[16 * half + 2 * t + k];
                low[p][1][k] = words[16 * half + 8 + 2 * t + k];
                high[p][k] = words[32 + 8 * half + 2 * t + k];
            }
            scales[p][0] = words[48 + pair()];
            scales[p][1] = words[49 + pair()];
            units[p] = *reinterpret_cast<const __half*>(at(p) + 208);
        }
    }

    __device__ __forceinline__ void unpack(int p, int, uint32_t (&q)[2][2], float (&d)[2][2], float (&)[2]) const {
        uint32_t fours[2][2], twos[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            fours[0][e] = __funnelshift_r(low[p][0][e], low[p][0][e + 1], shift);
            fours[1][e] = __funnelshift_r(low[p][1][e], low[p][1][e + 1], shift);
            twos[e] = __funnelshift_r(high[p][e], high[p][e + 1], shift);
        }
        const uint32_t of = __funnelshift_r(scales[p][0], scales[p][1], shift);
        unpack_q6_k(fours, twos, pair() % 2, __half2float(units[p]), of, q, d);
    }
};

// Int8 rows of `COLS` values for each token, as round_group writes them.
template <int COLS>
using TokenRows = uint8_t[PERSIST_TOKENS][int8_row_bytes(COLS)];

// Adds to `sums`, as add_dots does, the products of pair `p` of 32 columns of rows g and g + 8 with tokens 2t and
// 2t + 1 of `x`, for g = lane / 4 and t = lane % 4.
template <ByFragments Arch, int COLS, typename Row>
__device__ __forceinline__ void add_pair(const Row (&rows)[2], int p, const TokenRows<COLS>& x, float (&sums)[2][2]) {
    const int g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
    uint32_t q[2][2][2];
    float d[2][2][Row::SPLITS], m[2][2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        rows[e].unpack(p, t, q[e], d[e], m[e]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int group = 2 * p + h;
        const uint2 levels = *reinterpret_cast<const uint2*>(x[g] + 32 * group + 8 * t);
        const uint32_t b[2] = {levels.x, levels.y};
        const float* scales[2] = {reinterpret_cast<const float*>(x[2 * t] + COLS) + group,
                                  reinterpret_cast<const float*>(x[2 * t + 1] + COLS) + group};
        const float xs[2] = {*scales[0], *scales[1]};
#pragma unroll
        for (int s = 0; s < Row::SPLITS; ++s) {
            const uint32_t mask = Row::SPLITS == 1 || t / 2 == s ? ~0u : 0u;
            const uint32_t a[4] = {q[0][h][0] & mask, q[1][h][0] & mask, q[0][h][1] & mask, q[1][h][1] & mask};
            int c[4];
            Arch::mma_k32(c, a, b);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float& sum = sums[e / 2][e % 2];
                sum = fmaf(static_cast<float>(c[e]) * xs[e % 2], d[e / 2][h][s], sum);
            }
        }
        if constexpr (Row::MINIMUMS) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float& sum = sums[e / 2][e % 2];
                sum = fmaf(-scales[e % 2][COLS / 32], m[e / 2][h], sum);
            }
        }
    }
}

// The shared memory of a read by columns, whose steps take it in turn: a write's columns, the int8 columns that the
// down projection multiplies, and what the mix reads.
template <int COPIES, int DIM, int RANK>
struct ColumnShared {
    // Columns of the down projection that a block multiplies, 64 of each step.
    static constexpr int COLUMNS = 64 * (COPIES * DIM / DOWN_STEP);
    float factors[PERSIST_TOKENS][COPIES], normed[PERSIST_TOKENS][COPIES][32];
    union {
        float fresh[COPIES][DIM / (32 * NORM_WARPS)][32];
        __align__(16) TokenRows<COLUMNS> columns;
        struct {
            float tree[8][32];
            __align__(16) TokenRows<RANK> low;
            float gates[PERSIST_TOKENS][COPIES][32];
        };
    };
};

// What the blocks of a read by columns send each other for `tokens` tokens, in the `room` the host makes: the lanes'
// sums of down's rows, copies of the bottleneck's int8 rows, and the output that a write adds.
template <int RANK, bool APART>
struct ColumnRoom {
    static constexpr int GROUPS = RANK / 32 + (APART ? 0 : 1);
    static constexpr size_t LOW_ROW = int8_row_bytes(RANK);
    uint8_t* room;
    int tokens;

    // Lane `lane`'s sum of row `row` for token `t`: the lanes of 32 rows lie together, as one block joins them.
    __device__ __forceinline__ float* sum(int t, int row, int lane) const {
        return reinterpret_cast<float*>(room) + static_cast<size_t>((t * GROUPS + row / 32) * 32 + lane) * 32 + row % 32;
    }
    // Copy `copy` of the tokens' int8 rows of the bottleneck.
    __device__ __forceinline__ uint8_t* low(int copy) const {
        return room + static_cast<size_t>(tokens) * GROUPS * 1024 * sizeof(float) + copy * tokens * LOW_ROW;
    }
    __device__ __forceinline__ float* output() const { return reinterpret_cast<float*>(low(LOW_COPIES)); }
};

// The steps of a read by columns. In the first, every token's streams are normed; block b < COLUMN_BLOCKS then rounds
// the columns that lane b % 32 of `single_product` multiplies and sends their products with its share of down's rows;
// block RANK / 32 t + g joins rows 32g on of token t; and block b < PARTS mixes columns 32b on.
template <typename Arch, typename Down, typename Up, int COPIES, int DIM, int RANK, bool APART>
struct ColumnRead {
    static constexpr int WIDTH = COPIES * DIM, WARPS = COLUMN_WARPS, THREADS = 32 * WARPS, PARTS = DIM / 32;
    static constexpr int STEPS = WIDTH / DOWN_STEP, GROUPS = 2 * STEPS, LOWS = RANK / 32, PAIRS = RANK / 64;
    // Groups of 32 columns that a warp rounds, and streams whose norm it makes.
    static constexpr int ROUNDS = (PERSIST_TOKENS * GROUPS + WARPS - 1) / WARPS;
    static constexpr int NORMS = (PERSIST_TOKENS * COPIES + WARPS - 1) / WARPS;
    using Shared = ColumnShared<COPIES, DIM, RANK>;
    using Room = ColumnRoom<RANK, APART>;
    using DownRows = StepFragments<Down, STEPS>;
    using Rows = RowFragments<Up, PAIRS>;
    static_assert(WIDTH % DOWN_STEP == 0 && RANK % 64 == 0, "whole steps of both projections");
    static_assert(COLUMN_BLOCKS <= PARTS && PERSIST_TOKENS * LOWS <= PARTS, "every step's blocks among those that mix");
    static_assert(2 * COPIES <= WARPS && PERSIST_TOKENS <= WARPS, "warps for the rows of up and for the tokens");
    static_assert(sizeof(Shared) <= 49152, "the most shared memory a kernel may declare");

    // The group of 32 columns that the warp rounds in turn `k`: the token it is of, its place in the token's, and the
    // thread's column.
    struct Group {
        int token, at, column;
        __device__ __forceinline__ explicit Group(int k) {
            const int task = threadIdx.x / 32 + k * WARPS;
            token = task / GROUPS;
            at = task % GROUPS;
            column = DOWN_STEP * (at / 2) + 64 * (blockIdx.x % 32) + 32 * (at % 2) + threadIdx.x % 32;
        }
        __device__ __forceinline__ bool here(int tokens) const { return blockIdx.x < COLUMN_BLOCKS && token < tokens; }
    };

    // The rows of down that the thread multiplies: this one and the eighth after it.
    __device__ __forceinline__ static int down_row(int e) {
        const int warp = threadIdx.x / 32, share = blockIdx.x / 32;
        return 16 * (share + COLUMN_SHARES * warp) + threadIdx.x % 32 / 4 + 8 * e;
    }
    __device__ __forceinline__ static bool multiplies(int row, int down_rows) {
        return blockIdx.x < COLUMN_BLOCKS && row < down_rows;
    }

    __device__ __forceinline__ static void load_down(const typename Down::Block* __restrict__ down, int down_rows,
                                                     DownRows (&rows)[2]) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const auto* row = down + static_cast<size_t>(down_row(e)) * (WIDTH / Down::VALUES) +
                              64 * (blockIdx.x % 32) / Down::VALUES;
            if (multiplies(down_row(e), down_rows)) {
                rows[e].load(
                    [&](int p) { return reinterpret_cast<const uint8_t*>(row + DOWN_STEP / Down::VALUES * p); },
                    threadIdx.x % 4);
            }
        }
    }

    // The copy and the row in its 32 columns that the thread multiplies up's rows of, with the eighth after it.
    __device__ __forceinline__ static int up_copy() { return threadIdx.x / 64; }
    __device__ __forceinline__ static int up_row(int e) {
        return 16 * (threadIdx.x / 32 % 2) + threadIdx.x % 32 / 4 + 8 * e;
    }

    __device__ __forceinline__ static void load_up(const typename Up::Block* __restrict__ up, Rows (&rows)[2]) {
        if (up_copy() < COPIES && blockIdx.x < PARTS) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const size_t row = up_copy() * DIM + 32 * blockIdx.x + up_row(e);
                const auto* blocks = up + row * (RANK / Up::VALUES);
                rows[e].load([&](int p) { return reinterpret_cast<const uint8_t*>(blocks + 64 * p / Up::VALUES); },
                             threadIdx.x % 4);
            }
        }
    }

    // Adds `write` to the `values` of a thread that `holds` a column of each of its warp's token's streams, with the
    // output in `output`, and sums the squares as persist_write_sums does.
    template <int RUNS>
    __device__ __forceinline__ static void write_sums(const auto& write, float* sums, int tokens, bool holds,
                                                      float (&values)[COPIES], float (&fresh)[COPIES][RUNS][32],
                                                      float* output) {
        constexpr int APART_BY = 32 * NORM_WARPS;
        static_assert(RUNS * APART_BY == DIM && RUNS <= WARPS, "whole runs of a warp's columns");
        const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, t = b / NORM_WARPS;
        const int run = WARPS - 1 - warp, own = 32 * b + lane, column = 32 * (b % NORM_WARPS) + lane + APART_BY * run;
        const bool sums_here = b < NORM_WARPS * tokens, runs = sums_here && run < RUNS;
        float own_shares[COPIES] = {}, shares[COPIES] = {}, before[COPIES] = {};
#pragma unroll
        for (int c = 0; c < COPIES; ++c) {
            if (holds) {
                own_shares[c] = write.injections[static_cast<size_t>(warp) * write.stride + write.from + c];
            }
            if (runs) {
                shares[c] = write.injections[static_cast<size_t>(t) * write.stride + write.from + c];
                before[c] = write.streams[(static_cast<size_t>(t) * COPIES + c) * DIM + column];
            }
        }
        const float own_out = holds ? write.column(DIM, warp, own) : 0.0f;
        const float out = runs ? write.column(DIM, t, column) : 0.0f;
        if (holds) {
            output[static_cast<size_t>(warp) * DIM + own] = own_out;
#pragma unroll
            for (int c = 0; c < COPIES; ++c) {
                values[c] = values[c] + own_out * write_weight(own_shares[c], COPIES);
            }
        }
        if (runs) {
#pragma unroll
            for (int c = 0; c < COPIES; ++c) {
                fresh[c][run][lane] = before[c] + out * write_weight(shares[c], COPIES);
            }
        }
        __syncthreads();
        if (sums_here && warp < COPIES) {
            float squares = 0.0f;
#pragma unroll
            for (int k = 0; k < RUNS; ++k) {
                const float value = fresh[warp][k][lane];
                squares += value * value;
            }
            squares = warp_sum(squares);
            if (lane == 0) {
                sums[NORM_WARPS * (COPIES * t + warp) + b % NORM_WARPS] = squares;
            }
        }
    }

    // The sums of the rows' products with the columns in `shared`, for each token, a lane of `single_product` a block.
    __device__ __forceinline__ static void multiply(const DownRows (&rows)[2], int down_rows, int tokens,
                                                    const Shared& shared, const Room& room) {
        // The whole warp takes part where its first row is one.
        if (!multiplies(down_row(0) - threadIdx.x % 32 / 4, down_rows)) {
            return;
        }
        float sums[2][2] = {};
#pragma unroll
        for (int p = 0; p < STEPS; ++p) {
            add_pair<Arch, Shared::COLUMNS>(rows, p, shared.columns, sums);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int token = 2 * (threadIdx.x % 4) + e % 2, row = down_row(e / 2);
            if (token < tokens && row < down_rows) {
                *room.sum(token, row, blockIdx.x % 32) = sums[e / 2][e % 2];
            }
        }
    }

    // Joins the lanes' sums of 32 rows of a token as `row_sum` does, into `projected`, and rounds the bottleneck as
    // `hyper_low` does into each copy of the token's int8 row; the last of `blocks` joins every token's injections.
    __device__ __forceinline__ static void join(float* projected, const float* parts, float* __restrict__ injected,
                                                int down_rows, int blocks, int tokens, Shared& shared,
                                                const Room& room) {
        const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, token = b / LOWS, low = b % LOWS;
        const bool joins = token < tokens && warp < 8;
        const bool injects = !APART && down_rows > RANK && b == blocks - 1 && warp < tokens;
        float part[4] = {};
        float4 injections = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (joins) {
                part[k] = __ldcg(room.sum(token, 32 * low + lane, warp + 8 * k));
            }
        }
        if (injects) {
            injections = __ldcg(reinterpret_cast<const float4*>(room.sum(warp, RANK, lane)));
        }
        if (joins) {
            shared.tree[warp][lane] = (part[0] + part[2]) + (part[1] + part[3]);
        }
        if (injects) {
            static_assert(COPIES == 4, "a quad of injections");
            const float sums[4] = {row_sum(injections.x, 32), row_sum(injections.y, 32), row_sum(injections.z, 32),
                                   row_sum(injections.w, 32)};
            if (lane < COPIES) {
                projected[static_cast<size_t>(warp) * down_rows + RANK + lane] = sums[lane];
            }
        }
        if (APART && warp == WARPS - 1 && b < tokens * COPIES) {
            float sum = 0.0f;
#pragma unroll
            for (int at = lane; at < PARTS; at += 32) {
                sum += __ldcg(parts + b * PARTS + at);
            }
            sum = warp_sum(sum);
            if (lane == 0) {
                injected[b] = sum;
            }
        }
        __syncthreads();
        if (joins && warp == 0) {
            float eighth[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                eighth[k] = shared.tree[k][lane];
            }
            const float sum = ((eighth[0] + eighth[4]) + (eighth[2] + eighth[6])) +
                              ((eighth[1] + eighth[5]) + (eighth[3] + eighth[7]));
            projected[static_cast<size_t>(token) * down_rows + 32 * low + lane] = sum;
            round_group<LOW_COPIES>(silu(sum / COPIES), room.low(0) + token * Room::LOW_ROW, RANK, low, lane,
                                    tokens * Room::LOW_ROW);
        }
    }

    // The gates of the block's 32 columns of each copy for every token, from the tokens' bottlenecks in `shared`.
    __device__ __forceinline__ static void gate(const Rows (&rows)[2], int tokens, Shared& shared) {
        if (up_copy() >= COPIES) {
            return;
        }
        float steps[PAIRS][2][2] = {};
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            add_pair<Arch, RANK>(rows, p, shared.low, steps[p]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const auto step = [&](int p) { return steps[p][e / 2][e % 2]; };
            float sum = 0.0f;
            // A row's steps as `UpRows` sums them.
            if constexpr (UpRows<COPIES, RANK>::WHOLE) {
                static_assert(PAIRS == 4, "the sum of a row in four lanes");
                sum = (step(0) + step(2)) + (step(1) + step(3));
            } else {
#pragma unroll
                for (int p = 0; p < PAIRS; ++p) {
                    sum += step(p);
                }
            }
            const int token = 2 * (threadIdx.x % 4) + e % 2;
            if (token < tokens) {
                shared.gates[token][up_copy()][up_row(e / 2)] = sum;
            }
        }
    }
};

// TODO: kernels for two tokens alone, for yas to time: 1.6 to 6.6% less at 2048 columns on both cards, 1.2% less to 1.5% more at 2560 on an A40.
// Up to PERSIST_TOKENS tokens' hyper reads after the `write` that waits, by columns, with the bits, the arguments and the
// outputs of hyper_read_persistent; `room` is what ColumnRoom shares out.
template <typename Arch, typename Down, typename Up, int COPIES, int DIM, int RANK, bool APART,
          typename Write = NoWrite>
__device__ __forceinline__ void hyper_read_columns(const float* streams, const float* __restrict__ weight,
                                                   const typename Down::Block* __restrict__ down,
                                                   const typename Up::Block* __restrict__ up,
                                                   const uint16_t* __restrict__ inject, float* projected,
                                                   float* __restrict__ mixed, uint8_t* __restrict__ rows,
                                                   float* __restrict__ injected, uint8_t* room_bytes, float* sums,
                                                   unsigned* arrived, int down_rows, int blocks, float eps, int tokens,
                                                   const Write& write = {}) {
    using Read = ColumnRead<Arch, Down, Up, COPIES, DIM, RANK, APART>;
    constexpr int WIDTH = Read::WIDTH, WARPS = Read::WARPS, PARTS = Read::PARTS, WAITER = 0;
    const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= blocks) {
        const uint4* weights[2] = {reinterpret_cast<const uint4*>(down), reinterpret_cast<const uint4*>(up)};
        const size_t quads[2] = {quads_of<Down, WIDTH>(down_rows), quads_of<Up, RANK>(WIDTH)};
        warm_l2<WARM_LOADS>(weights, quads, blocks, arrived + 1);
        return;
    }
    __shared__ __align__(16) uint8_t memory[sizeof(typename Read::Shared)];
    auto& shared = *reinterpret_cast<typename Read::Shared*>(memory);
    const typename Read::Room room{room_bytes, tokens};
    unsigned sense = threadIdx.x == WAITER ? barrier_sense(arrived) : 0u;
    // The columns that the block mixes, held as hyper_read_persistent holds them.
    constexpr int TURNS = WARPS / COPIES, EACH = (PERSIST_TOKENS + TURNS - 1) / TURNS;
    constexpr int HELD = Write::ADDS ? COPIES : EACH;
    const int copy = warp % COPIES, turn = warp / COPIES, first_col = 32 * b + lane;
    const bool deals = turn < TURNS && b < PARTS, holds = Write::ADDS ? warp < tokens && b < PARTS : deals;
    const auto token_of = [&](int k) { return Write::ADDS ? warp : turn + k * TURNS; };
    const auto copy_of = [&](int k) { return Write::ADDS ? k : copy; };
    float values[HELD] = {}, scales[HELD] = {}, into[COPIES] = {};
#pragma unroll
    for (int k = 0; k < HELD; ++k) {
        if (holds && token_of(k) < tokens) {
            values[k] = streams[static_cast<size_t>(token_of(k)) * WIDTH + copy_of(k) * DIM + first_col];
        }
        if (holds) {
            scales[k] = weight[copy_of(k) * DIM + first_col];
        }
    }
#pragma unroll
    for (int c = 0; c < COPIES; ++c) {
        if (APART && deals) {
            into[c] = from_bf16(inject[copy * WIDTH + c * DIM + first_col]);
        }
    }
    // The columns that the block multiplies.
    float own[Read::ROUNDS] = {}, own_scales[Read::ROUNDS] = {};
#pragma unroll
    for (int k = 0; k < Read::ROUNDS; ++k) {
        const typename Read::Group group(k);
        if (group.here(tokens)) {
            own[k] = streams[static_cast<size_t>(group.token) * WIDTH + group.column];
            own_scales[k] = weight[group.column];
        }
    }
    typename Read::DownRows down_held[2];
    typename Read::Rows up_held[2];
    if constexpr (Write::ADDS) {
        Read::write_sums(write, sums, tokens, holds, values, shared.fresh, room.output());
    } else {
        persist_norm_sums<DIM>(streams, sums, COPIES, tokens, [] {});
    }
    float* parts = sums + NORM_WARPS * COPIES * tokens;
    grid_barrier(arrived, sense, blocks, WAITER);

    float squares[Read::NORMS], output[Read::ROUNDS] = {}, shares[Read::ROUNDS] = {};
#pragma unroll
    for (int k = 0; k < Read::NORMS; ++k) {
        const int stream = warp + k * WARPS;
        squares[k] = stream < tokens * COPIES && lane < NORM_WARPS ? __ldcg(sums + NORM_WARPS * stream + lane) : 0.0f;
    }
    if constexpr (Write::ADDS) {
#pragma unroll
        for (int k = 0; k < Read::ROUNDS; ++k) {
            const typename Read::Group group(k);
            if (group.here(tokens)) {
                const float* injections = write.injections + static_cast<size_t>(group.token) * write.stride;
                output[k] = __ldcg(room.output() + static_cast<size_t>(group.token) * DIM + group.column % DIM);
                shares[k] = injections[write.from + group.column / DIM];
            }
        }
#pragma unroll
        for (int k = 0; k < COPIES; ++k) {
            if (holds) {
                write.streams[static_cast<size_t>(warp) * WIDTH + k * DIM + first_col] = values[k];
            }
        }
    }
    // The weights load behind what the block waits for next: `down` where the sums are asked for or the columns
    // rounded, `up` behind the products or the barrier, as an A40 and a 2080 Ti took the least for 4 tokens.
    // TODO: build the other orders for yas to time: one took a write and read of 2,560 values 0.4 us less at 4 tokens.
    constexpr bool WIDE = DIM > 2048, EARLY_DOWN = WIDE && Write::ADDS;
    if constexpr (EARLY_DOWN) {
        Read::load_down(down, down_rows, down_held);
    }
#pragma unroll
    for (int k = 0; k < Read::NORMS; ++k) {
        const int stream = warp + k * WARPS;
        const float factor = rsqrtf(warp_sum(squares[k]) / DIM + eps);
        if (stream < tokens * COPIES && lane == 0) {
            shared.factors[stream / COPIES][stream % COPIES] = factor;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < HELD; ++k) {
        const int t = token_of(k), c = copy_of(k);
        if (holds && t < tokens) {
            shared.normed[t][c][lane] = values[k] * shared.factors[t][c] * scales[k];
        }
    }
#pragma unroll
    for (int k = 0; k < Read::ROUNDS; ++k) {
        const typename Read::Group group(k);
        if (group.here(tokens)) {
            const float value = Write::ADDS ? own[k] + output[k] * write_weight(shares[k], COPIES) : own[k];
            const float factor = shared.factors[group.token][group.column / DIM];
            round_group(value * factor * own_scales[k], shared.columns[group.token], Read::Shared::COLUMNS, group.at,
                        lane);
        }
    }
    if constexpr (!EARLY_DOWN) {
        Read::load_down(down, down_rows, down_held);
    }
    __syncthreads();
    if constexpr (APART) {
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            const int t = turn + k * TURNS;
            if (deals && t < tokens) {
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < COPIES; ++c) {
                    sum = fmaf(into[c], shared.normed[t][c][lane], sum);
                }
                sum = warp_sum(sum);
                if (lane == 0) {
                    parts[(t * COPIES + copy) * PARTS + b] = sum;
                }
            }
        }
    }
    Read::multiply(down_held, down_rows, tokens, shared, room);
    if constexpr (!WIDE) {
        Read::load_up(up, up_held);
    }
    grid_barrier(arrived, sense, blocks, WAITER);
    if constexpr (WIDE) {
        Read::load_up(up, up_held);
    }

    Read::join(projected, parts, injected, down_rows, blocks, tokens, shared, room);
    grid_barrier(arrived, sense, blocks, WAITER);

    if (b >= PARTS) {
        return;
    }
    constexpr int LOW_QUADS = PERSIST_TOKENS * Read::Room::LOW_ROW / 16;
    static_assert(Read::Room::LOW_ROW % 16 == 0 && LOW_QUADS <= Read::THREADS, "a quad a thread");
    if (threadIdx.x < tokens * Read::Room::LOW_ROW / 16) {
        const int4* low = reinterpret_cast<const int4*>(room.low(b % LOW_COPIES));
        reinterpret_cast<int4*>(shared.low)[threadIdx.x] = __ldcg(low + threadIdx.x);
    }
    __syncthreads();
    Read::gate(up_held, tokens, shared);
    __syncthreads();
    if (warp < tokens) {
        float total = 0.0f;
#pragma unroll
        for (int c = 0; c < COPIES; ++c) {
            total += shared.normed[warp][c][lane] * sigmoid(shared.gates[warp][c][lane]);
        }
        const float value = total / COPIES;
        mixed[static_cast<size_t>(warp) * DIM + first_col] = value;
        if (rows != nullptr) {
            round_group(value, rows + warp * int8_row_bytes(DIM), DIM, b, lane);
        }
    }
}

#define HYPER_READ_COLUMNS(Arch, down_name, Down, up_name, Up, copies, dim, rank, apart, suffix)                       \
    extern "C" __global__ void __launch_bounds__(32 * COLUMN_WARPS, 1)                                                 \
        hyper_read_columns_##down_name##_##up_name##_##copies##_##dim##_##rank##suffix(                                \
            const float* __restrict__ streams, const float* __restrict__ weight, const Down::Block* __restrict__ down, \
            const Up::Block* __restrict__ up, const uint16_t* __restrict__ inject, float* projected,                   \
            float* __restrict__ mixed, uint8_t* __restrict__ rows, float* __restrict__ injected, uint8_t* room,        \
            float* sums, unsigned* arrived, int down_rows, int blocks, float eps, int tokens) {                        \
        hyper_read_columns<Arch, Down, Up, copies, dim, rank, apart>(streams, weight, down, up, inject, projected,     \
                                                                     mixed, rows, injected, room, sums, arrived,       \
                                                                     down_rows, blocks, eps, tokens);                  \
    }

// The read of HYPER_READ_COLUMNS that adds the write that waits for it first: `out`, or its parts with `picks` picked
// experts a token.
#define HYPER_WRITE_READ_COLUMNS(Arch, down_name, Down, up_name, Up, copies, dim, rank, apart, picks, suffix)          \
    extern "C" __global__ void __launch_bounds__(32 * COLUMN_WARPS, 1)                                                 \
        hyper_write_read_columns_##down_name##_##up_name##_##copies##_##dim##_##rank##suffix(                          \
            float* streams, const float* __restrict__ weight, const Down::Block* __restrict__ down,                    \
            const Up::Block* __restrict__ up, const uint16_t* __restrict__ inject, float* projected,                   \
            float* __restrict__ mixed, uint8_t* __restrict__ rows, float* __restrict__ injected, uint8_t* room,        \
            float* sums, unsigned* arrived, int down_rows, int blocks, float eps, int tokens,                          \
            const float* __restrict__ out, const float* __restrict__ gates, const float* __restrict__ picked,          \
            const float* __restrict__ injections, int stride, int from) {                                              \
        hyper_read_columns<Arch, Down, Up, copies, dim, rank, apart>(                                                  \
            streams, weight, down, up, inject, projected, mixed, rows, injected, room, sums, arrived, down_rows,       \
            blocks, eps, tokens, WaitingWrite<picks>{streams, out, gates, picked, injections, stride, from});          \
    }
