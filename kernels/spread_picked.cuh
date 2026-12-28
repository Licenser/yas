// Products of the matrices that a few int8 tokens pick from a table on the GPU: a block to a multiprocessor, whose
// warps read the tokens from its shared memory, and the rows of all matrices picked dealt out as in `spread.cuh`.

#pragma once

#include "spread.cuh"

// Most picks of a run.
constexpr uint32_t PICKED_MOST = 128;

// Tokens a warp multiplies its rows with at once.
constexpr int PICKED_TOKENS = 4;

// How often the shares of a lane of a row with `LANES` lanes are added in halves: once a bit of their number.
template <uint32_t LANES>
constexpr uint32_t PICKED_HALVINGS = LANES == 8 ? 2 : 3;

// What a block keeps of a run's picks past its staged rows: the matrix each names, the picks that name the same one and
// those that name one first, a bit each, and the latter in order; then the decoder's bytes for positive values.
struct PickedRun {
    uint32_t named[PICKED_MOST];
    uint4 alike[PICKED_MOST];
    uint4 first;
    uint8_t distinct[PICKED_MOST];
    uint32_t positive;
};
static_assert(sizeof(PickedRun) == 2720, "the shared memory that yas gives a block for it");

// The number of the lowest of 128 bits that is set, PICKED_MOST where none is.
__device__ __forceinline__ uint32_t lowest_bit(const uint4& bits) {
    return bits.x   ? __ffs(bits.x) - 1
           : bits.y ? __ffs(bits.y) + 31
           : bits.z ? __ffs(bits.z) + 63
           : bits.w ? __ffs(bits.w) + 95
                    : PICKED_MOST;
}

// Clears the lowest of 128 bits that is set.
__device__ __forceinline__ void clear_lowest(uint4& bits) {
    if (bits.x) {
        bits.x &= bits.x - 1;
    } else if (bits.y) {
        bits.y &= bits.y - 1;
    } else if (bits.z) {
        bits.z &= bits.z - 1;
    } else {
        bits.w &= bits.w - 1;
    }
}

// How many of 128 bits below number `end` are set.
__device__ __forceinline__ uint32_t bits_below(const uint4& bits, uint32_t end) {
    const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
    uint32_t set = 0;
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t here = end <= 32 * k ? 0 : end >= 32 * k + 32 ? 0xFFFFFFFF : (1u << end % 32) - 1;
        set += __popc(words[k] & here);
    }
    return set;
}

// Fills `run` with the `count` picks of `picks`.
__device__ __forceinline__ void note_picks(PickedRun& run, const uint32_t* picks, uint32_t count) {
    const uint32_t me = threadIdx.x;
    if (me >= PICKED_MOST) {
        __syncthreads();
        __syncthreads();
        return;
    }
    const uint32_t named = me < count ? picks[me] : 0xFFFFFFFF;
    run.named[me] = named;
    __syncthreads();
    uint32_t alike[4];
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        alike[k] = 0;
#pragma unroll 1
        for (uint32_t i = 32 * k; i < min(count, 32 * k + 32); i += 4) {
            const uint4 four = *reinterpret_cast<const uint4*>(run.named + i);
            alike[k] |= ((four.x == named) | (four.y == named) << 1 | (four.z == named) << 2 | (four.w == named) << 3)
                        << i % 32;
        }
    }
    const uint4 bits = make_uint4(alike[0], alike[1], alike[2], alike[3]);
    run.alike[me] = bits;
    const uint32_t first = __ballot_sync(0xffffffffu, me < count && lowest_bit(bits) == me);
    if (me % 32 == 0) {
        (&run.first.x)[me / 32] = first;
    }
    __syncthreads();
    if (me < count && lowest_bit(bits) == me) {
        run.distinct[bits_below(run.first, me)] = me;
    }
}

// Multiplies 32 / LANES rows of the matrix at `w` from `row` on with the staged tokens of the first `tokens` of
// `picks`, each into its pick's products in `out`: the sums of `packed_product`.
template <typename Decoder, uint32_t LANES, int TOKENS>
__device__ __forceinline__ void picked_rows(const uint8_t* w, uint32_t row, const SpreadShape& shape,
                                            const uint32_t (&picks)[PICKED_TOKENS], int tokens, uint32_t per_row,
                                            uint32_t staged_bytes, float* out) {
    if constexpr (TOKENS > 1) {
        if (tokens < TOKENS) {
            picked_rows<Decoder, LANES, TOKENS - 1>(w, row, shape, picks, tokens, per_row, staged_bytes, out);
            return;
        }
    }
    constexpr uint32_t EACH = 32 / LANES, HALVINGS = PICKED_HALVINGS<LANES>;
    static_assert(1u << HALVINGS == EACH, "a lane's shares of a row added in halves");
    const uint32_t lane = threadIdx.x % LANES, chunks = shape.cols / 64;
    row += threadIdx.x % 32 / LANES;
    uint32_t x[TOKENS];
    float kept[HALVINGS][TOKENS], sums[TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        x[t] = Decoder::TABLES + picks[t] / per_row * staged_bytes;
#pragma unroll
        for (uint32_t k = 0; k < HALVINGS; ++k) {
            kept[k][t] = 0.0f;
        }
    }
#pragma unroll 1
    for (uint32_t n = 0; n < EACH; ++n) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            sums[t] = 0.0f;
        }
        // The lanes that a warp's shuffles add first come one after the other: their numbers' bits are reversed.
#pragma unroll 1
        for (uint32_t chunk = lane + (__brev(n) >> (32 - HALVINGS)) * LANES; chunk < chunks; chunk += 32) {
            SpreadLanes<Decoder, 1>::add(w, row * shape.row_bytes, chunk, shape, x, sums);
        }
        add_turn(n, kept, sums);
    }
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        const float sum = row_sum(sums[t], LANES);
        if (lane == 0) {
            out[static_cast<size_t>(picks[t]) * shape.rows + row] = sum;
        }
    }
}

// The picked kernel's products for `runs` runs of `span` matrices of `table`, whose `count` picks read `per_row` after
// another the same of the int8 rows `x`: each warp of the blocks takes the same share of the rows of all matrices that
// the picks name, each matrix once for all picks that name it, and leaves those whose address in `table` is 0.
template <typename Decoder, uint32_t LANES>
__device__ __forceinline__ void spread_picked(const uint8_t* const* table, const uint32_t* picks, const uint8_t* x,
                                              float* out, int rows, int cols, int per_row, int count, int span,
                                              int runs) {
    constexpr uint32_t ROWS = 32 / LANES;
    SpreadShape shape{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                      static_cast<uint32_t>(cols) / 256 * Decoder::BYTES, 0, 0};
    const uint32_t staged_bytes = (static_cast<uint32_t>(int8_row_bytes(cols)) + 63) & ~63u, staged = count / per_row;
    PickedRun& run = shared_at<PickedRun>(Decoder::TABLES + staged * staged_bytes);
    spread_stage<Decoder, Int8Tokens>(InOrder{}, staged, x, cols, staged_bytes);
    if (threadIdx.x == 0) {
        run.positive = Decoder::POSITIVE;
    }
    note_picks(run, picks, count);
    __syncthreads();
    shape.positive = run.positive;
    const uint32_t distinct = bits_below(run.first, PICKED_MOST), each = shape.rows / ROWS;
    for (uint32_t i = blockIdx.x + gridDim.x * (threadIdx.x / 32); i < runs * distinct * each;
         i += gridDim.x * (SPREAD_THREADS / 32)) {
        const uint32_t m = i / each, r = m / distinct, pick = run.distinct[m - r * distinct];
        const uint8_t* w = table[r * span + run.named[pick]];
        if (w == nullptr) {
            continue;
        }
        __builtin_assume(__isGlobal(w));
        float* to = out + static_cast<size_t>(r) * count * rows;
        uint4 alike = run.alike[pick];
        uint32_t next = pick;
#pragma unroll 1
        while (next < PICKED_MOST) {
            uint32_t four[PICKED_TOKENS];
            int tokens = 0;
#pragma unroll
            for (int t = 0; t < PICKED_TOKENS; ++t) {
                four[t] = next;
                tokens += next < PICKED_MOST;
                clear_lowest(alike);
                next = lowest_bit(alike);
            }
            const uint32_t row = (i - m * each) * ROWS;
            picked_rows<Decoder, LANES, PICKED_TOKENS>(w, row, shape, four, tokens, per_row, staged_bytes, to);
        }
    }
}

// Where a warp is in its share of the picked rows: at the `i`th rows, in turn `n`, `row_at` bytes into the matrix `w`.
struct PickedPlace {
    uint32_t i, n, chunk, row_at;
    const uint8_t* w;
};

// `spread_picked` for one token's int8 row `x`, a lane's next weights loaded while it multiplies those before.
template <typename Decoder, uint32_t LANES>
__device__ __forceinline__ void spread_picked_single(const uint8_t* const* table, const uint32_t* picks,
                                                     const uint8_t* x, float* out, int rows, int cols, int count,
                                                     int span, int runs) {
    constexpr uint32_t ROWS = 32 / LANES, HALVINGS = PICKED_HALVINGS<LANES>;
    static_assert(1u << HALVINGS == ROWS, "a turn of a row's lanes for each row of a warp");
    using Lanes = SpreadLanes<Decoder, 1>;
    const uint32_t me = threadIdx.x, lane = me % LANES, matrices = runs * count;
    SpreadShape shape{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                      static_cast<uint32_t>(cols) / 256 * Decoder::BYTES, 0, 0};
    const uint32_t staged_bytes = (static_cast<uint32_t>(int8_row_bytes(cols)) + 63) & ~63u;
    const uint32_t addresses = Decoder::TABLES + staged_bytes;
    const uint32_t positive_at = addresses + matrices * sizeof(uint64_t);
    const uint32_t named = me < matrices ? picks[me % count] : 0;
    uint64_t address = 0;
    spread_stage<Decoder, Int8Tokens>(InOrder{}, 1, x, cols, staged_bytes, [&] {
        if (me < matrices) {
            address = reinterpret_cast<uint64_t>(table[me / count * span + named]);
        }
    });
    if (me < matrices) {
        shared_at<uint64_t>(addresses + me * sizeof(uint64_t)) = address;
    }
    if (me == 0) {
        shared_at<uint32_t>(positive_at) = Decoder::POSITIVE;
    }
    __syncthreads();
    shape.positive = shared_at<uint32_t>(positive_at);
    const uint32_t chunks = shape.cols / 64, each = shape.rows / ROWS, all = matrices * each;
    const uint32_t token[1] = {Decoder::TABLES};
    // Turns come in the order that shuffles add lanes.
    const auto first_chunk = [&](uint32_t n) { return lane + (__brev(n) >> (32 - HALVINGS)) * LANES; };
    // Goes to the first rows from the `place.i`th on of a matrix there is.
    const auto begin = [&](PickedPlace& place) {
#pragma unroll 1
        for (; place.i < all; place.i += gridDim.x * (SPREAD_THREADS / 32)) {
            const uint32_t m = place.i / each;
            const auto* w = reinterpret_cast<const uint8_t*>(shared_at<uint64_t>(addresses + m * sizeof(uint64_t)));
            if (w != nullptr) {
                __builtin_assume(__isGlobal(w));
                place.w = w;
                place.n = 0;
                place.chunk = first_chunk(0);
                place.row_at = ((place.i - m * each) * ROWS + me % 32 / LANES) * shape.row_bytes;
                return;
            }
        }
    };
    PickedPlace next;
    next.i = blockIdx.x + gridDim.x * (me / 32);
    begin(next);
    if (next.i >= all) {
        return;
    }
    typename Decoder::Chunk coming = Lanes::load(next.w, next.row_at, next.chunk);
    float kept[HALVINGS][1] = {}, sums[1] = {0.0f};
#pragma unroll 1
    for (bool more = true; more;) {
        const PickedPlace now = next;
        const typename Decoder::Chunk loaded = coming;
        // The turn of the next chunk: the last turns of a row of under 32 chunks have none.
        uint32_t turn = now.n;
        next.chunk += 32;
#pragma unroll 1
        while (next.chunk >= chunks && ++turn < ROWS) {
            next.chunk = first_chunk(turn);
        }
        if (turn == ROWS) {
            next.i += gridDim.x * (SPREAD_THREADS / 32);
            begin(next);
        } else {
            next.n = turn;
        }
        more = next.i < all;
        if (more) {
            coming = Lanes::load(next.w, next.row_at, next.chunk);
        }
        Lanes::add_loaded(loaded, now.row_at, now.chunk, shape, token, sums);
#pragma unroll 1
        for (uint32_t n = now.n; n < turn; ++n) {
            add_turn(n, kept, sums);
            if (n + 1 == ROWS) {
                const float sum = row_sum(sums[0], LANES);
                if (lane == 0) {
                    // A matrix's products follow another's, as its rows do.
                    out[static_cast<size_t>(now.i) * ROWS + me % 32 / LANES] = sum;
                }
            }
            sums[0] = 0.0f;
        }
    }
}

#define SPREAD_PICKED_IN(LANES, name, Decoder)                                                                   \
    extern "C" __global__ void __launch_bounds__(SPREAD_THREADS, 1)                                              \
        int8_spread_picked_##name(const uint8_t* const* table, const uint32_t* picks, const uint8_t* x,          \
                                  float* out, int rows, int cols, int per_row, int count, int span, int runs) {  \
        spread_picked<Decoder, LANES>(table, picks, x, out, rows, cols, per_row, count, span, runs);             \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(SPREAD_THREADS, 1)                                              \
        int8_spread_picked_##name##_1(const uint8_t* const* table, const uint32_t* picks, const uint8_t* x,      \
                                      float* out, int rows, int cols, int, int count, int span, int runs) {      \
        spread_picked_single<Decoder, LANES>(table, picks, x, out, rows, cols, count, span, runs);               \
    }

// Rows of eight lanes each, and of four where eight do not divide the steps.
#define SPREAD_PICKED(name, Decoder) SPREAD_PICKED_IN(8, name, Decoder) SPREAD_PICKED_IN(4, narrow_##name, Decoder)

// TODO: the same by the pairs' decoders, for yas to time: a median 1 to 5% less by type on an RTX 2080 Ti, -9 to 2% on an A40.
SPREAD_PICKED(iq2_xxs, Iq2XxsSpread)
// TODO: time iq2_xs, iq1_m and iq1_s.
SPREAD_PICKED(iq2_xs, Iq2XsSpread)
SPREAD_PICKED(iq1_m, Iq1MSpread)
SPREAD_PICKED(iq3_xxs, Iq3XxsSpread)
SPREAD_PICKED(iq3_s, Iq3SSpread)
SPREAD_PICKED(iq2_s, Iq2SSpread)
SPREAD_PICKED(iq1_s, Iq1SSpread)
