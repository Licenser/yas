// Products of matrices with a few int8 tokens each: a block to a multiprocessor, whose warps read the tokens from its
// shared memory, and the rows of all matrices dealt out to the warps of all blocks.

#pragma once

#include "matrix.cuh"
#include "reduce.cuh"

// Most threads of a block: with up to as many warps the registers hold four tokens' sums, with more they spill.
constexpr int SPREAD_THREADS = 24 * 32;

// Most matrices, tokens of all of them, and rows of tokens a launch takes.
constexpr int SPREAD_MATRICES = 64, SPREAD_PICKS = 256, SPREAD_ROWS = 128;

// Most tokens of a matrix: in warps that hold the sums of several rows, and in those of one row.
constexpr int SPREAD_FEW = 4, SPREAD_MOST = 8;

// The matrices of a launch: matrix `m` at `at[m]` multiplies the tokens `first[m]` to `first[m + 1]`, each into a row
// of products, the first of them `out[m]`; token `i` is row `row[i]` of those its block stages, and `staged` names the
// rows of the tokens that the blocks stage, a group's after another's.
struct Spread {
    uint32_t staged[SPREAD_ROWS];
    const uint8_t* at[SPREAD_MATRICES];
    uint32_t out[SPREAD_MATRICES];
    uint16_t first[SPREAD_MATRICES + 1];
    uint8_t row[SPREAD_PICKS];
};

// The grids' entries as two bits a value: a magnitude's rank, or a value of -1, 0 or 1 plus 1.
__device__ uint16_t iq2xxs_ranks[256];
__device__ uint16_t iq2xs_ranks[512];
__device__ uint16_t iq1s_ranks[2048];

// A block's shared memory: the decoder's tables, the staged rows, then the decoder's bytes for positive values.
extern __shared__ __align__(128) uint8_t spread_shared[];

template <typename T>
__device__ __forceinline__ T& shared_at(uint32_t at) {
    return *reinterpret_cast<T*>(spread_shared + at);
}

template <typename T>
__device__ __forceinline__ T global_at(const uint8_t* from, uint32_t at) {
    return *reinterpret_cast<const T*>(from + at);
}

// Eight ranks of two bits, a nibble each.
__device__ __forceinline__ uint32_t to_nibbles(uint32_t ranks) {
    ranks = (ranks | ranks << 8) & 0x00FF00FF;
    ranks = (ranks | ranks << 4) & 0x0F0F0F0F;
    return (ranks | ranks << 2) & 0x33333333;
}

// Each decoder fills its tables from its grid's words, loads the words of a chunk, 64 columns in part `part` of the
// block at `block` bytes into `w`, and gives its levels, four to a word, the integer scale of each 64 / SCALES of them,
// and the factor of those scales.

// The N words of 2-byte aligned bytes at `at`, as the aligned words they lie in.
template <int N>
struct Words {
    uint32_t w[N];
    uint32_t last;
    __device__ __forceinline__ static Words load(const uint8_t* w, uint32_t at) {
        Words words;
        const uint8_t* from = w + (at & ~3u);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            words.w[i] = global_at<uint32_t>(from, 4 * i);
        }
        words.last = at & 2 ? global_at<uint16_t>(from, 4 * N) : 0;
        return words;
    }
    __device__ __forceinline__ uint32_t word(int i, uint32_t at) const {
        return __funnelshift_r(w[i], i < N - 1 ? w[i + 1] : last, 8 * (at & 2));
    }
};

// The same as the aligned pairs of words they lie in, for an even N and a `w` aligned to 8 bytes.
// TODO: time them in `experts_few.cuh` and `spread_halves.cuh` too: the int8 tiles' floats take 3 to 7% less on an RTX 2080 Ti.
template <int N>
struct WordPairs {
    uint2 pairs[N / 2 + 1];
    __device__ __forceinline__ static WordPairs load(const uint8_t* w, uint32_t at) {
        WordPairs words;
        const uint8_t* from = w + (at & ~7u);
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            words.pairs[i] = global_at<uint2>(from, 8 * i);
        }
        words.pairs[N / 2] = at & 6 ? global_at<uint2>(from, 4 * N) : make_uint2(0, 0);
        return words;
    }
    __device__ __forceinline__ uint32_t held(int i) const { return i % 2 ? pairs[i / 2].y : pairs[i / 2].x; }
    __device__ __forceinline__ uint32_t word(int i, uint32_t at) const {
        const uint32_t low = at & 4 ? held(i + 1) : held(i), high = at & 4 ? held(i + 2) : held(i + 1);
        return __funnelshift_r(low, high, 8 * (at & 2));
    }
};

// What the IQ2 decoders share: 8 values to an entry's ranks and seven sign bits.
template <int GRID_ENTRIES>
struct Iq2Spread {
    static constexpr uint32_t WORDS = GRID_ENTRIES / 2, SIGNS = 4 * GRID_ENTRIES, TABLES = SIGNS + 4 * 128;
    static constexpr uint32_t POSITIVE = IQ2_POSITIVE;
    __device__ __forceinline__ static void fill(uint32_t i, uint32_t word) {
        shared_at<uint32_t>(8 * i) = to_nibbles(word & 0xFFFF);
        shared_at<uint32_t>(8 * i + 4) = to_nibbles(word >> 16);
    }
    __device__ __forceinline__ static void fill_signs() { iq2_signs(&shared_at<uint32_t>(SIGNS)); }
    // The levels of an entry and its signs, each given as its word's offset in its table.
    __device__ __forceinline__ static void levels(uint32_t entry, uint32_t signs, uint32_t positive, uint32_t* q) {
        const uint32_t code = shared_at<uint32_t>(entry) | shared_at<uint32_t>(SIGNS + signs);
        q[0] = pick_bytes(positive, IQ2_NEGATIVE, code);
        q[1] = pick_bytes(positive, IQ2_NEGATIVE, code >> 16);
    }
};

template <template <int> typename Loaded>
struct Iq2XxsSpreadBy : Iq2Spread<256> {
    static constexpr uint32_t BYTES = 66;
    static constexpr int SCALES = 2;
    struct Chunk {
        Loaded<4> words;
        uint16_t d;
    };
    __device__ __forceinline__ static const void* grid() { return iq2xxs_ranks; }
    __device__ __forceinline__ static Chunk load(const uint8_t* w, uint32_t block, uint32_t part) {
        return {Loaded<4>::load(w, block + 2 + 16 * part), global_at<uint16_t>(w, block)};
    }
    __device__ __forceinline__ static float decode(const Chunk& chunk, uint32_t block, uint32_t, uint32_t positive,
                                                   uint32_t (&q)[16], int (&s)[SCALES]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t entries = chunk.words.word(2 * i, block + 2), signs = chunk.words.word(2 * i + 1, block + 2);
            s[i] = static_cast<int>(signs >> 27 | 1);
            levels(entries << 2 & 0x3FC, signs << 2 & 0x1FC, positive, q + 8 * i);
#pragma unroll
            for (int k = 1; k < 4; ++k) {
                levels(entries >> (8 * k - 2) & 0x3FC, signs >> (7 * k - 2) & 0x1FC, positive, q + 8 * i + 2 * k);
            }
        }
        return __half2float(__ushort_as_half(chunk.d)) * 0.125f;
    }
};
using Iq2XxsSpread = Iq2XxsSpreadBy<Words>;
using Iq2XxsPairs = Iq2XxsSpreadBy<WordPairs>;

template <template <int> typename Loaded>
struct Iq2XsSpreadBy : Iq2Spread<512> {
    static constexpr uint32_t BYTES = 74;
    static constexpr int SCALES = 4;
    struct Chunk {
        Loaded<4> words;
        uint16_t d, scales;
    };
    __device__ __forceinline__ static const void* grid() { return iq2xs_ranks; }
    __device__ __forceinline__ static Chunk load(const uint8_t* w, uint32_t block, uint32_t part) {
        return {Loaded<4>::load(w, block + 2 + 16 * part), global_at<uint16_t>(w, block),
                global_at<uint16_t>(w, block + 66 + 2 * part)};
    }
    __device__ __forceinline__ static float decode(const Chunk& chunk, uint32_t block, uint32_t, uint32_t positive,
                                                   uint32_t (&q)[16], int (&s)[SCALES]) {
        const uint32_t scales = static_cast<uint32_t>(chunk.scales) << 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = static_cast<int>(scales >> (4 * i) & 0x1E | 1);
            const uint32_t word = chunk.words.word(i, block + 2);
            levels(word << 2 & 0x7FC, word >> 7 & 0x1FC, positive, q + 4 * i);
            levels(word >> 14 & 0x7FC, word >> 23 & 0x1FC, positive, q + 4 * i + 2);
        }
        return __half2float(__ushort_as_half(chunk.d)) * 0.125f;
    }
};
using Iq2XsSpread = Iq2XsSpreadBy<Words>;
using Iq2XsPairs = Iq2XsSpreadBy<WordPairs>;

struct Iq1MSpread {
    // The second half of the table picks the values of the negative delta.
    static constexpr uint32_t ENTRIES = 2048, WORDS = ENTRIES / 2, TABLES = 2 * 4 * ENTRIES, BYTES = 56;
    static constexpr uint32_t POSITIVE = IQ1_POSITIVE;
    static constexpr int SCALES = 4;
    struct Chunk {
        uint2 low, scales;
        uint32_t high;
    };
    __device__ __forceinline__ static const void* grid() { return iq1s_ranks; }
    __device__ __forceinline__ static void fill(uint32_t i, uint32_t word) {
        fill_entry(2 * i, to_nibbles(word & 0xFFFF));
        fill_entry(2 * i + 1, to_nibbles(word >> 16));
    }
    __device__ __forceinline__ static void fill_entry(uint32_t entry, uint32_t ranks) {
        shared_at<uint32_t>(4 * entry) = ranks;
        shared_at<uint32_t>(4 * (ENTRIES + entry)) = ranks | 0x44444444;
    }
    __device__ __forceinline__ static void fill_signs() {}
    __device__ __forceinline__ static Chunk load(const uint8_t* w, uint32_t block, uint32_t part) {
        return {global_at<uint2>(w, block + 8 * part), global_at<uint2>(w, block + 48),
                global_at<uint32_t>(w, block + 32 + 4 * part)};
    }
    __device__ __forceinline__ static float decode(const Chunk& chunk, uint32_t, uint32_t part, uint32_t positive,
                                                   uint32_t (&q)[16], int (&s)[SCALES]) {
        const uint32_t scales = (part & 2 ? chunk.scales.y : chunk.scales.x) >> (16 * (part & 1)) << 1;
        const uint32_t even = chunk.high & 0x0F0F0F0F, odd = chunk.high >> 4 & 0x0F0F0F0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = static_cast<int>(scales >> (3 * i) & 0xE | 1);
            // The offsets of entries `i % 2` and two on of a half of the chunk, each a low byte and a nibble above it.
            const uint32_t selectors = (i & 2 ? 0x7060 : 0x5040) | (i & 1 ? 0x0301 : 0x0200);
            const uint32_t pair = pick_bytes(i & 2 ? chunk.low.y : chunk.low.x, i & 1 ? odd : even, selectors) << 2;
            const uint32_t codes[2] = {shared_at<uint32_t>(pair & 0xFFFF), shared_at<uint32_t>(pair >> 16)};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t* to = q + 8 * (i / 2) + 2 * (i % 2) + 4 * j;
                to[0] = pick_bytes(positive, IQ1_NEGATIVE, codes[j]);
                to[1] = pick_bytes(positive, IQ1_NEGATIVE, codes[j] >> 16);
            }
        }
        // The half scale's nibbles top the four words of scales.
        const uint32_t d = (chunk.scales.x >> 12 & 0x000F000F) | (chunk.scales.y >> 4 & 0x0F000F00);
        return __half2float(__ushort_as_half(static_cast<uint16_t>(d | d >> 12))) * 0.125f;
    }
};

// What the IQ3 decoders share: 4 magnitudes to an entry, and masks of the levels that the signs of two entries negate.
template <int GRID_ENTRIES, int SIGN_ENTRIES>
struct Iq3Spread {
    static constexpr uint32_t WORDS = GRID_ENTRIES, SIGNS = 4 * GRID_ENTRIES, TABLES = SIGNS + 8 * SIGN_ENTRIES;
    static constexpr uint32_t POSITIVE = 0;
    static constexpr int SCALES = 2;
    __device__ __forceinline__ static void fill(uint32_t i, uint32_t word) { shared_at<uint32_t>(4 * i) = word; }
    __device__ __forceinline__ static void fill_signs() {
        if (threadIdx.x < SIGN_ENTRIES) {
            const uint32_t signs = SIGN_ENTRIES == 128 ? with_parity(threadIdx.x) : threadIdx.x;
            shared_at<uint2>(SIGNS + 8 * threadIdx.x) = make_uint2(mask(signs & 0xF), mask(signs >> 4));
        }
    }
    __device__ __forceinline__ static uint32_t mask(uint32_t signs) {
        return (signs * 0x00204081u & 0x01010101u) * 0xFFu;
    }
};

template <template <int> typename Loaded>
struct Iq3XxsSpreadBy : Iq3Spread<256, 128> {
    static constexpr uint32_t BYTES = 98;
    struct Chunk {
        Loaded<4> entries;
        Loaded<2> signs;
        uint16_t d;
    };
    __device__ __forceinline__ static const void* grid() { return iq3xxs_grid; }
    __device__ __forceinline__ static Chunk load(const uint8_t* w, uint32_t block, uint32_t part) {
        return {Loaded<4>::load(w, block + 2 + 16 * part), Loaded<2>::load(w, block + 66 + 8 * part),
                global_at<uint16_t>(w, block)};
    }
    __device__ __forceinline__ static float decode(const Chunk& chunk, uint32_t block, uint32_t, uint32_t,
                                                   uint32_t (&q)[16], int (&s)[SCALES]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t signs = chunk.signs.word(i, block + 2);
            s[i] = static_cast<int>(signs >> 27 | 1);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint2 masks = shared_at<uint2>(SIGNS + (l ? signs >> (7 * l - 3) & 0x3F8 : signs << 3 & 0x3F8));
                const uint32_t two = chunk.entries.word(2 * i + l / 2, block + 2) >> (16 * (l % 2));
                q[8 * i + 2 * l] = negated(shared_at<uint32_t>(two << 2 & 0x3FC), masks.x);
                q[8 * i + 2 * l + 1] = negated(shared_at<uint32_t>(two >> 6 & 0x3FC), masks.y);
            }
        }
        return __half2float(__ushort_as_half(chunk.d)) * 0.25f;
    }
    __device__ __forceinline__ static uint32_t negated(uint32_t levels, uint32_t mask) {
        return (levels ^ mask) + (mask & 0x01010101u);
    }
};
using Iq3XxsSpread = Iq3XxsSpreadBy<Words>;
using Iq3XxsPairs = Iq3XxsSpreadBy<WordPairs>;

template <template <int> typename Loaded>
struct Iq3SSpreadBy : Iq3Spread<512, 256> {
    static constexpr uint32_t BYTES = 110;
    struct Chunk {
        Loaded<4> entries;
        Loaded<2> signs;
        uint16_t d, high;
        uint8_t scales;
    };
    __device__ __forceinline__ static const void* grid() { return iq3s_grid; }
    __device__ __forceinline__ static Chunk load(const uint8_t* w, uint32_t block, uint32_t part) {
        return {Loaded<4>::load(w, block + 2 + 16 * part), Loaded<2>::load(w, block + 74 + 8 * part),
                global_at<uint16_t>(w, block), global_at<uint16_t>(w, block + 66 + 2 * part),
                global_at<uint8_t>(w, block + 106 + part)};
    }
    __device__ __forceinline__ static float decode(const Chunk& chunk, uint32_t block, uint32_t, uint32_t,
                                                   uint32_t (&q)[16], int (&s)[SCALES]) {
        const uint32_t scales = static_cast<uint32_t>(chunk.scales) << 1;
        const uint32_t high = static_cast<uint32_t>(chunk.high) << 10;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t signs = chunk.signs.word(i, block + 2);
            s[i] = static_cast<int>(scales >> (4 * i) & 0x1E | 1);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint2 masks = shared_at<uint2>(SIGNS + (l ? signs >> (8 * l - 3) & 0x7F8 : signs << 3 & 0x7F8));
                const uint32_t two = chunk.entries.word(2 * i + l / 2, block + 2) >> (16 * (l % 2));
                const int e = 8 * i + 2 * l;
                q[e] = negated(shared_at<uint32_t>(two << 2 & 0x3FC | high >> e & 0x400), masks.x);
                q[e + 1] = negated(shared_at<uint32_t>(two >> 6 & 0x3FC | high >> (e + 1) & 0x400), masks.y);
            }
        }
        return __half2float(__ushort_as_half(chunk.d));
    }
    // Odd levels differ from their negatives in all bits but the lowest, set in both.
    __device__ __forceinline__ static uint32_t negated(uint32_t levels, uint32_t mask) {
        return (levels ^ mask) | 0x01010101u;
    }
};
using Iq3SSpread = Iq3SSpreadBy<Words>;
using Iq3SPairs = Iq3SSpreadBy<WordPairs>;

// Eight values' ranks to an entry and their signs, as Iq2Spread has them.
template <template <int> typename Loaded>
struct Iq2SSpreadBy {
    static constexpr uint32_t WORDS = 2 * 1024, SIGNS = 4 * 1024, TABLES = SIGNS + 4 * 256, BYTES = 82;
    static constexpr uint32_t POSITIVE = IQ2_POSITIVE;
    static constexpr int SCALES = 4;
    struct Chunk {
        Loaded<2> entries, signs;
        uint16_t d, high, scales;
    };
    __device__ __forceinline__ static const void* grid() { return iq2s_grid; }
    __device__ __forceinline__ static void fill(uint32_t i, uint32_t word) {
        // Bits 4 and 5 of the magnitudes 8, 25 and 43 are their ranks.
        const uint32_t ranks = word >> 4 & 0x03030303;
        shared_at<uint16_t>(2 * i) = __byte_perm(ranks | ranks >> 4, 0, 0x4420);
    }
    __device__ __forceinline__ static void fill_signs() {
        if (threadIdx.x < 256) {
            uint32_t negative = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                negative |= (threadIdx.x >> k & 1) << (4 * k + 2);
            }
            shared_at<uint32_t>(SIGNS + 4 * threadIdx.x) = negative;
        }
    }
    __device__ __forceinline__ static Chunk load(const uint8_t* w, uint32_t block, uint32_t part) {
        return {Loaded<2>::load(w, block + 2 + 8 * part), Loaded<2>::load(w, block + 34 + 8 * part),
                global_at<uint16_t>(w, block), global_at<uint16_t>(w, block + 66 + 2 * part),
                global_at<uint16_t>(w, block + 74 + 2 * part)};
    }
    __device__ __forceinline__ static float decode(const Chunk& chunk, uint32_t block, uint32_t, uint32_t positive,
                                                   uint32_t (&q)[16], int (&s)[SCALES]) {
        const uint32_t scales = static_cast<uint32_t>(chunk.scales) << 1;
        const uint32_t high = static_cast<uint32_t>(chunk.high) << 10;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = static_cast<int>(scales >> (4 * i) & 0x1E | 1);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = i % 4;
            const uint32_t entries = chunk.entries.word(i / 4, block + 2), signs = chunk.signs.word(i / 4, block + 2);
            const uint32_t entry = (k ? entries >> (8 * k - 2) : entries << 2) & 0x3FC | high >> (2 * i) & 0xC00;
            const uint32_t sign = (k ? signs >> (8 * k - 2) : signs << 2) & 0x3FC;
            const uint32_t code = shared_at<uint32_t>(entry) | shared_at<uint32_t>(SIGNS + sign);
            q[2 * i] = pick_bytes(positive, IQ2_NEGATIVE, code);
            q[2 * i + 1] = pick_bytes(positive, IQ2_NEGATIVE, code >> 16);
        }
        return __half2float(__ushort_as_half(chunk.d)) * 0.125f;
    }
};
using Iq2SSpread = Iq2SSpreadBy<Words>;
using Iq2SPairs = Iq2SSpreadBy<WordPairs>;

template <template <int> typename Loaded>
struct Iq1SSpreadBy {
    static constexpr uint32_t WORDS = 2048 / 2, TABLES = 4 * 2048, BYTES = 50, POSITIVE = IQ1_POSITIVE;
    static constexpr int SCALES = 2;
    struct Chunk {
        Loaded<2> entries;
        uint16_t d, high[2];
    };
    __device__ __forceinline__ static const void* grid() { return iq1s_ranks; }
    __device__ __forceinline__ static void fill(uint32_t i, uint32_t word) {
        shared_at<uint32_t>(8 * i) = to_nibbles(word & 0xFFFF);
        shared_at<uint32_t>(8 * i + 4) = to_nibbles(word >> 16);
    }
    __device__ __forceinline__ static void fill_signs() {}
    __device__ __forceinline__ static Chunk load(const uint8_t* w, uint32_t block, uint32_t part) {
        const uint32_t high = block + 34 + 4 * part;
        return {Loaded<2>::load(w, block + 2 + 8 * part), global_at<uint16_t>(w, block),
                {global_at<uint16_t>(w, high), global_at<uint16_t>(w, high + 2)}};
    }
    __device__ __forceinline__ static float decode(const Chunk& chunk, uint32_t block, uint32_t, uint32_t positive,
                                                   uint32_t (&q)[16], int (&s)[SCALES]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t entries = chunk.entries.word(i, block + 2), high = chunk.high[i];
            s[i] = static_cast<int>(high >> 11 & 0xE | 1);
            const uint32_t levels = high & 0x8000 ? IQ1_NEGATIVE : positive;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t low = (k ? entries >> (8 * k - 2) : entries << 2) & 0x3FC;
                const uint32_t code = shared_at<uint32_t>(low | high << 10 >> (3 * k) & 0x1C00);
                q[8 * i + 2 * k] = pick_bytes(levels, levels, code);
                q[8 * i + 2 * k + 1] = pick_bytes(levels, levels, code >> 16);
            }
        }
        return __half2float(__ushort_as_half(chunk.d)) * 0.125f;
    }
};
using Iq1SSpread = Iq1SSpreadBy<Words>;
using Iq1SPairs = Iq1SSpreadBy<WordPairs>;

// `Decoder` with a chunk's levels and the float scale of each 64 / SCALES of them.
template <typename Decoder>
struct Scaled : Decoder {
    __device__ __forceinline__ static void scaled(const uint8_t* w, uint32_t block, uint32_t part, uint32_t positive,
                                                  uint32_t (&q)[16], float (&d)[Decoder::SCALES]) {
        unpacked(Decoder::load(w, block, part), block, part, positive, q, d);
    }
    __device__ __forceinline__ static void unpacked(const typename Decoder::Chunk& chunk, uint32_t block, uint32_t part,
                                                    uint32_t positive, uint32_t (&q)[16],
                                                    float (&d)[Decoder::SCALES]) {
        int s[Decoder::SCALES];
        const float scale = Decoder::decode(chunk, block, part, positive, q, s);
#pragma unroll
        for (int h = 0; h < Decoder::SCALES; ++h) {
            d[h] = scale * static_cast<float>(s[h]);
        }
    }
};

// How a block stages its tokens: a row's bytes, and where its 16 bytes `quad` go, the first `values` of them levels.
struct Int8Tokens {
    __device__ __forceinline__ static size_t row_bytes(int cols) { return int8_row_bytes(cols); }
    // The values swizzled as `spread_levels` reads them, then the scales.
    __device__ __forceinline__ static uint32_t place(uint32_t quad, uint32_t values) {
        return quad < values ? quad ^ (quad >> 3 & 3) : quad;
    }
};

// The matrices' shape, the bytes of a row, the decoder's positive bytes, and the rows of products from a matrix's one
// token to its next.
struct SpreadShape {
    uint32_t rows, cols, row_bytes, positive, step;
};

// A warp's rows: those of the launch's matrix `matrix` from `row` on, `at` bytes into it.
struct SpreadRows {
    const Spread& spread;
    float* out;
    uint32_t matrix, row, at;
    __device__ __forceinline__ const uint8_t* weights() const {
        const uint8_t* w = spread.at[matrix];
        __builtin_assume(__isGlobal(w));
        return w;
    }
    // Where the product of row `r` of these with the matrix's token `t` goes.
    __device__ __forceinline__ float& product(const SpreadShape& shape, uint32_t t, uint32_t r) const {
        return out[static_cast<size_t>(spread.out[matrix] + t * shape.step) * shape.rows + row + r];
    }
};

// For rows whose weights wait for the tokens.
struct NothingAhead {
    using Tokens = Int8Tokens;
    struct Ahead {};
    __device__ __forceinline__ static void begin(const SpreadRows&, const SpreadShape&, Ahead&) {}
};

// The levels of the staged row at `x` in the 64 columns of `chunk`.
__device__ __forceinline__ void spread_levels(uint32_t x, uint32_t chunk, int (&v)[16]) {
    // Neighbouring lanes' loads are swizzled onto banks of their own.
    const uint32_t first = x + (chunk << 6 | (chunk << 3 & 0x30));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int4 four = shared_at<int4>(first ^ 16 * k);
        v[4 * k] = four.x;
        v[4 * k + 1] = four.y;
        v[4 * k + 2] = four.z;
        v[4 * k + 3] = four.w;
    }
}

// The integer dot products of a decoded chunk with a token's levels `v` there, one to each scale.
// TODO: time one token with each word multiplied as it is decoded: S2_E8P's packed picks take 1 to 10% less on an A40.
template <int SCALES>
__device__ __forceinline__ void spread_dots(const uint32_t (&q)[16], const int (&v)[16], int (&dots)[SCALES]) {
    constexpr int EACH = 16 / SCALES;
#pragma unroll
    for (int h = 0; h < SCALES; ++h) {
        dots[h] = 0;
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            dots[h] = __dp4a(static_cast<int>(q[EACH * h + i]), v[EACH * h + i], dots[h]);
        }
    }
}

// The least power of two no less than COUNT, at most SPREAD_MOST.
template <int COUNT>
constexpr int POWER_OF_TWO = COUNT <= 2 ? COUNT : COUNT <= 4 ? 4 : 8;

// Each of N sums added up over the lanes as `warp_sum` adds one; lane `i * 32 / N` gives the `i`th.
template <int N>
__device__ __forceinline__ float folded(float (&sums)[N], uint32_t lane) {
    int held = N;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        if (held == 1) {
            sums[0] += __shfl_xor_sync(0xffffffffu, sums[0], offset);
            continue;
        }
        // Lanes `offset` apart each keep half of the sums and give the other the rest.
        held /= 2;
#pragma unroll
        for (int i = 0; i < held; ++i) {
            const float keep = lane & offset ? sums[i + held] : sums[i];
            const float give = lane & offset ? sums[i] : sums[i + held];
            sums[i] = keep + __shfl_xor_sync(0xffffffffu, give, offset);
        }
    }
    return sums[0];
}

// A warp's ROWS rows, their sums the floats of the single-token kernels: a chunk a lane a step, then the lanes' sums
// added pairwise. Each row's lanes are another's relabelled, so the chunks past a row's whole steps fill one more.
template <typename Decoder, int ROWS_A_WARP>
struct SpreadLanes : NothingAhead {
    static constexpr int ROWS = ROWS_A_WARP;
    template <int TOKENS>
    __device__ __forceinline__ static void add(const uint8_t* w, uint32_t row_at, uint32_t chunk,
                                               const SpreadShape& shape, const uint32_t (&x)[TOKENS],
                                               float (&sums)[TOKENS]) {
        add_loaded(load(w, row_at, chunk), row_at, chunk, shape, x, sums);
    }
    // The bytes of the row at `row_at` in `chunk`.
    __device__ __forceinline__ static typename Decoder::Chunk load(const uint8_t* w, uint32_t row_at, uint32_t chunk) {
        return Decoder::load(w, row_at + (chunk >> 2) * Decoder::BYTES, chunk & 3);
    }
    // Adds the products of the bytes `loaded` with the tokens.
    template <int TOKENS>
    __device__ __forceinline__ static void add_loaded(const typename Decoder::Chunk& loaded, uint32_t row_at,
                                                      uint32_t chunk, const SpreadShape& shape,
                                                      const uint32_t (&x)[TOKENS], float (&sums)[TOKENS]) {
        const uint32_t block = row_at + (chunk >> 2) * Decoder::BYTES;
        uint32_t q[16];
        float d[Decoder::SCALES];
        Scaled<Decoder>::unpacked(loaded, block, chunk & 3, shape.positive, q, d);
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            int v[16], dots[Decoder::SCALES];
            spread_levels(x[t], chunk, v);
            spread_dots(q, v, dots);
            const float2 x_scale = shared_at<float2>(x[t] + shape.cols + 8 * chunk);
#pragma unroll
            for (int h = 0; h < Decoder::SCALES; ++h) {
                const float each = 2 * h < Decoder::SCALES ? x_scale.x : x_scale.y;
                sums[t] = fmaf(static_cast<float>(dots[h]) * each, d[h], sums[t]);
            }
        }
    }
    template <int TOKENS>
    __device__ __forceinline__ static void run(const SpreadRows& to, const SpreadShape& shape,
                                               const uint32_t (&x)[TOKENS], Ahead&) {
        constexpr uint32_t LANES = 32 / ROWS;
        const uint32_t lane = threadIdx.x % 32, chunks = shape.cols / 64, steps = chunks / 32, mine = lane / LANES;
        const uint8_t* w = to.weights();
        float sums[ROWS][TOKENS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                sums[r][t] = 0.0f;
            }
#pragma unroll 1
            for (uint32_t step = 0; step < steps; ++step) {
                add(w, to.at + r * shape.row_bytes, 32 * step + (lane ^ LANES * r), shape, x, sums[r]);
            }
        }
        if (lane % LANES < chunks % 32) {
            float sum[TOKENS];
#pragma unroll
            for (int i = 0; i < ROWS * TOKENS; ++i) {
                const int r = i / TOKENS, t = i % TOKENS;
                sum[t] = r == 0 || r == mine ? sums[r][t] : sum[t];
            }
            add(w, to.at + mine * shape.row_bytes, 32 * steps + lane % LANES, shape, x, sum);
#pragma unroll
            for (int i = 0; i < ROWS * TOKENS; ++i) {
                const int r = i / TOKENS, t = i % TOKENS;
                sums[r][t] = r == mine ? sum[t] : sums[r][t];
            }
        }
        constexpr int A_ROW = POWER_OF_TWO<TOKENS>, ALL = ROWS * A_ROW;
        float each[ALL];
#pragma unroll
        for (int i = 0; i < ALL; ++i) {
            each[i] = i % A_ROW < TOKENS ? sums[i / A_ROW][i % A_ROW] : 0.0f;
        }
        const float sum = folded(each, lane);
        const uint32_t i = lane / (32 / ALL), t = i % A_ROW;
        if (lane % (32 / ALL) == 0 && t < TOKENS) {
            to.product(shape, t, i / A_ROW) = sum;
        }
    }
};

// A warp's eight rows, their sums the floats of `whole_products`: four lanes a row take a block of 256 columns a step,
// a pair of them each 128 columns' sum, which the row's sum takes one after another.
template <typename Decoder>
struct SpreadBlocks : NothingAhead {
    static constexpr int ROWS = 8;
    template <int TOKENS>
    __device__ __forceinline__ static void run(const SpreadRows& to, const SpreadShape& shape,
                                               const uint32_t (&x)[TOKENS], Ahead&) {
        constexpr int SCALES = Decoder::SCALES;
        const uint32_t lane = threadIdx.x % 32, part = lane % 4;
        const uint8_t* w = to.weights();
        uint32_t block = to.at + lane / 4 * shape.row_bytes;
        float sums[TOKENS];
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            sums[t] = 0.0f;
        }
#pragma unroll 1
        for (uint32_t chunk = part; chunk < shape.cols / 64; chunk += 4, block += Decoder::BYTES) {
            uint32_t q[16];
            int s[SCALES];
            const float scale = Decoder::decode(Decoder::load(w, block, part), block, part, shape.positive, q, s);
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                int v[16], dots[SCALES], halves[2] = {0, 0};
                spread_levels(x[t], chunk, v);
                spread_dots(q, v, dots);
#pragma unroll
                for (int h = 0; h < SCALES; ++h) {
                    halves[2 * h / SCALES] += dots[h] * s[h];
                }
                const float2 x_scale = shared_at<float2>(x[t] + shape.cols + 8 * chunk);
                const float a = static_cast<float>(halves[0]), b = static_cast<float>(halves[1]);
                // An odd lane goes on from the sum of the lane before it, and the last one adds both pairs' sums.
                const float begun = __shfl_xor_sync(0xffffffffu, fmaf(b, x_scale.y, a * x_scale.x), 1);
                const float sum = fmaf(b, x_scale.y, fmaf(a, x_scale.x, begun));
                const float before = __shfl_xor_sync(0xffffffffu, sum, 2);
                sums[t] = fmaf(sum, scale, fmaf(before, scale, sums[t]));
            }
        }
        if (part == 3) {
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                to.product(shape, t, lane / 4) = sums[t];
            }
        }
    }
};

// A warp's eight rows, their sums the floats of the int8 tiles: four lanes a row take a block of 256 columns a step,
// and the row's sum goes round them, each adding its scales' products in turn.
template <typename Decoder>
struct SpreadTiles : NothingAhead {
    static constexpr int ROWS = 8;
    template <int TOKENS>
    __device__ __forceinline__ static void run(const SpreadRows& to, const SpreadShape& shape,
                                               const uint32_t (&x)[TOKENS], Ahead&) {
        constexpr int SCALES = Decoder::SCALES;
        const uint32_t lane = threadIdx.x % 32, part = lane % 4, before = part == 0 ? lane + 3 : lane - 1;
        const uint8_t* w = to.weights();
        uint32_t block = to.at + lane / 4 * shape.row_bytes;
        float sums[TOKENS];
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            sums[t] = 0.0f;
        }
#pragma unroll 1
        for (uint32_t chunk = part; chunk < shape.cols / 64; chunk += 4, block += Decoder::BYTES) {
            uint32_t q[16];
            float d[SCALES];
            Decoder::scaled(w, block, part, shape.positive, q, d);
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                int v[16], dots[SCALES];
                spread_levels(x[t], chunk, v);
                spread_dots(q, v, dots);
                const float2 x_scale = shared_at<float2>(x[t] + shape.cols + 8 * chunk);
                // Lane `turn` of a row holds its sum at turn `turn`, and lane 0 again after the last.
#pragma unroll
                for (int turn = 0; turn < 4; ++turn) {
#pragma unroll
                    for (int h = 0; h < SCALES; ++h) {
                        const float each = 2 * h < SCALES ? x_scale.x : x_scale.y;
                        sums[t] = fmaf(static_cast<float>(dots[h]) * each, d[h], sums[t]);
                    }
                    sums[t] = __shfl_sync(0xffffffffu, sums[t], before);
                }
            }
        }
        if (part == 0) {
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                to.product(shape, t, lane / 4) = sums[t];
            }
        }
    }
};

// A warp's one row, its sums the floats of the single-token kernels, with the levels and scales of `Levels`.
template <typename Levels>
struct SpreadRow {
    using Tokens = Int8Tokens;
    static constexpr int ROWS = 1, SCALES = 64 / Levels::SCALE;
    // A lane's chunk of 64 columns, `ready` when decoded ahead.
    struct Ahead {
        uint32_t q[16];
        float d[SCALES], m[SCALES];
        bool ready = false;
    };
    template <typename From>
    __device__ __forceinline__ static void decode(const From& from, uint32_t chunk, Ahead& into) {
        const auto* blocks = reinterpret_cast<const typename Levels::Block*>(from.weights() + from.at);
        Levels::decode(blocks, 64 * chunk, reinterpret_cast<int(&)[16]>(into.q), into.d, into.m);
    }
    // Decodes the lane's first chunk, for a kernel to run before it stages the tokens.
    template <typename From>
    __device__ __forceinline__ static void decode_first(const From& from, const SpreadShape& shape, Ahead& ahead) {
        const uint32_t lane = threadIdx.x % 32;
        if (lane < shape.cols / 64) {
            decode(from, lane, ahead);
            ahead.ready = true;
        }
    }
    // The same for matrices with tokens of their own, of a type without minimums.
    template <typename From>
    __device__ __forceinline__ static void begin(const From& from, const SpreadShape& shape, Ahead& ahead) {
        if (!Levels::MINIMUMS) {
            decode_first(from, shape, ahead);
        }
    }
    // The lanes that get each token's product from `summed`.
    template <int TOKENS>
    static constexpr uint32_t LANES = 32 / POWER_OF_TWO<TOKENS>;
    // The row's product with token `lane / LANES<TOKENS>`, in every lane of those tokens.
    template <int TOKENS, typename From>
    __device__ __forceinline__ static float summed(const From& from, const SpreadShape& shape,
                                                   const uint32_t (&x)[TOKENS], Ahead& now) {
        const uint32_t lane = threadIdx.x % 32;
        float sums[TOKENS];
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            sums[t] = 0.0f;
        }
#pragma unroll 1
        for (uint32_t chunk = lane; chunk < shape.cols / 64; chunk += 32) {
            if (!now.ready) {
                decode(from, chunk, now);
            }
            now.ready = false;
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                int v[16], dots[SCALES];
                spread_levels(x[t], chunk, v);
                spread_dots(now.q, v, dots);
                const uint32_t scales = x[t] + shape.cols + 8 * chunk;
                const float2 x_scale = shared_at<float2>(scales);
                const float2 x_sum = SUMMED<Levels> ? shared_at<float2>(scales + shape.cols / 8) : x_scale;
#pragma unroll
                for (int h = 0; h < SCALES; ++h) {
                    const bool low = 2 * h < SCALES;
                    sums[t] = fmaf(static_cast<float>(dots[h]) * (low ? x_scale.x : x_scale.y), now.d[h], sums[t]);
                    if constexpr (SUMMED<Levels>) {
                        sums[t] = fmaf(-(low ? x_sum.x : x_sum.y), now.m[h], sums[t]);
                    }
                }
                if constexpr (ADDED<Levels>) {
                    less_minimums(v, now.m, x_scale.x, x_scale.y, sums[t]);
                }
            }
        }
        constexpr int ALL = POWER_OF_TWO<TOKENS>;
        float each[ALL];
#pragma unroll
        for (int t = 0; t < ALL; ++t) {
            each[t] = t < TOKENS ? sums[t] : 0.0f;
        }
        return folded(each, lane);
    }
    template <int TOKENS, typename To>
    __device__ __forceinline__ static void run(const To& to, const SpreadShape& shape, const uint32_t (&x)[TOKENS],
                                               Ahead& now) {
        const float sum = summed(to, shape, x, now);
        const uint32_t lane = threadIdx.x % 32, t = lane / LANES<TOKENS>;
        if (lane % LANES<TOKENS> == 0 && t < TOKENS) {
            to.product(shape, t, 0) = sum;
        }
    }
};

// What `spread_products` takes in a decoder's place for matrices that decode without tables.
template <typename Levels>
struct NoTables {
    static constexpr uint32_t WORDS = 0, TABLES = 0, POSITIVE = 0;
    static constexpr uint32_t BYTES = 256 / Levels::VALUES * sizeof(typename Levels::Block);
    static constexpr int SCALES = 64 / Levels::SCALE;
    // As `Scaled` gives them.
    __device__ __forceinline__ static void scaled(const uint8_t* w, uint32_t block, uint32_t part, uint32_t,
                                                  uint32_t (&q)[16], float (&d)[SCALES]) {
        float m[SCALES];
        Levels::decode(reinterpret_cast<const typename Levels::Block*>(w + block), 64 * part,
                       reinterpret_cast<int(&)[16]>(q), d, m);
    }
    __device__ __forceinline__ static const void* grid() { return nullptr; }
    __device__ __forceinline__ static void fill(uint32_t, uint32_t) {}
    __device__ __forceinline__ static void fill_signs() {}
};

// Runs `Rows` on `to` for up to TOKENS `tokens`, whose places among the rows staged from `staged` on `row` gives.
template <typename Rows, int TOKENS, typename To, typename Places>
__device__ __forceinline__ void spread_tokens(const To& to, const SpreadShape& shape, uint32_t staged,
                                              uint32_t staged_bytes, Places row, int tokens,
                                              typename Rows::Ahead& ahead) {
    if constexpr (TOKENS > 1) {
        if (tokens < TOKENS) {
            spread_tokens<Rows, TOKENS - 1>(to, shape, staged, staged_bytes, row, tokens, ahead);
            return;
        }
    }
    uint32_t x[TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        x[t] = staged + row[t] * staged_bytes;
    }
    Rows::template run<TOKENS>(to, shape, x, ahead);
}

// Names the rows of tokens in the order they lie.
struct InOrder {
    __device__ __forceinline__ uint32_t operator[](uint32_t row) const { return row; }
};

// Does nothing.
struct Idle {
    __device__ __forceinline__ void operator()() const {}
};

// Fills the block's shared memory with `Decoder`'s tables and the rows of `x`, `meanwhile` run as the first loads come.
// Tables take a block of SPREAD_THREADS threads, the rows one of any warps.
template <typename Decoder, typename Tokens, typename Rows, typename Meanwhile = Idle>
__device__ __forceinline__ void spread_stage(Rows rows, uint32_t count, const uint8_t* x, uint32_t cols,
                                             uint32_t staged_bytes, Meanwhile meanwhile = {}) {
    constexpr uint32_t WORDS = Decoder::WORDS, EACH = (WORDS + SPREAD_THREADS - 1) / SPREAD_THREADS;
    constexpr uint32_t AT_ONCE = 4, NONE = 0xFFFFFFFF;
    const uint32_t me = threadIdx.x, row_bytes = static_cast<uint32_t>(Tokens::row_bytes(cols)), quads = row_bytes / 16;
    const uint32_t values = cols / 16, rows_on = blockDim.x / quads, quads_on = blockDim.x % quads;
    uint32_t words[EACH + 1];
#pragma unroll
    for (uint32_t i = 0; i < EACH; ++i) {
        const uint32_t word = me + i * SPREAD_THREADS;
        words[i] = word < WORDS ? static_cast<const uint32_t*>(Decoder::grid())[word] : 0;
    }
    // A thread's 16 bytes are the block's threads apart, several loads of them under way at once beside the tables'.
    uint32_t row = me / quads, quad = me % quads;
    for (bool filled = false; !filled || row < count; filled = true) {
        int4 got[AT_ONCE];
        uint32_t to[AT_ONCE];
#pragma unroll
        for (uint32_t k = 0; k < AT_ONCE; ++k) {
            to[k] = NONE;
            if (row < count) {
                to[k] = row * staged_bytes + 16 * Tokens::place(quad, values);
                got[k] = global_at<int4>(x + static_cast<size_t>(rows[row]) * row_bytes, 16 * quad);
            }
            row += rows_on + (quad + quads_on >= quads);
            quad += quad + quads_on >= quads ? quads_on - quads : quads_on;
        }
        if (!filled) {
            meanwhile();
            Decoder::fill_signs();
#pragma unroll
            for (uint32_t i = 0; i < EACH; ++i) {
                const uint32_t word = me + i * SPREAD_THREADS;
                if (word < WORDS) {
                    Decoder::fill(word, words[i]);
                }
            }
        }
#pragma unroll
        for (uint32_t k = 0; k < AT_ONCE; ++k) {
            if (to[k] != NONE) {
                shared_at<int4>(Decoder::TABLES + to[k]) = got[k];
            }
        }
    }
}

// The `i`th ROWS rows of the launch's matrices from `from` on.
template <typename Rows>
__device__ __forceinline__ SpreadRows rows_at(const Spread& spread, uint32_t from, uint32_t i, const SpreadShape& shape,
                                              float* out) {
    const uint32_t each = shape.rows / Rows::ROWS, m = i / each, row = (i - m * each) * Rows::ROWS;
    return {spread, out, from + m, row, row * shape.row_bytes};
}

// A block of the launch's group `blockIdx.y`, of `count` matrices and `staged_rows` tokens as every group: each warp of
// the group's blocks takes the same share of its matrices' rows, ROWS of `Rows` at a time.
template <typename Decoder, typename Rows, int TOKENS>
__device__ __forceinline__ void spread_products(const Spread& spread, int count, int staged_rows, const uint8_t* x,
                                                float* out, int rows, int cols, int step) {
    SpreadShape shape{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                      static_cast<uint32_t>(cols) * Decoder::BYTES / 256, 0, static_cast<uint32_t>(step)};
    const uint32_t from = blockIdx.y * count, all = shape.rows / Rows::ROWS * count;
    uint32_t i = blockIdx.x + gridDim.x * (threadIdx.x / 32);
    typename Rows::Ahead ahead;
    // A first chunk decoded before the tokens are staged gives this kernel's products sooner on the GPUs timed.
    if (i < all) {
        Rows::begin(rows_at<Rows>(spread, from, i, shape, out), shape, ahead);
    }
    const uint32_t staged_bytes = (static_cast<uint32_t>(Rows::Tokens::row_bytes(cols)) + 63) & ~63u;
    const uint32_t positive_at = Decoder::TABLES + staged_rows * staged_bytes;
    spread_stage<Decoder, typename Rows::Tokens>(spread.staged + blockIdx.y * staged_rows, staged_rows, x, cols,
                                                 staged_bytes);
    if (threadIdx.x == 0) {
        shared_at<uint32_t>(positive_at) = Decoder::POSITIVE;
    }
    __syncthreads();
    // Read from shared memory, the positive bytes stay in a register rather than being set anew for each use.
    shape.positive = shared_at<uint32_t>(positive_at);
    for (; i < all; i += gridDim.x * (blockDim.x / 32)) {
        const SpreadRows to = rows_at<Rows>(spread, from, i, shape, out);
        const uint32_t first = spread.first[to.matrix], tokens = spread.first[to.matrix + 1] - first;
        spread_tokens<Rows, TOKENS>(to, shape, Decoder::TABLES, staged_bytes, spread.row + first, tokens, ahead);
    }
}

#define SPREAD_PRODUCTS(name, Decoder, Rows, TOKENS)                                                             \
    extern "C" __global__ void __launch_bounds__(SPREAD_THREADS, 1)                                              \
        name(int rows, int cols, int count, int staged_rows, int step, const uint8_t* x, float* out,             \
             const __grid_constant__ Spread spread) {                                                            \
        spread_products<Decoder, Rows, TOKENS>(spread, count, staged_rows, x, out, rows, cols, step);            \
    }

// The products a single token's kernels give: for up to SPREAD_FEW tokens, and for one where rows end in few chunks.
#define SPREAD_SINGLE(name, Decoder)                                                                             \
    using Decoder##Two = SpreadLanes<Decoder, 2>;                                                                \
    using Decoder##Eight = SpreadLanes<Decoder, 8>;                                                              \
    SPREAD_PRODUCTS(int8_spread_##name##_2, Decoder, Decoder##Two, SPREAD_FEW)                                   \
    SPREAD_PRODUCTS(int8_spread_##name##_8, Decoder, Decoder##Eight, 1)

SPREAD_SINGLE(iq2_xxs, Iq2XxsSpread)
SPREAD_SINGLE(iq2_xs, Iq2XsSpread)
SPREAD_SINGLE(iq1_m, Iq1MSpread)
SPREAD_SINGLE(iq3_xxs, Iq3XxsSpread)
SPREAD_SINGLE(iq3_s, Iq3SSpread)
SPREAD_SINGLE(iq2_s, Iq2SSpread)
SPREAD_SINGLE(iq1_s, Iq1SSpread)

// The same with 8 bytes a load, for the types whose blocks align to fewer.
SPREAD_SINGLE(pairs_iq2_xxs, Iq2XxsPairs)
SPREAD_SINGLE(pairs_iq2_xs, Iq2XsPairs)
SPREAD_SINGLE(pairs_iq3_xxs, Iq3XxsPairs)
SPREAD_SINGLE(pairs_iq3_s, Iq3SPairs)
SPREAD_SINGLE(pairs_iq2_s, Iq2SPairs)
SPREAD_SINGLE(pairs_iq1_s, Iq1SPairs)

// A warp's row where all matrices read the same tokens: row `row`, `at` bytes into the matrix of `rows` rows at `w`.
struct OneRowOf {
    const uint8_t* w;
    float* out;
    uint32_t rows, row, at;
    __device__ __forceinline__ const uint8_t* weights() const {
        __builtin_assume(__isGlobal(w));
        return w;
    }
    // Where the row's product with token `t` goes, a token's products after another's.
    __device__ __forceinline__ float& product(const SpreadShape&, uint32_t t, uint32_t r) const {
        return out[static_cast<size_t>(t) * rows + row + r];
    }
};

// Row `i` of all rows of `matrices`, whose `first` name each matrix's first among them.
__device__ __forceinline__ OneRowOf one_row_at(const OneRow& matrices, uint32_t i, uint32_t row_bytes) {
    const void* w = matrices.at[0];
    float* out = matrices.out[0];
    int rows = matrices.rows[0], first = 0;
    // Selects keep the struct in the parameter bank.
#pragma unroll
    for (int m = 1; m < MOST_MATRICES; ++m) {
        const bool here = static_cast<int>(i) >= matrices.first[m];
        w = here ? matrices.at[m] : w;
        out = here ? matrices.out[m] : out;
        rows = here ? matrices.rows[m] : rows;
        first = here ? matrices.first[m] : first;
    }
    const uint32_t row = i - first;
    return {static_cast<const uint8_t*>(w), out, static_cast<uint32_t>(rows), row, row * row_bytes};
}

// Spreads `all_rows` rows over the blocks' warps, `row_at(i, bytes)` the `i`th of `bytes` each, and runs `Rows` on each
// with the `tokens` int8 rows from `x` on. AHEAD, a warp decodes its first row's first chunk before the tokens are staged.
template <typename Levels, typename Rows, bool AHEAD, typename RowAt>
__device__ __forceinline__ void spread_same_tokens(RowAt row_at, const uint8_t* x, int cols, int tokens, int all_rows) {
    const SpreadShape shape{0, static_cast<uint32_t>(cols), static_cast<uint32_t>(cols) * NoTables<Levels>::BYTES / 256,
                            0, 1};
    const uint32_t all = all_rows, staged_bytes = (static_cast<uint32_t>(int8_row_bytes(cols)) + 63) & ~63u;
    typename Rows::Ahead ahead;
    uint32_t i = blockIdx.x + gridDim.x * (threadIdx.x / 32);
    if (AHEAD && i < all) {
        Rows::decode_first(row_at(i, shape.row_bytes), shape, ahead);
    }
    spread_stage<NoTables<Levels>, Int8Tokens>(InOrder{}, tokens, x, cols, staged_bytes);
    __syncthreads();
    for (; i < all; i += gridDim.x * (blockDim.x / 32)) {
        spread_tokens<Rows, SPREAD_MOST>(row_at(i, shape.row_bytes), shape, 0, staged_bytes, InOrder{}, tokens, ahead);
    }
}

// A warp's row `row` of `rows`, `at` bytes into the matrix at `w`, whose product with each token goes to the token's
// `copies` streams by the injections from `rank` on in the token's row of `projected`.
struct RowToStreams {
    const uint8_t* w;
    float* __restrict__ streams;
    const float* __restrict__ projected;
    uint32_t rows, row, at;
    int copies, rank;
    __device__ __forceinline__ const uint8_t* weights() const {
        __builtin_assume(__isGlobal(w));
        return w;
    }
    __device__ __forceinline__ float& value(uint32_t t, int copy) const {
        return streams[(static_cast<size_t>(t) * copies + copy) * rows + row];
    }
    __device__ __forceinline__ float injection(uint32_t t, int copy) const {
        return projected[static_cast<size_t>(t) * (rank + copies) + rank + copy];
    }
};

// As `SpreadRow`, each product added to its token's streams as hyper_write adds a block's output.
template <typename Levels>
struct SpreadRowToStreams : SpreadRow<Levels> {
    using Row = SpreadRow<Levels>;
    template <int TOKENS>
    __device__ __forceinline__ static void run(const RowToStreams& to, const SpreadShape& shape,
                                               const uint32_t (&x)[TOKENS], typename Row::Ahead& now) {
        constexpr int LANES = Row::template LANES<TOKENS>;
        const uint32_t lane = threadIdx.x % 32, t = lane / LANES;
        const int first = lane % LANES;
        const bool writes = t < TOKENS && first < to.copies;
        // A lane's first stream loads while the product sums.
        float before = writes ? to.value(t, first) : 0.0f, injection = writes ? to.injection(t, first) : 0.0f;
        const float sum = Row::summed(to, shape, x, now);
        for (int copy = first; writes && copy < to.copies; copy += LANES) {
            if (copy != first) {
                before = to.value(t, copy);
                injection = to.injection(t, copy);
            }
            to.value(t, copy) = before + sum * write_weight(injection, to.copies);
        }
    }
};

// A single token's floats for up to SPREAD_MOST tokens that all matrices read, AHEAD as `spread_same_tokens` says: the
// products, or of one matrix, added to the tokens' streams as hyper_write adds a block's output.
#define SPREAD_SAME_TOKENS(name, Levels, AHEAD)                                                                  \
    extern "C" __global__ void __launch_bounds__(SPREAD_THREADS, 1)                                              \
        int8_spread_one_row_##name(const __grid_constant__ OneRow matrices, const uint8_t* x, int cols,          \
                                   int tokens, int all_rows) {                                                   \
        const auto row_at = [&](uint32_t i, uint32_t bytes) { return one_row_at(matrices, i, bytes); };          \
        spread_same_tokens<Levels, SpreadRow<Levels>, AHEAD>(row_at, x, cols, tokens, all_rows);                 \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(SPREAD_THREADS, 1)                                              \
        int8_spread_streams_##name(float* streams, const uint8_t* w, const uint8_t* x, const float* projected,   \
                                   int rows, int cols, int copies, int rank, int tokens) {                       \
        const auto row_at = [&](uint32_t i, uint32_t bytes) {                                                    \
            return RowToStreams{w, streams, projected, static_cast<uint32_t>(rows), i, i * bytes, copies, rank}; \
        };                                                                                                       \
        spread_same_tokens<Levels, SpreadRowToStreams<Levels>, AHEAD>(row_at, x, cols, tokens, rows);            \
    }

// The same floats of matrices with tokens of their own, or that read the same, in both forms for yas to time.
#define SPREAD_ROW(name, Levels)                                                                                 \
    SPREAD_PRODUCTS(int8_spread_##name, NoTables<Levels>, SpreadRow<Levels>, SPREAD_MOST)                        \
    SPREAD_SAME_TOKENS(name, Levels, false)                                                                      \
    SPREAD_SAME_TOKENS(ahead_##name, Levels, true)

SPREAD_ROW(q2_k, Q2KLevels)
SPREAD_ROW(q3_k, Q3KLevels)
SPREAD_ROW(q4_k, Q4KLevels)
SPREAD_ROW(q5_k, Q5KLevels)
// A first chunk ahead by loads that leave it to the L2 how much it fetches, for yas to time.
// TODO: `SPREAD_ROW` by them too: 0.2 us less of 227 a layer of Flash-Next, 0.6 of 25 for 16 experts of Qwen4-35B (A40).
SPREAD_SAME_TOKENS(ahead_plain_q5_k, Q5KPlainLevels, true)
SPREAD_ROW(q6_k, Q6KLevels)
SPREAD_ROW(q8_0, Q8_0Levels)
SPREAD_ROW(q8_f32, Q8F32Levels)
SPREAD_ROW(t4_k, T4KLevels)
SPREAD_ROW(t5_k, T5KLevels)
SPREAD_ROW(iq4_xs, Iq4XsLevels)
SPREAD_ROW(q4_0, Q4_0Levels)
SPREAD_ROW(q4_1, Q4_1Levels)
SPREAD_ROW(q5_0, Q5_0Levels)
SPREAD_ROW(q5_1, Q5_1Levels)
SPREAD_ROW(q2_0, Q2_0Levels)
SPREAD_ROW(mxfp4, Mxfp4Levels)
SPREAD_ROW(nvfp4, Nvfp4Levels)
SPREAD_ROW(iq4_nl, Iq4NlLevels)
SPREAD_ROW(s8_k, S8KLevels)
SPREAD_ROW(s6_k, S6KLevels)
SPREAD_ROW(s3_k, S3KLevels)
SPREAD_ROW(s2_e8p, S2E8PLevels)

// The products of the kernels INT8_WHOLE gives.
#define SPREAD_WHOLE(name, Decoder) \
    SPREAD_PRODUCTS(int8_spread_whole_##name, Decoder, SpreadBlocks<Decoder>, SPREAD_FEW)

SPREAD_WHOLE(iq2_xxs, Iq2XxsSpread)
SPREAD_WHOLE(iq2_xs, Iq2XsSpread)
SPREAD_WHOLE(iq1_m, Iq1MSpread)
SPREAD_WHOLE(pairs_iq2_xxs, Iq2XxsPairs)
SPREAD_WHOLE(pairs_iq2_xs, Iq2XsPairs)

// The products of the int8 tiles.
#define SPREAD_TILES(name, Decoder) \
    SPREAD_PRODUCTS(int8_spread_tiles_##name, Decoder, SpreadTiles<Decoder>, SPREAD_FEW)

SPREAD_TILES(mxfp4, NoTables<Mxfp4Levels>)
SPREAD_TILES(nvfp4, NoTables<Nvfp4Levels>)
SPREAD_TILES(iq4_nl, NoTables<Iq4NlLevels>)
SPREAD_TILES(s8_k, NoTables<S8KLevels>)
SPREAD_TILES(s6_k, NoTables<S6KLevels>)
SPREAD_TILES(s3_k, NoTables<S3KLevels>)
SPREAD_TILES(s2_e8p, NoTables<S2E8PLevels>)
SPREAD_TILES(iq3_xxs, Scaled<Iq3XxsSpread>)
SPREAD_TILES(iq3_s, Scaled<Iq3SSpread>)
SPREAD_TILES(iq2_s, Scaled<Iq2SSpread>)
SPREAD_TILES(iq1_s, Scaled<Iq1SSpread>)
SPREAD_TILES(pairs_iq3_xxs, Scaled<Iq3XxsPairs>)
SPREAD_TILES(pairs_iq3_s, Scaled<Iq3SPairs>)
SPREAD_TILES(pairs_iq2_s, Scaled<Iq2SPairs>)
SPREAD_TILES(pairs_iq1_s, Scaled<Iq1SPairs>)
