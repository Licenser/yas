// Products of matrices with a few f16 tokens each, their rows dealt out as in `spread.cuh`, on the tensor cores.

#pragma once

#include "spread.cuh"

// Each decoder gives the HELD words that decode a chunk which `Int8` loaded, and from those lane `t` of a fragment's
// four the pairs `t` and `t + 4` of each 8 of the chunk, in the f16 that the tiles' `decode_halves` gives.

struct Iq3XxsHalves {
    using Int8 = Iq3XxsSpread;
    // An entry's two pairs of magnitudes, then by the sign bits of two entries the sign bits of their four pairs.
    static constexpr uint32_t WORDS = 256, SIGNS = 8 * 256, TABLES = SIGNS + 16 * 128, POSITIVE = 0;
    static constexpr uint32_t BYTES = Int8::BYTES;
    static constexpr int HELD = 6;
    __device__ __forceinline__ static const void* grid() { return iq3xxs_grid; }
    __device__ __forceinline__ static void fill(uint32_t i, uint32_t word) {
        shared_at<uint2>(8 * i) =
            make_uint2(half_pair(word & 0xFF, word >> 8 & 0xFF), half_pair(word >> 16 & 0xFF, word >> 24));
    }
    __device__ __forceinline__ static void fill_signs() {
        if (threadIdx.x < 128) {
            const uint32_t signs = with_parity(threadIdx.x);
            const auto pair = [=](int t) { return (signs >> 2 * t & 1) << 15 | (signs >> (2 * t + 1) & 1) << 31; };
            shared_at<uint4>(SIGNS + 16 * threadIdx.x) = make_uint4(pair(0), pair(1), pair(2), pair(3));
        }
    }
    __device__ __forceinline__ static void hold(const Int8::Chunk& chunk, uint32_t block, uint32_t (&held)[HELD]) {
#pragma unroll
        for (int i = 0; i < HELD; ++i) {
            held[i] = i < 4 ? chunk.entries.word(i, block + 2) : chunk.signs.word(i - 4, block + 2);
        }
    }
    __device__ __forceinline__ static void pairs(const uint32_t (&held)[HELD], __half2 d, uint32_t t,
                                                 uint32_t (&h)[4][2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t entries = __byte_perm(held[2 * i], held[2 * i + 1], 0x6420 + 0x1111 * (t / 2));
            const uint32_t signs = held[4 + i];
            const __half2 k = __float2half2_rn(0.25f * static_cast<float>(signs >> 27 | 1));
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t entry = (e ? entries >> (8 * e - 3) : entries << 3) & 0x7F8;
                const uint32_t sign = (e ? signs >> (7 * e - 4) : signs << 4) & 0x7F0;
                h[2 * i + e / 2][e % 2] = signed_pair(shared_at<__half2>(entry + 4 * (t % 2)), k,
                                                      shared_at<uint32_t>(SIGNS + sign + 4 * t), d);
            }
        }
    }
    // `g` times `k`, exact in f16, with the sign bits `signs` turned, times `d`.
    __device__ __forceinline__ static uint32_t signed_pair(__half2 g, __half2 k, uint32_t signs, __half2 d) {
        const __half2 product = __hmul2(g, k);
        const uint32_t turned = *reinterpret_cast<const uint32_t*>(&product) ^ signs;
        const __half2 value = __hmul2(*reinterpret_cast<const __half2*>(&turned), d);
        return *reinterpret_cast<const uint32_t*>(&value);
    }
};

struct Iq2SHalves {
    using Int8 = Iq2SSpread;
    // An entry's four pairs of magnitudes.
    static constexpr uint32_t WORDS = 2 * 1024, TABLES = 16 * 1024, POSITIVE = 0, BYTES = Int8::BYTES;
    static constexpr int HELD = 5;
    __device__ __forceinline__ static const void* grid() { return iq2s_grid; }
    __device__ __forceinline__ static void fill(uint32_t i, uint32_t word) {
        shared_at<uint2>(8 * i) =
            make_uint2(half_pair(word & 0xFF, word >> 8 & 0xFF), half_pair(word >> 16 & 0xFF, word >> 24));
    }
    __device__ __forceinline__ static void fill_signs() {}
    __device__ __forceinline__ static void hold(const Int8::Chunk& chunk, uint32_t block, uint32_t (&held)[HELD]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            held[i] = chunk.entries.word(i, block + 2);
            held[2 + i] = chunk.signs.word(i, block + 2);
        }
        held[4] = chunk.high | static_cast<uint32_t>(chunk.scales) << 16;
    }
    __device__ __forceinline__ static void pairs(const uint32_t (&held)[HELD], __half2 d, uint32_t t,
                                                 uint32_t (&h)[4][2]) {
        const uint32_t scales = held[4] >> 15, high = held[4] << 12;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = i % 4;
            const uint32_t entries = held[i / 4];
            const uint32_t entry = (e ? entries >> (8 * e - 4) : entries << 4) & 0xFF0 | high >> (2 * i) & 0x3000;
            // The signs of pair `t` of each entry, at the tops of bytes.
            const uint32_t signs = held[2 + i / 4] >> 2 * t;
            const uint32_t tops = __byte_perm(signs << 7, signs << 6, 0x4000 + 0x1010 * e) & 0x80008000;
            const __half2 k = __float2half2_rn(0.125f * static_cast<float>(scales >> (4 * (i / 2)) & 0x1E | 1));
            h[i / 2][i % 2] = Iq3XxsHalves::signed_pair(shared_at<__half2>(entry + 4 * t), k, tops, d);
        }
    }
};

struct Iq1SHalves {
    using Int8 = Iq1SSpread;
    // An entry's four pairs as selectors of the bytes of the three f16 values that -1, 0 and 1 stand for.
    static constexpr uint32_t WORDS = 2048 / 2, TABLES = 8 * 2048, POSITIVE = 0, BYTES = Int8::BYTES;
    static constexpr int HELD = 3;
    __device__ __forceinline__ static const void* grid() { return iq1s_ranks; }
    __device__ __forceinline__ static void fill(uint32_t i, uint32_t word) {
        shared_at<uint4>(16 * i) =
            make_uint4(selectors(word), selectors(word >> 8), selectors(word >> 16), selectors(word >> 24));
    }
    __device__ __forceinline__ static void fill_signs() {}
    __device__ __forceinline__ static uint32_t selectors(uint32_t ranks) {
        uint32_t all = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            all |= ((ranks >> 2 * k & 3) * 0x22 + 0x10) << (8 * k);
        }
        return all;
    }
    __device__ __forceinline__ static void hold(const Int8::Chunk& chunk, uint32_t block, uint32_t (&held)[HELD]) {
        held[0] = chunk.entries.word(0, block + 2);
        held[1] = chunk.entries.word(1, block + 2);
        held[2] = chunk.high[0] | static_cast<uint32_t>(chunk.high[1]) << 16;
    }
    __device__ __forceinline__ static void pairs(const uint32_t (&held)[HELD], __half2 d, uint32_t t,
                                                 uint32_t (&h)[4][2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t entries = held[i], high = held[2] >> (16 * i);
            const float k = static_cast<float>(high >> 11 & 0xE | 1), delta = high & 0x8000 ? -0.125f : 0.125f;
            const __half2 low = __hmul2(__floats2half2_rn(k * (delta - 1.0f), k * delta), d);
            const __half2 top = __hmul2(__floats2half2_rn(k * (delta + 1.0f), 0.0f), d);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t low_bits = (e ? entries >> (8 * e - 3) : entries << 3) & 0x7F8;
                const uint32_t entry = low_bits | high << 11 >> (3 * e) & 0x3800;
                h[2 * i + e / 2][e % 2] =
                    pick_bytes(*reinterpret_cast<const uint32_t*>(&low), *reinterpret_cast<const uint32_t*>(&top),
                               shared_at<uint16_t>(entry + 2 * t));
            }
        }
    }
};

// Tokens staged as f16 in their columns' order.
struct HalfTokens {
    __device__ __forceinline__ static size_t row_bytes(int cols) { return cols * sizeof(__half); }
    __device__ __forceinline__ static uint32_t place(uint32_t quad, uint32_t) { return quad; }
};

// A warp's 16 rows, their sums the floats of `half_products`: the rows are the tensor cores' left operand and the
// tokens the right, and each lane decodes what its fragment holds of two rows.
template <Architecture Arch, typename Decoder>
struct SpreadHalves : NothingAhead {
    using Tokens = HalfTokens;
    static constexpr int ROWS = 16;
    template <int TOKENS>
    __device__ __forceinline__ static void run(const SpreadRows& to, const SpreadShape& shape,
                                               const uint32_t (&x)[TOKENS], Ahead&) {
        using Int8 = typename Decoder::Int8;
        const uint32_t lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
        const uint8_t* w = to.weights();
        uint32_t token = x[0];
#pragma unroll
        for (int i = 1; i < TOKENS; ++i) {
            token = g == i ? x[i] : token;
        }
        float sums[4] = {};
        token += 4 * t;
        uint32_t block = to.at + g * shape.row_bytes;
#pragma unroll 1
        for (const uint32_t end = token + 2 * shape.cols; token < end; token += 512, block += Decoder::BYTES) {
            // A row's lanes each load a chunk of its block, whose words they then give one another.
            uint32_t held[2][Decoder::HELD];
            __half2 d[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t at = block + 8 * r * shape.row_bytes;
                const typename Int8::Chunk chunk = Int8::load(w, at, t);
                Decoder::hold(chunk, at, held[r]);
                d[r] = __half2half2(__ushort_as_half(chunk.d));
            }
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                uint32_t h[2][4][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    uint32_t its[Decoder::HELD];
#pragma unroll
                    for (int i = 0; i < Decoder::HELD; ++i) {
                        its[i] = __shfl_sync(0xffffffffu, held[r][i], part, 4);
                    }
                    Decoder::pairs(its, d[r], t, h[r]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a[4] = {h[0][i][0], h[1][i][0], h[0][i][1], h[1][i][1]};
                    const uint32_t from = token + 128 * part + 32 * i;
                    Arch::mma_f16(sums, a, shared_at<uint32_t>(from), shared_at<uint32_t>(from + 16));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t n = 2 * t + i % 2;
            if (n < TOKENS) {
                to.product(shape, n, g + 8 * (i / 2)) = sums[i];
            }
        }
    }
};

// The products of the f16 tiles, for up to SPREAD_MOST tokens.
#define SPREAD_HALVES(Arch, name, Decoder)                   \
    using Decoder##Rows = SpreadHalves<Arch, Decoder>;       \
    SPREAD_PRODUCTS(half_spread_##name, Decoder, Decoder##Rows, SPREAD_MOST)
