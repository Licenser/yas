// The int8 levels of the K-quant and Q8_0 blocks, and a single token's product of a row with them: what the matrix
// kernels share with a model's kernels that multiply rows within their own work.

#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

// A bfloat16 is the top half of an f32.
__device__ __forceinline__ float from_bf16(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// 128 values: a power of two for each 32, 127 above its own, then each value's E4M3 code.
struct BlockMxfp8 {
    uint8_t scales[4];
    uint8_t codes[128];
};
static_assert(sizeof(BlockMxfp8) == 132, "an MXFP8 block is 132 bytes");

// 64 values: a scale for each 32, then each value's level.
struct BlockHc8 {
    uint16_t scales[2];
    int8_t levels[64];
};
static_assert(sizeof(BlockHc8) == 68, "an HC8 block is 68 bytes");

// The value of level `k` of four in `levels` under `scale`.
__device__ __forceinline__ float hc8_value(uint32_t levels, int k, float scale) {
    return scale * static_cast<float>(static_cast<int8_t>(levels >> (8 * k)));
}

// The four levels of a row of HC8 from column `col`, a multiple of 4, in one load, and the scale over them.
__device__ __forceinline__ uint32_t hc8_levels(const BlockHc8* row, int col) {
    return *reinterpret_cast<const uint32_t*>(row[col / 64].levels + col % 64);
}
__device__ __forceinline__ float hc8_scale(const BlockHc8* row, int col) {
    return __half2float(__ushort_as_half(row[col / 64].scales[col % 64 / 32]));
}

// 32 values: a scale, then each value's level.
struct BlockQ8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "a Q8_0 block is 34 bytes");

// 256 values: a scale, then each value's level.
struct BlockQ8_F32 {
    float d;
    int8_t qs[256];
};
static_assert(sizeof(BlockQ8_F32) == 260, "a Q8_F32 block is 260 bytes");

// 256 values whose numbers name one of 32 levels, the matrix's in each of its blocks: per 32 values a scale, and a word
// of the trellis's path and of each upper bit of their numbers.
// TODO: one table of levels a matrix: it takes 40 of the 176 bytes of each T4_K block and 72 of the 240 of T5_K's.
struct BlockT4_K {
    static constexpr int BITS = 4;
    uint8_t levels[32];
    float middle, unit;
    uint8_t scales[8];
    uint32_t words[8][4];
};
static_assert(sizeof(BlockT4_K) == 176, "a T4_K block is 176 bytes");

// As T4_K with 64 levels: the words of the path apart from those of the upper bits.
struct BlockT5_K {
    static constexpr int BITS = 5;
    uint8_t levels[64];
    float middle, unit;
    uint8_t scales[8];
    uint32_t path[8];
    uint32_t uppers[8][4];
};
static_assert(sizeof(BlockT5_K) == 240, "a T5_K block is 240 bytes");

// 256 values in 8 sub-blocks of 32: scales, mins, and each value's low 4 bits and fifth bit.
struct BlockQ5_K {
    __half d;
    __half dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176, "a Q5_K block is 176 bytes");

// 256 values in 8 sub-blocks of 32: scales, mins, and each value's 4 bits.
struct BlockQ4_K {
    __half d;
    __half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144, "a Q4_K block is 144 bytes");

// 256 values in 16 sub-blocks of 16: each one's scale and minimum, 4 bits each, and each value's 2 bits.
struct BlockQ2_K {
    uint8_t scales[16];
    uint8_t qs[64];
    __half d;
    __half dmin;
};
static_assert(sizeof(BlockQ2_K) == 84, "a Q2_K block is 84 bytes");

// 256 values in 16 sub-blocks of 16: each value's third bit and its low 2 bits, and 6-bit scales.
struct BlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    __half d;
};
static_assert(sizeof(BlockQ3_K) == 110, "a Q3_K block is 110 bytes");

// 256 values in 16 sub-blocks of 16: each value's low 4 bits and high 2 bits, and scales.
struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    __half d;
};
static_assert(sizeof(BlockQ6_K) == 210, "a Q6_K block is 210 bytes");

// 256 values in 4 quarters of 64, rotated: each quarter's scale in 255ths of `d`, and the levels.
struct BlockS8_K {
    __half d;
    uint8_t scales[4];
    int8_t qs[256];
};
static_assert(sizeof(BlockS8_K) == 262, "an S8_K block is 262 bytes");

// As S8_K's, each level's low 4 bits and its high 2.
struct BlockS6_K {
    __half d;
    uint8_t scales[4];
    uint8_t ql[128];
    uint8_t qh[64];
};
static_assert(sizeof(BlockS6_K) == 198, "an S6_K block is 198 bytes");

// As S8_K's, each level's low 2 bits and its high one.
struct BlockS3_K {
    __half d;
    uint8_t scales[4];
    uint8_t ql[64];
    uint8_t qh[32];
};
static_assert(sizeof(BlockS3_K) == 102, "an S3_K block is 102 bytes");

// Whether `Levels` gives a single token's dot products itself, from its grid's values.
template <typename Levels, typename = void>
struct HasDots : std::false_type {};
template <typename Levels>
struct HasDots<Levels, decltype(void(&Levels::dots))> : std::true_type {};

// Level types that give a single token's dot products word by word, the levels of each multiplied as they come.
template <typename Levels>
concept DotsByWord = requires { &Levels::word_dots; };

// 16 read-only bytes, the L2 fetching the whole 128-byte line they lie in.
__device__ __forceinline__ uint4 load_line(const uint8_t* at) {
    uint4 v;
#ifdef __HIP__
    v = *reinterpret_cast<const uint4*>(at);
#else
    asm volatile("ld.global.nc.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(at));
#endif
    return v;
}

struct Q5KLevels {
    using Block = BlockQ5_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = true;
    // Blocks of more warps read a token's wide rows slower: a head of 154,880 x 6,144 in 1.42 ms for 0.97 on an A40.
    static constexpr int ROWS = 1;
    // The words that 64 columns lie in, which `load` gives apart from their decoding.
    using Words = uint4[5];
    __device__ static void load(const Block* blocks, int col, Words& w) {
        // Blocks are 176 bytes, so 16-aligned: the scales, fifth bits and this pair's low bits, in wide loads.
        // The L2 fetches whole 128-byte lines, which measures faster on a token's scattered experts.
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(blocks + col / 256);
        const int pair = (col % 256) / 64;
        w[0] = load_line(bytes);
        w[1] = load_line(bytes + 16);
        w[2] = load_line(bytes + 32);
        w[3] = load_line(bytes + 48 + 32 * pair);
        w[4] = load_line(bytes + 64 + 32 * pair);
    }
    // The levels, scales and minimums of the words `load` gives of the 64 columns from `col`.
    __device__ static void unpack(const Words& w, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        const int pair = (col % 256) / 64;
        const uint4 head = w[0], fifths[2] = {w[1], w[2]}, lows[2] = {w[3], w[4]};
        const float dd = __half2float(__ushort_as_half(static_cast<uint16_t>(head.x)));
        const float dm = __half2float(__ushort_as_half(static_cast<uint16_t>(head.x >> 16)));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // Sub-block `2 pair + i`'s bytes lie at byte `(2 pair + i) % 4` of each scale word, taken by shifts.
            const int shift = 8 * (2 * (pair % 2) + i);
            const uint32_t first = head.y >> shift, second = head.z >> shift, third = head.w >> shift;
            const uint32_t scale = pair < 2 ? first & 63 : (third & 0xF) | (first >> 6 & 3) << 4;
            const uint32_t min = pair < 2 ? second & 63 : (third >> 4 & 0xF) | (second >> 6 & 3) << 4;
            d[i] = dd * static_cast<float>(scale);
            m[i] = dm * static_cast<float>(min);
        }
        const uint32_t lw[8] = {lows[0].x, lows[0].y, lows[0].z, lows[0].w, lows[1].x, lows[1].y, lows[1].z, lows[1].w};
        const uint32_t fw[8] = {fifths[0].x, fifths[0].y, fifths[0].z, fifths[0].w,
                                fifths[1].x, fifths[1].y, fifths[1].z, fifths[1].w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t low = lw[k], fifth = fw[k];
            q[k] = static_cast<int>((low & 0x0F0F0F0Fu) | (((fifth >> (2 * pair)) & 0x01010101u) << 4));
            q[8 + k] =
                static_cast<int>(((low >> 4) & 0x0F0F0F0Fu) | (((fifth >> (2 * pair + 1)) & 0x01010101u) << 4));
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        Words w;
        load(blocks, col, w);
        unpack(w, col, q, d, m);
    }
};

// Q5_K with a block's words by ordinary loads, which tiles of 32 tokens that fill an Ampere GPU run sooner with.
struct Q5KPlainLevels : Q5KLevels {
    __device__ static void load(const Block* blocks, int col, Words& w) {
        const uint4* words = reinterpret_cast<const uint4*>(blocks + col / 256);
        const int pair = (col % 256) / 64;
        w[0] = words[0];
        w[1] = words[1];
        w[2] = words[2];
        w[3] = words[3 + 2 * pair];
        w[4] = words[4 + 2 * pair];
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        Words w;
        load(blocks, col, w);
        unpack(w, col, q, d, m);
    }
};

// Q4_K's levels are its nibbles, 0 to 15, under Q5_K's scales and minimums.
struct Q4KLevels {
    using Block = BlockQ4_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = true;
    // Blocks of two rows ran a single token through eight matrices of 512 rows of 2048 fastest.
    static constexpr int ROWS = 2;
    // The words that 64 columns lie in, which `load` gives apart from their decoding so the loads can go out early.
    using Words = uint4[3];
    __device__ static void load(const Block* blocks, int col, Words& w) {
        // Blocks are 144 bytes, so 16-aligned: the scales and this pair's nibbles, in wide loads.
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(blocks + col / 256);
        const int pair = (col % 256) / 64;
        w[0] = *reinterpret_cast<const uint4*>(bytes);
        w[1] = *reinterpret_cast<const uint4*>(bytes + 16 + 32 * pair);
        w[2] = *reinterpret_cast<const uint4*>(bytes + 32 + 32 * pair);
    }
    // The levels, scales and minimums of the words `load` gives of the 64 columns from `col`.
    __device__ static void unpack(const Words& w, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        const int pair = (col % 256) / 64;
        const uint4 head = w[0], lows[2] = {w[1], w[2]};
        const float dd = __half2float(__ushort_as_half(static_cast<uint16_t>(head.x)));
        const float dm = __half2float(__ushort_as_half(static_cast<uint16_t>(head.x >> 16)));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // Sub-block `2 pair + i`'s bytes lie at byte `(2 pair + i) % 4` of each scale word, taken by shifts.
            const int shift = 8 * (2 * (pair % 2) + i);
            const uint32_t first = head.y >> shift, second = head.z >> shift, third = head.w >> shift;
            const uint32_t scale = pair < 2 ? first & 63 : (third & 0xF) | (first >> 6 & 3) << 4;
            const uint32_t min = pair < 2 ? second & 63 : (third >> 4 & 0xF) | (second >> 6 & 3) << 4;
            d[i] = dd * static_cast<float>(scale);
            m[i] = dm * static_cast<float>(min);
        }
        const uint32_t lw[8] = {lows[0].x, lows[0].y, lows[0].z, lows[0].w, lows[1].x, lows[1].y, lows[1].z, lows[1].w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = static_cast<int>(lw[k] & 0x0F0F0F0Fu);
            q[8 + k] = static_cast<int>((lw[k] >> 4) & 0x0F0F0F0Fu);
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        Words w;
        load(blocks, col, w);
        unpack(w, col, q, d, m);
    }
};

// Q2_K's levels are 0 to 3: each 32 values take two bits of the 32 bytes that 128 of them share.
struct Q2KLevels {
    using Block = BlockQ2_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = true;
    static constexpr int ROWS = 2;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&m)[4]) {
        // Blocks are 84 bytes, so 4-aligned.
        const uint32_t* words = reinterpret_cast<const uint32_t*>(blocks + col / 256);
        const int part = (col % 256) / 64;
        const uint32_t units = words[20], scales = words[part];
        const float dd = __half2float(__ushort_as_half(static_cast<uint16_t>(units)));
        const float dm = __half2float(__ushort_as_half(static_cast<uint16_t>(units >> 16)));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            d[g] = dd * static_cast<float>(scales >> (8 * g) & 0xF);
            m[g] = dm * static_cast<float>(scales >> (8 * g + 4) & 0xF);
        }
        const uint32_t* quarters = words + 4 + 8 * (part / 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t four = quarters[k] >> (4 * (part % 2));
            q[k] = static_cast<int>(four & 0x03030303u);
            q[8 + k] = static_cast<int>(four >> 2 & 0x03030303u);
        }
    }
};

// Four bytes from two 16-bit words, as blocks of an odd number of words align only to 2 bytes.
__device__ __forceinline__ uint32_t two_words(const uint16_t* words) {
    return words[0] | static_cast<uint32_t>(words[1]) << 16;
}

// The `N` words of bytes from `at`, 2-byte aligned, read as `N + 1` aligned words and shifted into
// place; the word past them must lie in the same allocation.
template <int N>
__device__ __forceinline__ void aligned_words(const uint8_t* at, uint32_t (&out)[N]) {
    // Stepping back from `at` as a pointer keeps the loads global ones (`LDG`).
    const uint32_t misaligned = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at) & 2);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(at - misaligned);
    const uint32_t shift = misaligned * 8;
    uint32_t w[N + 1];
#pragma unroll
    for (int k = 0; k <= N; ++k) {
        w[k] = words[k];
    }
#pragma unroll
    for (int k = 0; k < N; ++k) {
        out[k] = __funnelshift_r(w[k], w[k + 1], shift);
    }
}

// As `aligned_words` in two halves: the `N + 1` aligned words that the bytes from `at` lie in, and behind them the bits
// to shift them by.
template <int N>
__device__ __forceinline__ void load_around(const uint8_t* at, uint32_t* w) {
    const uint32_t misaligned = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at) & 2);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(at - misaligned);
    w[N + 1] = misaligned * 8;
#pragma unroll
    for (int k = 0; k <= N; ++k) {
        w[k] = words[k];
    }
}

// The `N` words of bytes in what `load_around` gives.
template <int N>
__device__ __forceinline__ void shift_words(const uint32_t* w, uint32_t (&out)[N]) {
#pragma unroll
    for (int k = 0; k < N; ++k) {
        out[k] = __funnelshift_r(w[k], w[k + 1], w[N + 1]);
    }
}

// Q3_K's levels less 4 are -4 to 3: two bits a value as Q2_K's, under a third of the byte of eight values 32 apart.
struct Q3KLevels {
    using Block = BlockQ3_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 1;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        const Block& block = blocks[col / 256];
        const int part = (col % 256) / 64;
        const float scale = __half2float(block.d);
        // Of each 6-bit scale, the nibbles lie in the first eight bytes and the top bits in the last four.
        const uint32_t nibbles = two_words(reinterpret_cast<const uint16_t*>(block.scales + 4 * (part % 2)));
        const uint32_t tops = two_words(reinterpret_cast<const uint16_t*>(block.scales + 8));
        const uint32_t scales = (nibbles >> (4 * (part / 2)) & 0x0F0F0F0Fu) | (tops >> (2 * part) & 0x03030303u) << 4;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            d[g] = scale * static_cast<float>(static_cast<int>(scales >> (8 * g) & 0x3F) - 32);
        }
        // Blocks are 110 bytes, so 2-aligned; the word past the third and low bits is the block's own.
        uint32_t lows[8], thirds[8];
        aligned_words(block.qs + 32 * (part / 2), lows);
        aligned_words(block.hmask, thirds);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t low = lows[k] >> (2 * (2 * (part % 2) + i)) & 0x03030303u;
                const uint32_t third = thirds[k] >> (2 * part + i) & 0x01010101u;
                q[8 * i + k] = static_cast<int>(__vsub4(low | third << 2, 0x04040404u));
            }
        }
    }
};

// Q6_K's levels less 32 fit in int8: each 64 of a block take the low or high nibbles of one half's
// low bits, with their two high bits.
struct Q6KLevels {
    using Block = BlockQ6_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = false;
    // A warp a block lets nvcc keep the loads of all a lane's steps in flight at once.
    static constexpr int ROWS = 1;
    // The scales' halfwords, then what `load_around` gives of the low and of the high bits.
    using Words = uint32_t[31];
    __device__ static void load(const Block* blocks, int col, Words& w) {
        const Block& block = blocks[col / 256];
        const int part = (col % 256) / 64, half = part / 2, nibble = part % 2;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(block.scales + 8 * half + 4 * nibble);
        w[0] = __half_as_ushort(block.d);
        w[1] = scales[0];
        w[2] = scales[1];
        // Blocks are 210 bytes, so 2-aligned; the word past the low and high bits is the block's own.
        load_around<16>(block.ql + 64 * half, w + 3);
        load_around<8>(block.qh + 32 * half, w + 21);
    }
    __device__ static void unpack(const Words& w, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        group_scales(__half2float(__ushort_as_half(static_cast<uint16_t>(w[0]))), w[1] | w[2] << 16, d);
        uint32_t lows[16], highs[8];
        shift_words(w + 3, lows);
        shift_words(w + 21, highs);
        join(lows, highs, (col % 256) / 64 % 2, q);
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        const Block& block = blocks[col / 256];
        const int part = (col % 256) / 64, half = part / 2, nibble = part % 2;
        const float scale = __half2float(block.d);
        group_scales(scale, two_words(reinterpret_cast<const uint16_t*>(block.scales + 8 * half + 4 * nibble)), d);
        // Blocks are 210 bytes, so 2-aligned; the word past the low and high bits is the block's own.
        uint32_t lows[16], highs[8];
        aligned_words(block.ql + 64 * half, lows);
        aligned_words(block.qh + 32 * half, highs);
        join(lows, highs, nibble, q);
    }

  protected:
    // The scales of four groups of 16 values, a byte each in `scales`.
    __device__ static void group_scales(float scale, uint32_t scales, float (&d)[4]) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            d[g] = scale * static_cast<int8_t>(scales >> (8 * g));
        }
    }

  private:
    // The levels of 64 values from the low or high nibbles of `lows`, as `nibble` tells, and their bits of `highs`.
    __device__ static void join(const uint32_t (&lows)[16], const uint32_t (&highs)[8], int nibble, int (&q)[16]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t low = (lows[8 * i + k] >> (4 * nibble)) & 0x0F0F0F0Fu;
                const uint32_t high = (highs[k] >> (2 * (2 * nibble + i))) & 0x03030303u;
                q[8 * i + k] = static_cast<int>(__vsub4(low | high << 4, 0x20202020u));
            }
        }
    }
};

// Q6_K for steps whose 64 columns lie in a warp's neighbouring lanes, an even step first: of the bytes that hold both
// steps' levels, each lane loads one half and gives its neighbour the levels it needs.
// TODO: pair the lanes of Q6_K's one-token products too, and those of Q5_K, Q3_K and Q2_K, whose steps share bytes.
// TODO: time them in a few tokens' products: 417 MB at 4 tokens in 64 us less of 936 on an RTX 2080 Ti, 512 columns in 1.7 more.
struct Q6KPairedLevels : Q6KLevels {
    // The scales' halfwords, then what `load_around` gives of two runs of low bits and one of high bits.
    using Words = uint32_t[21];
    __device__ static void load(const Block* blocks, int col, Words& w) {
        const Block& block = blocks[col / 256];
        const int part = (col % 256) / 64, half = part / 2, side = part % 2;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(block.scales + 8 * half + 4 * side);
        w[0] = __half_as_ushort(block.d);
        w[1] = scales[0];
        w[2] = scales[1];
        // Blocks are 210 bytes, so 2-aligned; the word past the low and high bits is the block's own.
        load_around<4>(block.ql + 64 * half + 16 * side, w + 3);
        load_around<4>(block.ql + 64 * half + 32 + 16 * side, w + 9);
        load_around<4>(block.qh + 32 * half + 16 * side, w + 15);
    }
    // Four times the levels and a quarter of their scales, whose products have the bits of `decode`'s. The whole warp
    // calls it.
    __device__ static void unpack(const Words& w, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        group_scales(0.25f * __half2float(__ushort_as_half(static_cast<uint16_t>(w[0]))), w[1] | w[2] << 16, d);
        const int side = (col % 256) / 64 % 2;
        uint32_t lows[2][4], highs[4];
        shift_words(w + 3, lows[0]);
        shift_words(w + 9, lows[1]);
        shift_words(w + 15, highs);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int even = four_fold(lows[i][k] << 2, highs[k] << (6 - 2 * i));
                const int odd = four_fold(lows[i][k] >> 2, highs[k] << (2 - 2 * i));
                const int own = side == 0 ? even : odd;
                const int other = __shfl_xor_sync(0xffffffffu, side == 0 ? odd : even, 1);
                q[8 * i + k] = side == 0 ? own : other;
                q[8 * i + 4 + k] = side == 0 ? other : own;
            }
        }
    }

  private:
    // Four times four levels less 32: bits 2 to 5 of each byte of `low`, and of `high` its bits 6 and 7.
    __device__ static int four_fold(uint32_t low, uint32_t high) {
        return static_cast<int>(((low & 0x3C3C3C3Cu) | (high & 0xC0C0C0C0u)) ^ 0x80808080u);
    }
};

// Q8_0's levels are its bytes, with a scale to each block of 32.
struct Q8_0Levels {
    using Block = BlockQ8_0;
    static constexpr int VALUES = 32;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    // A warp a block lets nvcc keep the loads of all a lane's steps in flight at once.
    static constexpr int ROWS = 1;
    using Words = uint32_t[17];
    __device__ static void load(const Block* blocks, int col, Words& w) {
        // Two blocks are 68 bytes and a row holds whole pairs, so the pair is 4-aligned.
        const uint32_t* words = reinterpret_cast<const uint32_t*>(blocks + col / 32);
#pragma unroll
        for (int k = 0; k < 17; ++k) {
            w[k] = words[k];
        }
    }
    __device__ static void unpack(const Words& w, int, int (&q)[16], float (&d)[2], float (&)[2]) {
        d[0] = __half2float(__ushort_as_half(static_cast<uint16_t>(w[0])));
        d[1] = __half2float(__ushort_as_half(static_cast<uint16_t>(w[8] >> 16)));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = static_cast<int>(__byte_perm(w[k], w[k + 1], 0x5432));
            q[8 + k] = static_cast<int>(w[9 + k]);
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        Words w;
        load(blocks, col, w);
        unpack(w, col, q, d, m);
    }
};

// Q8_F32's levels are its bytes, with a scale to each block of 256.
struct Q8F32Levels {
    using Block = BlockQ8_F32;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 1;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        const Block& block = blocks[col / 256];
        d[0] = d[1] = block.d;
        const int* words = reinterpret_cast<const int*>(block.qs) + col % 256 / 4;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            q[k] = words[k];
        }
    }
};

// `__byte_perm` without its mask, an instruction less: a nibble of `selectors` past 7 gives a byte's sign in all bits.
__device__ __forceinline__ uint32_t pick_bytes(uint32_t low, uint32_t high, uint32_t selectors) {
    uint32_t picked;
#ifdef __HIP__
    picked = hip_pick_bytes(low, high, selectors);
#else
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(picked) : "r"(low), "r"(high), "r"(selectors));
#endif
    return picked;
}

// The levels of trellis-coded matrices. The code, and its numbers taken apart in nibbles for byte lookups, derive from
// Aether's `packed_dense.cu`, Basalt's file, under the two projects' MIT licences in `third_party/`.

// The levels, 0 to 127, of the 32 values of a word of the `path`, which follows the word `before`, and of a word of
// each of their numbers' upper bits.
template <int BITS>
__device__ __forceinline__ void trellis_levels(const uint32_t (&table)[1 << (BITS - 1)], uint32_t before,
                                               uint32_t path, const uint32_t (&uppers)[BITS - 1], int* q) {
    const uint32_t first = __funnelshift_l(before, path, 2) ^ __funnelshift_l(before, path, 4);
    const uint32_t second = path ^ __funnelshift_l(before, path, 5) ^ __funnelshift_l(before, path, 6);
    constexpr uint32_t LOWEST = 0x11111111u, TOP = 0x88888888u;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        // Per value a nibble, its place among eight levels; the bits above name the eight.
        const uint32_t place =
            ((first >> g) & LOWEST) | (((second >> g) & LOWEST) << 1) | (((uppers[0] >> g) & LOWEST) << 2);
        uint32_t above[BITS - 2], low = 0, high = 0;
#pragma unroll
        for (int j = 0; j < BITS - 2; ++j) {
            above[j] = uppers[j + 1] >> g << 3;
        }
#pragma unroll
        for (int k = 0; k < 1 << (BITS - 2); ++k) {
            uint32_t others = 0;
#pragma unroll
            for (int j = 0; j < BITS - 2; ++j) {
                others |= k >> j & 1 ? ~above[j] : above[j];
            }
            // The values of other eights take a level's sign, 0.
            const uint32_t selectors = place | (others & TOP);
            low |= pick_bytes(table[2 * k], table[2 * k + 1], selectors);
            high |= pick_bytes(table[2 * k], table[2 * k + 1], selectors >> 16);
        }
        q[2 * g] = static_cast<int>(low);
        q[2 * g + 1] = static_cast<int>(high);
    }
}

// T4_K's and T5_K's levels: a row's from the table of its `FIRST` block, which all lanes share, or of each block; the
// words of the values are loaded `AHEAD` of the path's word before them, or after it.
template <typename B, bool FIRST, bool AHEAD>
struct TrellisLevels {
    using Block = B;
    static constexpr int VALUES = 256, SCALE = 32, ROWS = FIRST && Block::BITS == 4 ? 2 : 1;
    static constexpr bool MINIMUMS = true;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        constexpr int BITS = Block::BITS;
        const Block& block = blocks[col / 256];
        const Block& head = FIRST ? blocks[0] : block;
        const int sub = col % 256 / 32;
        uint32_t table[1 << (BITS - 1)];
#pragma unroll
        for (int k = 0; k < 1 << (BITS - 3); ++k) {
            const uint4 four = reinterpret_cast<const uint4*>(head.levels)[k];
            table[4 * k] = four.x;
            table[4 * k + 1] = four.y;
            table[4 * k + 2] = four.z;
            table[4 * k + 3] = four.w;
        }
        // A scale's byte is the top of an f32: three bits of its mantissa under an exponent from 2^-25 on.
        const uint32_t scales = *reinterpret_cast<const uint16_t*>(block.scales + sub);
        d[0] = __uint_as_float(((scales & 0xFF) << 20) + 0x33000000u) * head.unit;
        d[1] = __uint_as_float((scales >> 8 << 20) + 0x33000000u) * head.unit;
        m[0] = d[0] * head.middle;
        m[1] = d[1] * head.middle;
        // Per 32 values, a word of the path and those of the upper bits.
        uint32_t path[3], uppers[2][BITS - 1];
        const auto load = [&](int i) {
            if constexpr (BITS == 4) {
                const uint4 four = *reinterpret_cast<const uint4*>(block.words[sub + i]);
                path[1 + i] = four.x;
                uppers[i][0] = four.y, uppers[i][1] = four.z, uppers[i][2] = four.w;
            } else {
                const uint4 four = *reinterpret_cast<const uint4*>(block.uppers[sub + i]);
                uppers[i][0] = four.x, uppers[i][1] = four.y, uppers[i][2] = four.z, uppers[i][3] = four.w;
            }
        };
        if constexpr (BITS == 5) {
            const uint2 own = *reinterpret_cast<const uint2*>(block.path + sub);
            path[1] = own.x, path[2] = own.y;
        }
        if (AHEAD) {
            load(0);
            load(1);
        }
        if constexpr (BITS == 4) {
            path[0] = sub == 0 ? 0 : block.words[sub - 1][0];
        } else {
            path[0] = sub == 0 ? 0 : block.path[sub - 1];
        }
        if (!AHEAD) {
            load(0);
            load(1);
        }
        trellis_levels<BITS>(table, path[0], path[1], uppers[0], q);
        trellis_levels<BITS>(table, path[1], path[2], uppers[1], q + 8);
    }
};
using T4KLevels = TrellisLevels<BlockT4_K, false, false>;
using T5KLevels = TrellisLevels<BlockT5_K, false, false>;

// T4_K with its words loaded ahead, which tiles of 32 tokens run up to 19% sooner with on an A40.
using T4KAheadLevels = TrellisLevels<BlockT4_K, false, true>;

// The table of a row's first block serves a single token's products, that of each block all others, as timed on an A40.
// TODO: build both for each of them, for yas to time on its card.
using T4KRowLevels = TrellisLevels<BlockT4_K, true, true>;
using T5KRowLevels = TrellisLevels<BlockT5_K, true, false>;

// As `aligned_words` for bytes that may end their allocation: no word past them is read.
template <int N>
__device__ __forceinline__ void closing_words(const uint8_t* at, uint32_t (&out)[N]) {
    const uint32_t misaligned = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at) & 2);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(at - misaligned);
    uint32_t w[N + 1];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        w[k] = words[k];
    }
    w[N] = words[N - 1 + misaligned / 2];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        out[k] = __funnelshift_r(w[k], w[k + 1], misaligned * 8);
    }
}

// The scale of the 64 values `quarter` of a block that starts with a scale and four parts of it, in steps of `step`.
template <typename Block>
__device__ __forceinline__ float quarter_scale(const Block& block, int quarter, float step) {
    return __half2float(block.d) * (static_cast<float>(block.scales[quarter]) * step);
}

// The four nibbles of 16 bits, a byte each.
__device__ __forceinline__ uint32_t nibble_bytes(uint32_t x) {
    x = (x | x << 8) & 0x00FF00FFu;
    return (x | x << 4) & 0x0F0F0F0Fu;
}

// The four pairs of bits of a byte, a byte each.
__device__ __forceinline__ uint32_t pair_bytes(uint32_t x) {
    x = (x | x << 12) & 0x000F000Fu;
    return (x | x << 6) & 0x03030303u;
}

// Twice each byte of `levels`, at most 63, less the byte of `less`, at most 127: the top bits keep each subtraction
// within its byte.
__device__ __forceinline__ int doubled_less(uint32_t levels, uint32_t less) {
    return static_cast<int>(((levels << 1 | 0x80808080u) - less) ^ 0x80808080u);
}

// S8_K's levels are its bytes, with a scale to each 64.
// TODO: time them at multiples of 16 bytes, 3.8% more memory: 8.38 ms for 8.78 on an A40, 19.36 for 18.77 on an RTX 2080 Ti.
struct S8KLevels {
    using Block = BlockS8_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 1;
    // Where the levels of the columns from `col` lie, one after another to their block's end.
    __device__ static const uint8_t* levels(const Block* blocks, int col) {
        return reinterpret_cast<const uint8_t*>(blocks[col / 256].qs) + col % 256;
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        const Block& block = blocks[col / 256];
        const int quarter = (col % 256) / 64;
        d[0] = d[1] = quarter_scale(block, quarter, 1.0f / 255.0f);
        uint32_t words[16];
        closing_words(reinterpret_cast<const uint8_t*>(block.qs) + 64 * quarter, words);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            q[k] = static_cast<int>(words[k]);
        }
    }
};

// S6_K's levels less 31.5, taken twice under half the scale to be whole.
struct S6KLevels {
    using Block = BlockS6_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 1;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        const Block& block = blocks[col / 256];
        const int quarter = (col % 256) / 64;
        d[0] = d[1] = quarter_scale(block, quarter, 0.5f / 255.0f);
        uint32_t lows[8], highs[4];
        aligned_words(block.ql + 32 * quarter, lows);
        closing_words(block.qh + 16 * quarter, highs);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t low = nibble_bytes(lows[k / 2] >> (16 * (k % 2)) & 0xFFFFu);
            const uint32_t high = pair_bytes(highs[k / 4] >> (8 * (k % 4)) & 0xFFu);
            q[k] = doubled_less(low | high << 4, 0x3F3F3F3Fu);
        }
    }
};

// The four lowest bits of `x`, a byte each.
__device__ __forceinline__ uint32_t bit_bytes(uint32_t x) { return ((x & 0xF) * 0x00204081u) & 0x01010101u; }

// S3_K's levels less 3.5, taken twice under half the scale to be whole.
struct S3KLevels {
    using Block = BlockS3_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    static constexpr int ROWS = 1;
    // Gives `take` each word of levels with its place among the 16, and their scales.
    template <typename Take>
    __device__ __forceinline__ static void each_word(const Block* blocks, int col, float (&d)[2], const Take& take) {
        const Block& block = blocks[col / 256];
        const int quarter = (col % 256) / 64;
        d[0] = d[1] = quarter_scale(block, quarter, 0.5f / 255.0f);
        uint32_t lows[4], highs[2];
        aligned_words(block.ql + 16 * quarter, lows);
        closing_words(block.qh + 8 * quarter, highs);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t low = pair_bytes(lows[k / 4] >> (8 * (k % 4)) & 0xFFu);
            take(k, doubled_less(low | bit_bytes(highs[k / 8] >> (4 * (k % 8))) << 2, 0x07070707u));
        }
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        each_word(blocks, col, d, [&](int k, int levels) { q[k] = levels; });
    }
    __device__ static void word_dots(const Block* blocks, int col, const int (&x)[16], int (&dots)[2], float (&d)[2]) {
        dots[0] = dots[1] = 0;
        each_word(blocks, col, d, [&](int k, int levels) { dots[k / 8] = __dp4a(levels, x[k], dots[k / 8]); });
    }
};

// Level types whose blocks hold the levels as int8, at the 2-byte aligned place `levels` gives.
template <typename Levels>
concept Int8Levels = requires(const typename Levels::Block* blocks) { Levels::levels(blocks, 0); };

// The widest token row the single-token int8 kernels stage in shared memory.
constexpr int STAGED_COLS = 8192;

// Lanes a row of the single-token kernels takes: a step of 64 columns each, as many as the next power of two, at most
// a warp's. Idle lanes add only zeros, so a row's sum is the same however many there are.
__device__ __forceinline__ int single_lanes(int cols) {
    const int steps = cols / 64;
    return steps > 16 ? 32 : 1 << (32 - __clz(steps - 1));
}

// The token's 64 levels from column `col` of its int8 row `x`, or of its copy `staged` in shared memory when `staging`.
__device__ __forceinline__ void token_levels(const uint8_t* x, const int4* staged, bool staging, int col,
                                             int (&levels)[16]) {
    // 16-aligned, as `col` is a multiple of 64.
    const int4* quads = reinterpret_cast<const int4*>(x + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = col / 16 + i;
        const int4 quad = staging ? staged[c ^ ((c >> 3) & 3)] : quads[i];
        levels[4 * i] = quad.x;
        levels[4 * i + 1] = quad.y;
        levels[4 * i + 2] = quad.z;
        levels[4 * i + 3] = quad.w;
    }
}

// Whether a token's row holds the sums that a row's minimums multiply, one to each 32 columns.
template <typename Levels>
constexpr bool SUMMED = Levels::MINIMUMS && Levels::SCALE == 32;

// Whether a row's minimums lie under fewer columns each, whose sums the kernels add up.
template <typename Levels>
constexpr bool ADDED = Levels::MINIMUMS && !SUMMED<Levels>;

// Takes from `sum` the minimums `m` of 16 columns each times the sums of a token's values there: its `levels` times
// the scales `first` and `second` of its groups of 32 columns.
__device__ __forceinline__ void less_minimums(const int (&levels)[16], const float (&m)[4], float first, float second,
                                              float& sum) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        int total = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            total = __dp4a(levels[4 * h + k], 0x01010101, total);
        }
        sum = fmaf(-(static_cast<float>(total) * (h < 2 ? first : second)), m[h], sum);
    }
}

// Adds a row's dot products with the token at the 64 columns from `col`, a scale's worth each, times both scales.
template <typename Levels>
__device__ __forceinline__ void add_dots(const int (&dots)[64 / Levels::SCALE], const float (&d)[64 / Levels::SCALE],
                                         const float (&m)[64 / Levels::SCALE], int col, const float* x_scales,
                                         const float* x_sums, float& sum) {
#pragma unroll
    for (int h = 0; h < 64 / Levels::SCALE; ++h) {
        const int group = (col + h * Levels::SCALE) / 32;
        sum = fmaf(static_cast<float>(dots[h]) * x_scales[group], d[h], sum);
        if constexpr (SUMMED<Levels>) {
            sum = fmaf(-x_sums[group], m[h], sum);
        }
    }
}

// Adds the products of a row's 64 columns from `col`, decoded into `q`, `d` and `m`, with the token's `levels` there.
template <typename Levels>
__device__ __forceinline__ void add_decoded(const int (&q)[16], const float (&d)[64 / Levels::SCALE],
                                            const float (&m)[64 / Levels::SCALE], const int (&levels)[16], int col,
                                            const float* x_scales, const float* x_sums, float& sum) {
    constexpr int SCALE = Levels::SCALE, SCALES = 64 / SCALE;
    int dots[SCALES];
#pragma unroll
    for (int h = 0; h < SCALES; ++h) {
        dots[h] = 0;
#pragma unroll
        for (int k = 0; k < SCALE / 4; ++k) {
            dots[h] = __dp4a(q[h * SCALE / 4 + k], levels[h * SCALE / 4 + k], dots[h]);
        }
    }
    add_dots<Levels>(dots, d, m, col, x_scales, x_sums, sum);
    if constexpr (ADDED<Levels>) {
        less_minimums(levels, m, x_scales[col / 32], x_scales[col / 32 + 1], sum);
    }
}

// Adds the products of the row of `blocks` at the 64 columns from `col` with the token's `levels` there.
template <typename Levels>
__device__ __forceinline__ void add_step(const typename Levels::Block* blocks, int col, const int (&levels)[16],
                                         const float* x_scales, const float* x_sums, float& sum) {
    constexpr int SCALES = 64 / Levels::SCALE;
    float d[SCALES], m[SCALES];
    if constexpr (HasDots<Levels>::value) {
        int dots[SCALES];
        Levels::dots(blocks, col, levels, dots, d);
        add_dots<Levels>(dots, d, m, col, x_scales, x_sums, sum);
    } else if constexpr (DotsByWord<Levels>) {
        int dots[SCALES];
        Levels::word_dots(blocks, col, levels, dots, d);
        add_dots<Levels>(dots, d, m, col, x_scales, x_sums, sum);
    } else {
        int q[16];
        Levels::decode(blocks, col, q, d, m);
        add_decoded<Levels>(q, d, m, levels, col, x_scales, x_sums, sum);
    }
}

// The sum of `sum` over the `lanes` lanes of a row, in each of them.
__device__ __forceinline__ float row_sum(float sum, int lanes) {
    for (int offset = lanes / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    return sum;
}

// Puts the `cols` levels of the int8 row `x` in the block's shared memory at `staged`.
__device__ __forceinline__ void stage_levels(const uint8_t* x, int cols, int4* staged) {
    const int4* from = reinterpret_cast<const int4*>(x);
    // Each 16 bytes go where a quarter warp's reads fall in distinct banks.
    for (int c = threadIdx.x; c < cols / 16; c += blockDim.x) {
        staged[c ^ ((c >> 3) & 3)] = from[c];
    }
    __syncthreads();
}

// Block `block` of `Levels::ROWS` warps, `single_lanes` lanes a row: the product of the matrix's row `row` with one
// token's int8 row `x`, in each of the row's lanes, its levels read from `staged` where `staging`. Each lane decodes
// 64 columns a step, every `single_lanes`th step, and adds their levels' dot product with the token's, a scale's worth
// at a time, times both scales.
template <typename Levels>
__device__ __forceinline__ float staged_product(const typename Levels::Block* w, const uint8_t* x, const int4* staged,
                                                bool staging, int rows, int cols, int block, int& row) {
    const int lanes = single_lanes(cols), lane = threadIdx.x % lanes;
    row = (block * Levels::ROWS + threadIdx.x / 32) * (32 / lanes) + threadIdx.x % 32 / lanes;
    const typename Levels::Block* blocks = w + static_cast<size_t>(row) * (cols / Levels::VALUES);
    const float* x_scales = reinterpret_cast<const float*>(x + cols);
    const float* x_sums = x_scales + cols / 32;
    float sum = 0.0f;
    // Rows past the matrix's add nothing: every lane reaches the shuffles.
    for (int col = 64 * lane; row < rows && col < cols; col += 64 * lanes) {
        int levels[16];
        token_levels(x, staged, staging, col, levels);
        add_step<Levels>(blocks, col, levels, x_scales, x_sums, sum);
    }
    return row_sum(sum, lanes);
}

// `staged_product` of a block that stages the token itself, for the types that take it from shared memory.
template <typename Levels>
__device__ __forceinline__ float single_product(const typename Levels::Block* w, const uint8_t* x, int rows, int cols,
                                                int block, int& row) {
    // The IQ types read few weight bytes a level, so the token's levels come from shared memory.
    constexpr bool STAGE = HasDots<Levels>::value;
    __shared__ int4 staged[STAGE ? STAGED_COLS / 16 : 1];
    const bool staging = STAGE && cols <= STAGED_COLS;
    if (staging) {
        stage_levels(x, cols, staged);
    }
    return staged_product<Levels>(w, x, staged, staging, rows, cols, block, row);
}

// Most tokens a launch of the few-token int8 kernels multiplies.
constexpr int FEW_TOKENS = 8;

// As `single_product` for `count` tokens, at most FEW_TOKENS, `x_row(t)` the int8 row of token `t`; lanes decode once
// for all.
template <typename Levels, typename Row>
__device__ __forceinline__ void few_product(const typename Levels::Block* w, const Row& x_row, int rows, int cols,
                                            int block, int count, int& row, float (&sums)[FEW_TOKENS]) {
    constexpr int SCALES = 64 / Levels::SCALE;
    const int lanes = single_lanes(cols), lane = threadIdx.x % lanes;
    row = (block * Levels::ROWS + threadIdx.x / 32) * (32 / lanes) + threadIdx.x % 32 / lanes;
    const typename Levels::Block* blocks = w + static_cast<size_t>(row) * (cols / Levels::VALUES);
#pragma unroll
    for (int t = 0; t < FEW_TOKENS; ++t) {
        sums[t] = 0.0f;
    }
    // Rows past the matrix's add nothing: every lane reaches the shuffles.
    for (int col = 64 * lane; row < rows && col < cols; col += 64 * lanes) {
        int q[16];
        float d[SCALES], m[SCALES];
        Levels::decode(blocks, col, q, d, m);
#pragma unroll
        for (int t = 0; t < FEW_TOKENS; ++t) {
            if (t < count) {
                const uint8_t* token = x_row(t);
                const float* x_scales = reinterpret_cast<const float*>(token + cols);
                int levels[16];
                token_levels(token, nullptr, false, col, levels);
                add_decoded<Levels>(q, d, m, levels, col, x_scales, x_scales + cols / 32, sums[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < FEW_TOKENS; ++t) {
        if (t < count) {
            sums[t] = row_sum(sums[t], lanes);
        }
    }
}

// Adds a lane's `sums` of turn `n` to those `kept` of the turns before, pair by pair, as shuffles add lanes.
template <int HALVINGS, int TOKENS>
__device__ __forceinline__ void add_turn(int n, float (&kept)[HALVINGS][TOKENS], float (&sums)[TOKENS]) {
#pragma unroll
    for (int k = 0; k < HALVINGS; ++k) {
        const bool waits = (n >> k & 1) == 0;
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (waits) {
                kept[k][t] = sums[t];
            } else {
                sums[t] += kept[k][t];
            }
        }
        if (waits) {
            break;
        }
    }
}

// As `few_product` for the first `count` of `tokens`, with `lanes` threads to a row, at least 2: each takes the steps
// of 32 / lanes of a warp's lanes in turn and adds their sums in the order of the warp's shuffles, to the same bits.
// TODO: walk only the turns a row fills: 0.005 ms a pass less for one token on an A40, 0.014 with one for each shape.
template <typename Levels, int TOKENS>
__device__ __forceinline__ void packed_product(const typename Levels::Block* w, const uint8_t* const (&tokens)[TOKENS],
                                               int rows, int cols, int block, int count, int lanes, int& row,
                                               float (&sums)[TOKENS]) {
    constexpr int SCALES = 64 / Levels::SCALE, HALVINGS = 4;
    const int lane = threadIdx.x % lanes, each = 32 / lanes, halvings = __ffs(each) - 1;
    row = block * (blockDim.x / lanes) + threadIdx.x / lanes;
    const typename Levels::Block* blocks = w + static_cast<size_t>(row) * (cols / Levels::VALUES);
    float kept[HALVINGS][TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
#pragma unroll
        for (int k = 0; k < HALVINGS; ++k) {
            kept[k][t] = 0.0f;
        }
    }
#pragma unroll 1
    for (int n = 0; n < each; ++n) {
        // The lanes that the shuffles add first come one after the other: their numbers' bits are reversed.
        const int first = lane + (halvings == 0 ? 0 : static_cast<int>(__brev(n) >> (32 - halvings))) * lanes;
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            sums[t] = 0.0f;
        }
#pragma unroll 1
        for (int col = 64 * first; row < rows && col < cols; col += 64 * 32) {
            if constexpr (TOKENS == 1) {
                const float* x_scales = reinterpret_cast<const float*>(tokens[0] + cols);
                int levels[16];
                token_levels(tokens[0], nullptr, false, col, levels);
                add_step<Levels>(blocks, col, levels, x_scales, x_scales + cols / 32, sums[0]);
            } else {
                int q[16];
                float d[SCALES], m[SCALES];
                Levels::decode(blocks, col, q, d, m);
#pragma unroll
                for (int t = 0; t < TOKENS; ++t) {
                    if (t >= count) {
                        break;
                    }
                    const float* x_scales = reinterpret_cast<const float*>(tokens[t] + cols);
                    int levels[16];
                    token_levels(tokens[t], nullptr, false, col, levels);
                    add_decoded<Levels>(q, d, m, levels, col, x_scales, x_scales + cols / 32, sums[t]);
                }
            }
        }
        add_turn(n, kept, sums);
    }
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        if (t >= count) {
            break;
        }
        sums[t] = row_sum(sums[t], lanes);
    }
}

// The products of a row with each of `tokens`, its `lanes` threads taking one step of 64 columns each.
template <typename Levels, int TOKENS>
__device__ __forceinline__ void step_product(const typename Levels::Block* w, const uint8_t* const (&tokens)[TOKENS],
                                             int rows, int cols, int block, int lanes, int& row,
                                             float (&sums)[TOKENS]) {
    constexpr int SCALES = 64 / Levels::SCALE;
    const int col = 64 * (threadIdx.x % lanes);
    row = block * (blockDim.x / lanes) + threadIdx.x / lanes;
    const typename Levels::Block* blocks = w + static_cast<size_t>(row) * (cols / Levels::VALUES);
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        sums[t] = 0.0f;
    }
    if (row < rows && col < cols) {
        int q[16];
        float d[SCALES], m[SCALES];
        if constexpr (TOKENS > 1) {
            Levels::decode(blocks, col, q, d, m);
        }
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            const float* x_scales = reinterpret_cast<const float*>(tokens[t] + cols);
            int levels[16];
            token_levels(tokens[t], nullptr, false, col, levels);
            if constexpr (TOKENS > 1) {
                add_decoded<Levels>(q, d, m, levels, col, x_scales, x_scales + cols / 32, sums[t]);
            } else {
                add_step<Levels>(blocks, col, levels, x_scales, x_scales + cols / 32, sums[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        sums[t] = row_sum(sums[t], lanes);
    }
}

// Whether `packed_product` for one token comes sooner with a lane's next words loaded while it multiplies those before.
template <typename Levels>
constexpr bool PACKED_AHEAD = false;

// `packed_product` of the one token `x`, a lane's next words loaded while it multiplies those before.
template <typename Levels>
__device__ __forceinline__ void packed_ahead(const typename Levels::Block* w, const uint8_t* x, int rows, int cols,
                                             int block, int lanes, int& row, float& sum) {
    constexpr int SCALES = 64 / Levels::SCALE, HALVINGS = 4;
    const int lane = threadIdx.x % lanes, each = 32 / lanes, halvings = __ffs(each) - 1;
    row = block * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (row >= rows) {
        return;
    }
    const typename Levels::Block* blocks = w + static_cast<size_t>(row) * (cols / Levels::VALUES);
    const float* x_scales = reinterpret_cast<const float*>(x + cols);
    const auto first = [&](int n) {
        return 64 * (lane + (halvings == 0 ? 0 : static_cast<int>(__brev(n) >> (32 - halvings))) * lanes);
    };
    float kept[HALVINGS][1] = {}, sums[1] = {0.0f};
    // A lane past the row's last step has no words in any turn.
    int next = first(0), n = next < cols ? 0 : each;
    struct {
        typename Levels::Words words;
    } coming;
    if (n < each) {
        Levels::load(blocks, next, coming.words);
    }
#pragma unroll 1
    while (n < each) {
        const int col = next;
        const auto now = coming;
        // The turn of the next words: a short row's last turns have none.
        int turn = n;
        next += 64 * 32;
#pragma unroll 1
        while (next >= cols && ++turn < each) {
            next = first(turn);
        }
        if (turn < each) {
            Levels::load(blocks, next, coming.words);
        }
        int q[16], levels[16];
        float d[SCALES], m[SCALES];
        Levels::unpack(now.words, col, q, d, m);
        token_levels(x, nullptr, false, col, levels);
        add_decoded<Levels>(q, d, m, levels, col, x_scales, x_scales + cols / 32, sums[0]);
#pragma unroll 1
        for (; n < turn; ++n) {
            add_turn(n, kept, sums);
            sums[0] = n + 1 < each ? 0.0f : sums[0];
        }
    }
    sum = row_sum(sums[0], lanes);
}

// The products of block `block`'s rows with one token's int8 row `x`, as `single_product` gives them, into `out`.
template <typename Levels>
__device__ __forceinline__ void single_products(const typename Levels::Block* w, const uint8_t* x, float* out,
                                                int rows, int cols, int block) {
    int row;
    const float sum = single_product<Levels>(w, x, rows, cols, block, row);
    if (threadIdx.x % single_lanes(cols) == 0 && row < rows) {
        out[row] = sum;
    }
}
