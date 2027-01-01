// The int8 levels of each type of weights, and the products of a single token and a few with rows of them:
// what the matrix kernels share with a model's kernels that multiply rows within their own work.
//
// Each type `t` gives `T_VALUES` values a block, a scale to each `T_SCALE` of them, `T_MINIMUMS` where it has
// minimums, `T_ROWS` warps a block of the single-token kernels and `T_DOTS` where its single-token steps take the
// dot products straight from its grid. `decode_t(blocks, col, q, d, m)` gives the 64 levels of a row from column
// `col`, a multiple of 64, four to an int in `q`, with the scale of each `T_SCALE` of them in `d` and, where the
// type has them, minimums in `m`: value = d * level - m.

#pragma once

#include "common.h"

typedef struct {
    uchar scales[4];
    uchar codes[128];
} Block_mxfp8;

// 64 values: a scale for each 32, then each value's level.
typedef struct {
    ushort scales[2];
    char levels[64];
} Block_hc8;

typedef struct {
    ushort d;
    char qs[32];
} Block_q8_0;

typedef struct {
    float d;
    char qs[256];
} Block_q8_f32;

// 256 values whose numbers name one of 32 levels: per 32 values a scale, and a word of the trellis's path and of each
// upper bit of their numbers.
typedef struct {
    uchar levels[32];
    float middle, unit;
    uchar scales[8];
    uint words[8][4];
} Block_t4_k;

// As T4_K with 64 levels: the words of the path apart from those of the upper bits.
typedef struct {
    uchar levels[64];
    float middle, unit;
    uchar scales[8];
    uint path[8];
    uint uppers[8][4];
} Block_t5_k;

typedef struct {
    ushort d;
    uchar qs[16];
} Block_q4_0;

typedef struct {
    ushort d;
    ushort m;
    uchar qs[16];
} Block_q4_1;

typedef struct {
    ushort d;
    ushort qh[2];
    uchar qs[16];
} Block_q5_0;

typedef struct {
    ushort d;
    ushort m;
    ushort qh[2];
    uchar qs[16];
} Block_q5_1;

typedef struct {
    ushort d;
    ushort qs[8];
} Block_q2_0;

typedef struct {
    ushort d;
    ushort dmin;
    uchar scales[12];
    uchar qh[32];
    uchar qs[128];
} Block_q5_k;

typedef struct {
    ushort d;
    ushort dmin;
    uchar scales[12];
    uchar qs[128];
} Block_q4_k;

typedef struct {
    ushort d;
    uchar scales[4];
    char qs[256];
} Block_s8_k;

typedef struct {
    ushort d;
    uchar scales[4];
    uchar ql[128];
    uchar qh[64];
} Block_s6_k;

typedef struct {
    ushort d;
    uchar scales[4];
    uchar ql[64];
    uchar qh[32];
} Block_s3_k;

typedef struct {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    ushort d;
} Block_q6_k;

typedef struct {
    uchar scales[16];
    uchar qs[64];
    ushort d;
    ushort dmin;
} Block_q2_k;

typedef struct {
    uchar hmask[32];
    uchar qs[64];
    uchar scales[12];
    ushort d;
} Block_q3_k;

// The bytes of `a` less those of `b`, each modulo 256, as `__vsub4`.
inline uint vsub4(uint a, uint b) { return as_uint(as_uchar4(a) - as_uchar4(b)); }

// The low word of the 64 bits `high:low` shifted right by `shift`, at most 32, as `__funnelshift_rc`.
inline uint funnelshift_rc(uint low, uint high, uint shift) {
    return (uint)(upsample(high, low) >> min(shift, 32u));
}

// Eight bytes from `at`, which is 2-byte aligned.
inline void eight_bytes(__global const uchar* at, uchar* bytes) {
    __global const ushort* pairs = (__global const ushort*)at;
    for (int k = 0; k < 4; ++k) {
        const ushort pair = pairs[k];
        bytes[2 * k] = pair & 0xFF;
        bytes[2 * k + 1] = pair >> 8;
    }
}

// Four bytes from two 16-bit words, as blocks of an odd number of words align only to 2 bytes.
inline uint two_words(__global const ushort* words) { return words[0] | (uint)words[1] << 16; }

// The `n` words of bytes from `at`, 2-byte aligned, read as `n + 1` aligned words and shifted into place; the
// word past them must lie in the same allocation.
inline void aligned_words(__global const uchar* at, uint* out, int n) {
    const uint misaligned = (uint)((size_t)at & 2);
    __global const uint* words = (__global const uint*)(at - misaligned);
    const uint shift = misaligned * 8;
    uint w = words[0];
    for (int k = 0; k < n; ++k) {
        const uint next = words[k + 1];
        out[k] = (uint)(upsample(next, w) >> shift);
        w = next;
    }
}

// As `aligned_words` in two halves: the `n + 1` aligned words that the bytes from `at` lie in, and behind them the
// bits to shift them by.
inline void load_around(__global const uchar* at, uint* w, int n) {
    const uint misaligned = (uint)((size_t)at & 2);
    __global const uint* words = (__global const uint*)(at - misaligned);
    w[n + 1] = misaligned * 8;
    for (int k = 0; k <= n; ++k) {
        w[k] = words[k];
    }
}

// The `n` words of bytes in what `load_around` gives.
inline void shift_words(const uint* w, uint* out, int n) {
    for (int k = 0; k < n; ++k) {
        out[k] = (uint)(upsample(w[k + 1], w[k]) >> w[n + 1]);
    }
}

// The 6-bit scale and min of sub-block `j` of a K-quant super-block.
inline void scale_min_k4(int j, __global const uchar* q, int* scale, int* min) {
    if (j < 4) {
        *scale = q[j] & 63;
        *min = q[j + 4] & 63;
    } else {
        *scale = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

#define Q5_K_VALUES 256
#define Q5_K_SCALE 32
#define Q5_K_MINIMUMS 1
// TODO: time CUDA's counts on an Arc card: 1 row for `Q5_K` and `T5_K`, 2 for `T4_K`, `Q2_0` and `S2_E8P`.
#define Q5_K_ROWS 4
#define Q5_K_DOTS 0
inline void decode_q5_k(__global const Block_q5_k* blocks, int col, int* q, float* d, float* m) {
    __global const uchar* bytes = (__global const uchar*)(blocks + col / 256);
    const int pair = (col % 256) / 64;
    const uint4 head = *(__global const uint4*)bytes;
    const uint4 fifths[2] = {*(__global const uint4*)(bytes + 16), *(__global const uint4*)(bytes + 32)};
    const uint4 lows[2] = {*(__global const uint4*)(bytes + 48 + 32 * pair),
                           *(__global const uint4*)(bytes + 64 + 32 * pair)};
    const float dd = from_f16((ushort)head.x), dm = from_f16((ushort)(head.x >> 16));
    for (int i = 0; i < 2; ++i) {
        const int j = 2 * pair + i;
        // Selects rather than an array, which a variable index would put in memory.
        // TODO: take the bytes by shifts as `unpack_q4_k` does, timed on a card that runs OpenCL.
#define WORD(k) ((k) / 4 == 0 ? head.y : (k) / 4 == 1 ? head.z : head.w)
#define BYTE(k) ((int)((WORD(k) >> (8 * ((k) % 4))) & 0xFF))
        int scale, min;
        if (j < 4) {
            scale = BYTE(j) & 63;
            min = BYTE(j + 4) & 63;
        } else {
            scale = (BYTE(j + 4) & 0xF) | ((BYTE(j - 4) >> 6) << 4);
            min = (BYTE(j + 4) >> 4) | ((BYTE(j) >> 6) << 4);
        }
#undef BYTE
#undef WORD
        d[i] = dd * scale;
        m[i] = dm * min;
    }
    const uint lw[8] = {lows[0].x, lows[0].y, lows[0].z, lows[0].w, lows[1].x, lows[1].y, lows[1].z, lows[1].w};
    const uint fw[8] = {fifths[0].x, fifths[0].y, fifths[0].z, fifths[0].w,
                        fifths[1].x, fifths[1].y, fifths[1].z, fifths[1].w};
    for (int k = 0; k < 8; ++k) {
        const uint low = lw[k], fifth = fw[k];
        q[k] = (int)((low & 0x0F0F0F0Fu) | (((fifth >> (2 * pair)) & 0x01010101u) << 4));
        q[8 + k] = (int)(((low >> 4) & 0x0F0F0F0Fu) | (((fifth >> (2 * pair + 1)) & 0x01010101u) << 4));
    }
}

#define Q4_K_VALUES 256
#define Q4_K_SCALE 32
#define Q4_K_MINIMUMS 1
#define Q4_K_ROWS 2
#define Q4_K_DOTS 0
// The words that 64 columns lie in, which `load` gives apart from their decoding so the loads can go out early.
typedef uint4 Words_q4_k[3];
inline void load_q4_k(__global const Block_q4_k* blocks, int col, uint4* w) {
    __global const uchar* bytes = (__global const uchar*)(blocks + col / 256);
    const int pair = (col % 256) / 64;
    w[0] = *(__global const uint4*)bytes;
    w[1] = *(__global const uint4*)(bytes + 16 + 32 * pair);
    w[2] = *(__global const uint4*)(bytes + 32 + 32 * pair);
}
// The levels, scales and minimums of the words `load` gives of the 64 columns from `col`.
inline void unpack_q4_k(const uint4* w, int col, int* q, float* d, float* m) {
    const int pair = (col % 256) / 64;
    const uint4 head = w[0], lows[2] = {w[1], w[2]};
    const float dd = from_f16((ushort)head.x), dm = from_f16((ushort)(head.x >> 16));
    for (int i = 0; i < 2; ++i) {
        // Sub-block `2 pair + i`'s bytes lie at byte `(2 pair + i) % 4` of each scale word, taken by shifts.
        const int shift = 8 * (2 * (pair % 2) + i);
        const uint first = head.y >> shift, second = head.z >> shift, third = head.w >> shift;
        const uint scale = pair < 2 ? first & 63 : (third & 0xF) | (first >> 6 & 3) << 4;
        const uint min = pair < 2 ? second & 63 : (third >> 4 & 0xF) | (second >> 6 & 3) << 4;
        d[i] = dd * (float)scale;
        m[i] = dm * (float)min;
    }
    const uint lw[8] = {lows[0].x, lows[0].y, lows[0].z, lows[0].w, lows[1].x, lows[1].y, lows[1].z, lows[1].w};
    for (int k = 0; k < 8; ++k) {
        q[k] = (int)(lw[k] & 0x0F0F0F0Fu);
        q[8 + k] = (int)((lw[k] >> 4) & 0x0F0F0F0Fu);
    }
}
inline void decode_q4_k(__global const Block_q4_k* blocks, int col, int* q, float* d, float* m) {
    Words_q4_k w;
    load_q4_k(blocks, col, w);
    unpack_q4_k(w, col, q, d, m);
}

#define Q4_0_VALUES 32
#define Q4_0_SCALE 32
#define Q4_0_MINIMUMS 0
#define Q4_0_ROWS 2
#define Q4_0_DOTS 0
// Q4_0's levels are its nibbles less 8, with a scale to each block of 32.
inline void decode_q4_0(__global const Block_q4_0* blocks, int col, int* q, float* d, float* m) {
    // Two blocks are 36 bytes and a row holds whole pairs, so the pair is 4-aligned.
    __global const uint* words = (__global const uint*)(blocks + col / 32);
    uint w[9];
    for (int k = 0; k < 9; ++k) {
        w[k] = words[k];
    }
    d[0] = from_f16((ushort)w[0]);
    d[1] = from_f16((ushort)(w[4] >> 16));
    for (int i = 0; i < 4; ++i) {
        const uint first = funnelshift_rc(w[i], w[i + 1], 16), second = w[5 + i];
        q[i] = (int)vsub4(first & 0x0F0F0F0Fu, 0x08080808u);
        q[4 + i] = (int)vsub4(first >> 4 & 0x0F0F0F0Fu, 0x08080808u);
        q[8 + i] = (int)vsub4(second & 0x0F0F0F0Fu, 0x08080808u);
        q[12 + i] = (int)vsub4(second >> 4 & 0x0F0F0F0Fu, 0x08080808u);
    }
}

#define Q4_1_VALUES 32
#define Q4_1_SCALE 32
#define Q4_1_MINIMUMS 1
#define Q4_1_ROWS 2
#define Q4_1_DOTS 0
// Q4_1's levels are its nibbles, with a scale and a minimum to each block of 32.
inline void decode_q4_1(__global const Block_q4_1* blocks, int col, int* q, float* d, float* m) {
    // Two blocks are 40 bytes, five words each.
    __global const uint* words = (__global const uint*)(blocks + col / 32);
    for (int i = 0; i < 2; ++i) {
        const uint head = words[5 * i];
        d[i] = from_f16((ushort)head);
        m[i] = -from_f16((ushort)(head >> 16));
        for (int k = 0; k < 4; ++k) {
            const uint codes = words[5 * i + 1 + k];
            q[8 * i + k] = (int)(codes & 0x0F0F0F0Fu);
            q[8 * i + 4 + k] = (int)(codes >> 4 & 0x0F0F0F0Fu);
        }
    }
}

// Four bytes 16 where the low four of `bits` are set, else 0.
inline uint sixteens(uint bits) { return (bits & 0xF) * 0x02040810u & 0x10101010u; }

#define Q5_0_VALUES 32
#define Q5_0_SCALE 32
#define Q5_0_MINIMUMS 0
#define Q5_0_ROWS 2
#define Q5_0_DOTS 0
// Q5_0's levels are its nibbles under their fifth bits, less 16, with a scale to each block of 32.
inline void decode_q5_0(__global const Block_q5_0* blocks, int col, int* q, float* d, float* m) {
    // Two blocks are 44 bytes and a row holds whole pairs, so the pair is 4-aligned.
    __global const uint* words = (__global const uint*)(blocks + col / 32);
    uint w[11];
    for (int k = 0; k < 11; ++k) {
        w[k] = words[k];
    }
    d[0] = from_f16((ushort)w[0]);
    d[1] = from_f16((ushort)(w[5] >> 16));
    // Setting the upper four bits of a byte, where its fifth is clear, takes 16 from it.
    const uint first = ~funnelshift_rc(w[0], w[1], 16), second = ~w[6];
    for (int k = 0; k < 4; ++k) {
        const uint codes = funnelshift_rc(w[1 + k], w[2 + k], 16);
        q[k] = (int)((codes & 0x0F0F0F0Fu) | sixteens(first >> (4 * k)) * 15);
        q[4 + k] = (int)((codes >> 4 & 0x0F0F0F0Fu) | sixteens(first >> (16 + 4 * k)) * 15);
        q[8 + k] = (int)((w[7 + k] & 0x0F0F0F0Fu) | sixteens(second >> (4 * k)) * 15);
        q[12 + k] = (int)((w[7 + k] >> 4 & 0x0F0F0F0Fu) | sixteens(second >> (16 + 4 * k)) * 15);
    }
}

#define Q5_1_VALUES 32
#define Q5_1_SCALE 32
#define Q5_1_MINIMUMS 1
#define Q5_1_ROWS 2
#define Q5_1_DOTS 0
// Q5_1's levels are its nibbles under their fifth bits, with a scale and a minimum to each block of 32.
inline void decode_q5_1(__global const Block_q5_1* blocks, int col, int* q, float* d, float* m) {
    // Two blocks are 48 bytes, six words each.
    __global const uint* words = (__global const uint*)(blocks + col / 32);
    for (int i = 0; i < 2; ++i) {
        const uint head = words[6 * i], fifths = words[6 * i + 1];
        d[i] = from_f16((ushort)head);
        m[i] = -from_f16((ushort)(head >> 16));
        for (int k = 0; k < 4; ++k) {
            const uint codes = words[6 * i + 2 + k];
            q[8 * i + k] = (int)((codes & 0x0F0F0F0Fu) | sixteens(fifths >> (4 * k)));
            q[8 * i + 4 + k] = (int)((codes >> 4 & 0x0F0F0F0Fu) | sixteens(fifths >> (16 + 4 * k)));
        }
    }
}

#define Q2_0_VALUES 64
#define Q2_0_SCALE 32
#define Q2_0_MINIMUMS 0
#define Q2_0_ROWS 4
#define Q2_0_DOTS 0
// Q2_0's levels are its 2-bit codes less 1, with a scale to each block of 64.
inline void decode_q2_0(__global const Block_q2_0* blocks, int col, int* q, float* d, float* m) {
    // A row holds whole pairs of blocks, 36 bytes, so its odd blocks end on a word and its even ones start on one.
    const int odd = col / 64 % 2;
    __global const uint* words = (__global const uint*)(blocks + col / 64 - odd) + 4 * odd;
    uint w[5];
    for (int k = 0; k < 5; ++k) {
        w[k] = words[k];
    }
    d[0] = d[1] = from_f16((ushort)(w[0] >> (16 * odd)));
    for (int k = 0; k < 16; ++k) {
        const uint codes = funnelshift_rc(w[k / 4], w[k / 4 + 1], 16 + 16 * odd);
        const uint pairs = (codes >> (8 * (k % 4)) & 0xFF) * 0x1001u & 0x000F000Fu;
        q[k] = (int)vsub4(pairs * 0x41u & 0x03030303u, 0x01010101u);
    }
}

#define Q2_K_VALUES 256
#define Q2_K_SCALE 16
#define Q2_K_MINIMUMS 1
#define Q2_K_ROWS 2
#define Q2_K_DOTS 0
// Q2_K's levels are 0 to 3: each 32 values take two bits of the 32 bytes that 128 of them share.
inline void decode_q2_k(__global const Block_q2_k* blocks, int col, int* q, float* d, float* m) {
    // Blocks are 84 bytes, so 4-aligned.
    __global const uint* words = (__global const uint*)(blocks + col / 256);
    const int part = (col % 256) / 64;
    const uint units = words[20], scales = words[part];
    const float dd = from_f16((ushort)units), dm = from_f16((ushort)(units >> 16));
    for (int g = 0; g < 4; ++g) {
        d[g] = dd * (float)(scales >> (8 * g) & 0xF);
        m[g] = dm * (float)(scales >> (8 * g + 4) & 0xF);
    }
    __global const uint* quarters = words + 4 + 8 * (part / 2);
    for (int k = 0; k < 8; ++k) {
        const uint four = quarters[k] >> (4 * (part % 2));
        q[k] = (int)(four & 0x03030303u);
        q[8 + k] = (int)(four >> 2 & 0x03030303u);
    }
}

#define Q3_K_VALUES 256
#define Q3_K_SCALE 16
#define Q3_K_MINIMUMS 0
#define Q3_K_ROWS 1
#define Q3_K_DOTS 0
// Q3_K's levels less 4 are -4 to 3: two bits a value as Q2_K's, under a third of the byte of eight values 32 apart.
inline void decode_q3_k(__global const Block_q3_k* blocks, int col, int* q, float* d, float* m) {
    __global const Block_q3_k* block = blocks + col / 256;
    const int part = (col % 256) / 64;
    const float scale = from_f16(block->d);
    // Of each 6-bit scale, the nibbles lie in the first eight bytes and the top bits in the last four.
    const uint nibbles = two_words((__global const ushort*)(block->scales + 4 * (part % 2)));
    const uint tops = two_words((__global const ushort*)(block->scales + 8));
    const uint scales = (nibbles >> (4 * (part / 2)) & 0x0F0F0F0Fu) | (tops >> (2 * part) & 0x03030303u) << 4;
    for (int g = 0; g < 4; ++g) {
        d[g] = scale * (float)((int)(scales >> (8 * g) & 0x3F) - 32);
    }
    // Blocks are 110 bytes, so 2-aligned; the word past the third and low bits is the block's own.
    uint lows[8], thirds[8];
    aligned_words(block->qs + 32 * (part / 2), lows, 8);
    aligned_words(block->hmask, thirds, 8);
    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 8; ++k) {
            const uint low = lows[k] >> (2 * (2 * (part % 2) + i)) & 0x03030303u;
            const uint third = thirds[k] >> (2 * part + i) & 0x01010101u;
            q[8 * i + k] = (int)vsub4(low | third << 2, 0x04040404u);
        }
    }
}

#define Q6_K_VALUES 256
#define Q6_K_SCALE 16
#define Q6_K_MINIMUMS 0
#define Q6_K_ROWS 1
#define Q6_K_DOTS 0
// TODO: in the persistent reads swap halves between lanes, as CUDA's Q6KPairedLevels does, once timed on an Arc card.
// The scales' halfwords, then 17 aligned words around the low bits and 9 around the high bits, each with the bits to
// shift them by behind.
typedef uint Words_q6_k[31];
inline void load_q6_k(__global const Block_q6_k* blocks, int col, uint* w) {
    __global const Block_q6_k* block = blocks + col / 256;
    const int part = (col % 256) / 64, side = part / 2, nibble = part % 2;
    __global const ushort* scales = (__global const ushort*)(block->scales + 8 * side + 4 * nibble);
    w[0] = block->d;
    w[1] = scales[0];
    w[2] = scales[1];
    // Blocks are 210 bytes, so 2-aligned; the word past the low and high bits is the block's own.
    load_around(block->ql + 64 * side, w + 3, 16);
    load_around(block->qh + 32 * side, w + 21, 8);
}
inline void unpack_q6_k(const uint* w, int col, int* q, float* d, float* m) {
    const int nibble = (col % 256) / 64 % 2;
    const float scale = from_f16((ushort)w[0]);
    const uint scales = w[1] | w[2] << 16;
    for (int g = 0; g < 4; ++g) {
        d[g] = scale * (char)(scales >> (8 * g));
    }
    uint lows[16], highs[8];
    shift_words(w + 3, lows, 16);
    shift_words(w + 21, highs, 8);
    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 8; ++k) {
            const uint low = (lows[8 * i + k] >> (4 * nibble)) & 0x0F0F0F0Fu;
            const uint high = (highs[k] >> (2 * (2 * nibble + i))) & 0x03030303u;
            q[8 * i + k] = (int)vsub4(low | high << 4, 0x20202020u);
        }
    }
}
inline void decode_q6_k(__global const Block_q6_k* blocks, int col, int* q, float* d, float* m) {
    Words_q6_k w;
    load_q6_k(blocks, col, w);
    unpack_q6_k(w, col, q, d, m);
}

#define Q8_0_VALUES 32
#define Q8_0_SCALE 32
#define Q8_0_MINIMUMS 0
#define Q8_0_ROWS 1
#define Q8_0_DOTS 0
typedef uint Words_q8_0[17];
inline void load_q8_0(__global const Block_q8_0* blocks, int col, uint* w) {
    // Two blocks are 68 bytes and a row holds whole pairs, so the pair is 4-aligned.
    __global const uint* words = (__global const uint*)(blocks + col / 32);
    for (int k = 0; k < 17; ++k) {
        w[k] = words[k];
    }
}
inline void unpack_q8_0(const uint* w, int col, int* q, float* d, float* m) {
    d[0] = from_f16((ushort)w[0]);
    d[1] = from_f16((ushort)(w[8] >> 16));
    for (int k = 0; k < 8; ++k) {
        q[k] = (int)byte_perm(w[k], w[k + 1], 0x5432);
        q[8 + k] = (int)w[9 + k];
    }
}
inline void decode_q8_0(__global const Block_q8_0* blocks, int col, int* q, float* d, float* m) {
    Words_q8_0 w;
    load_q8_0(blocks, col, w);
    unpack_q8_0(w, col, q, d, m);
}

#define Q8_F32_VALUES 256
#define Q8_F32_SCALE 32
#define Q8_F32_MINIMUMS 0
#define Q8_F32_ROWS 1
#define Q8_F32_DOTS 0
inline void decode_q8_f32(__global const Block_q8_f32* blocks, int col, int* q, float* d, float* m) {
    __global const Block_q8_f32* block = blocks + col / 256;
    d[0] = d[1] = block->d;
    __global const int* words = (__global const int*)block->qs + col % 256 / 4;
    for (int k = 0; k < 16; ++k) {
        q[k] = words[k];
    }
}

// The levels of trellis-coded matrices. The code, and its numbers taken apart in nibbles for byte lookups, derive from
// Aether's `packed_dense.cu`, Basalt's file, under the two projects' MIT licences in `third_party/`.

// The levels of the 32 values of a word of the `path`, which follows the word `before`, whose numbers have the bits
// `uppers` atop: of a table of `eights` times eight levels.
inline void trellis_levels(const uint* table, int eights, uint before, uint path, uint4 uppers, int* q) {
    const uint first = (path << 2 | before >> 30) ^ (path << 4 | before >> 28);
    const uint second = path ^ (path << 5 | before >> 27) ^ (path << 6 | before >> 26);
    // Unrolled, so that the levels stay in registers.
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        // Per value a nibble, its place among eight levels; the bits above name the eight.
        const uint place = ((first >> g) & 0x11111111u) | ((second >> g) & 0x11111111u) << 1 |
                           ((uppers.x >> g) & 0x11111111u) << 2;
        const uint3 above = (uppers.yzw >> (uint3)(g)) & (uint3)(0x11111111u);
        uint low = 0, high = 0;
        #pragma unroll
        for (int k = 0; k < eights; ++k) {
            const uint named = (above.x ^ (k & 1 ? 0u : 0x11111111u)) & (above.y ^ (k & 2 ? 0u : 0x11111111u)) &
                               (above.z ^ (k & 4 ? 0u : 0x11111111u));
            // A lowest bit in each of four bytes for the nibbles of the word's halves.
            const uint2 halves = (uint2)(named & 0xFFFFu, named >> 16);
            const uint2 pairs = (halves | halves << 8) & (uint2)(0x00110011u);
            const uint2 bytes = (pairs | pairs << 4) & (uint2)(0x01010101u);
            low |= byte_perm(table[2 * k], table[2 * k + 1], place & 0xFFFFu) & (bytes.x * 0xFFu);
            high |= byte_perm(table[2 * k], table[2 * k + 1], place >> 16) & (bytes.y * 0xFFu);
        }
        q[2 * g] = (int)low;
        q[2 * g + 1] = (int)high;
    }
}

// The scale of a byte, the top of an f32: three bits of its mantissa under an exponent from 2^-25 on.
inline float trellis_scale(uchar scale) { return as_float(((uint)scale << 20) + 0x33000000u); }

#define T4_K_VALUES 256
#define T4_K_SCALE 32
#define T4_K_MINIMUMS 1
#define T4_K_ROWS 4
#define T4_K_DOTS 0
inline void decode_t4_k(__global const Block_t4_k* blocks, int col, int* q, float* d, float* m) {
    __global const Block_t4_k* block = blocks + col / 256;
    const int sub = col % 256 / 32;
    __global const uint* levels = (__global const uint*)block->levels;
    uint table[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        table[k] = levels[k];
    }
    uint before = sub == 0 ? 0 : block->words[sub - 1][0];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        d[i] = trellis_scale(block->scales[sub + i]) * block->unit;
        m[i] = d[i] * block->middle;
        const uint4 four = *(__global const uint4*)block->words[sub + i];
        trellis_levels(table, 4, before, four.x, (uint4)(four.yzw, 0), q + 8 * i);
        before = four.x;
    }
}

#define T5_K_VALUES 256
#define T5_K_SCALE 32
#define T5_K_MINIMUMS 1
#define T5_K_ROWS 4
#define T5_K_DOTS 0
inline void decode_t5_k(__global const Block_t5_k* blocks, int col, int* q, float* d, float* m) {
    __global const Block_t5_k* block = blocks + col / 256;
    const int sub = col % 256 / 32;
    __global const uint* levels = (__global const uint*)block->levels;
    uint table[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        table[k] = levels[k];
    }
    uint before = sub == 0 ? 0 : block->path[sub - 1];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        d[i] = trellis_scale(block->scales[sub + i]) * block->unit;
        m[i] = d[i] * block->middle;
        const uint path = block->path[sub + i];
        trellis_levels(table, 8, before, path, *(__global const uint4*)block->uppers[sub + i], q + 8 * i);
        before = path;
    }
}

// The `n` words of bytes from `at`, 2-byte aligned, which may end their allocation: no word past them is read.
inline void closing_words(__global const uchar* at, uint* out, int n) {
    const uint misaligned = (uint)((size_t)at & 2);
    __global const uint* words = (__global const uint*)(at - misaligned);
    uint w = words[0];
    for (int k = 0; k < n; ++k) {
        const uint next = words[k + 1 < n ? k + 1 : n - 1 + misaligned / 2];
        out[k] = (uint)(upsample(next, w) >> (misaligned * 8));
        w = next;
    }
}

// The scale of the 64 values `quarter` of a block that starts with the scale `d` and four parts of it, `scales`, in
// steps of `step`.
inline float quarter_scale(ushort d, __global const uchar* scales, int quarter, float step) {
    return from_f16(d) * ((float)scales[quarter] * step);
}

// The four nibbles of 16 bits, a byte each.
inline uint nibble_bytes(uint x) {
    x = (x | x << 8) & 0x00FF00FFu;
    return (x | x << 4) & 0x0F0F0F0Fu;
}

// The four pairs of bits of a byte, a byte each.
inline uint pair_bytes(uint x) {
    x = (x | x << 12) & 0x000F000Fu;
    return (x | x << 6) & 0x03030303u;
}

// Twice each byte of `levels`, at most 63, less the byte of `less`, at most 127: the top bits keep each subtraction
// within its byte.
inline int doubled_less(uint levels, uint less) {
    return (int)(((levels << 1 | 0x80808080u) - less) ^ 0x80808080u);
}

#define S8_K_VALUES 256
#define S8_K_SCALE 32
#define S8_K_MINIMUMS 0
#define S8_K_ROWS 1
#define S8_K_DOTS 0
inline void decode_s8_k(__global const Block_s8_k* blocks, int col, int* q, float* d, float* m) {
    __global const Block_s8_k* block = blocks + col / 256;
    const int quarter = (col % 256) / 64;
    d[0] = d[1] = quarter_scale(block->d, block->scales, quarter, 1.0f / 255.0f);
    closing_words((__global const uchar*)block->qs + 64 * quarter, (uint*)q, 16);
}

#define S6_K_VALUES 256
#define S6_K_SCALE 32
#define S6_K_MINIMUMS 0
#define S6_K_ROWS 1
#define S6_K_DOTS 0
// S6_K's levels less 31.5, taken twice under half the scale to be whole.
inline void decode_s6_k(__global const Block_s6_k* blocks, int col, int* q, float* d, float* m) {
    __global const Block_s6_k* block = blocks + col / 256;
    const int quarter = (col % 256) / 64;
    d[0] = d[1] = quarter_scale(block->d, block->scales, quarter, 0.5f / 255.0f);
    uint lows[8], highs[4];
    closing_words(block->ql + 32 * quarter, lows, 8);
    closing_words(block->qh + 16 * quarter, highs, 4);
    for (int k = 0; k < 16; ++k) {
        const uint low = nibble_bytes(lows[k / 2] >> (16 * (k % 2)) & 0xFFFFu);
        const uint high = pair_bytes(highs[k / 4] >> (8 * (k % 4)) & 0xFFu);
        q[k] = doubled_less(low | high << 4, 0x3F3F3F3Fu);
    }
}

// The four lowest bits of `x`, a byte each.
inline uint bit_bytes(uint x) { return ((x & 0xF) * 0x00204081u) & 0x01010101u; }

#define S3_K_VALUES 256
#define S3_K_SCALE 32
#define S3_K_MINIMUMS 0
#define S3_K_ROWS 1
#define S3_K_DOTS 0
// S3_K's levels less 3.5, taken twice under half the scale to be whole.
inline void decode_s3_k(__global const Block_s3_k* blocks, int col, int* q, float* d, float* m) {
    __global const Block_s3_k* block = blocks + col / 256;
    const int quarter = (col % 256) / 64;
    d[0] = d[1] = quarter_scale(block->d, block->scales, quarter, 0.5f / 255.0f);
    uint lows[4], highs[2];
    closing_words(block->ql + 16 * quarter, lows, 4);
    closing_words(block->qh + 8 * quarter, highs, 2);
    for (int k = 0; k < 16; ++k) {
        const uint low = pair_bytes(lows[k / 4] >> (8 * (k % 4)) & 0xFFu);
        q[k] = doubled_less(low | bit_bytes(highs[k / 8] >> (4 * (k % 8))) << 2, 0x07070707u);
    }
}

// The widest token row the single-token int8 kernels stage in local memory.
#define STAGED_COLS 8192

// Most tokens a launch of the few-token int8 kernels multiplies.
#define FEW_TOKENS 8

// Lanes a row of the single-token kernels takes: a step of 64 columns each, as many as the next power of two, at most
// a warp's. Idle lanes add only zeros, so a row's sum is the same however many there are.
inline int single_lanes(int cols) {
    const int steps = cols / 64;
    return steps > 16 ? 32 : 1 << (32 - clz(steps - 1));
}

// The token's 64 levels from column `col` of its int8 row `x`, or of its copy `staged` in local memory when
// `staging`.
inline void token_levels(__global const uchar* x, __local const int4* staged, bool staging, int col, int* levels) {
    // 16-aligned, as `col` is a multiple of 64.
    __global const int4* quads = (__global const int4*)(x + col);
    for (int i = 0; i < 4; ++i) {
        const int c = col / 16 + i;
        const int4 quad = staging ? staged[c ^ ((c >> 3) & 3)] : quads[i];
        levels[4 * i] = quad.x;
        levels[4 * i + 1] = quad.y;
        levels[4 * i + 2] = quad.z;
        levels[4 * i + 3] = quad.w;
    }
}

// The token's 64 levels from column `col` of its int8 row `x` in local memory.
inline void token_levels_local(__local const uchar* x, int col, int* levels) {
    for (int i = 0; i < 4; ++i) {
        const int4 quad = vload4(0, (__local const int*)(x + col + 16 * i));
        levels[4 * i] = quad.x;
        levels[4 * i + 1] = quad.y;
        levels[4 * i + 2] = quad.z;
        levels[4 * i + 3] = quad.w;
    }
}

// The row's dot products with the token at the 64 columns from `col`, a scale's worth each, from the decoded
// levels `q`.
inline void decoded_dots(const int* q, const int* levels, int scale, int* dots) {
    for (int h = 0; h < 64 / scale; ++h) {
        dots[h] = 0;
        for (int k = 0; k < scale / 4; ++k) {
            dots[h] = dp4a(q[h * scale / 4 + k], levels[h * scale / 4 + k], dots[h]);
        }
    }
}

// Whether a token's row holds the sums that the minimums of type `NAME` multiply, one to each 32 columns.
#define SUMMED(NAME) (NAME##_MINIMUMS && NAME##_SCALE == 32)

// Whether the minimums of type `NAME` lie under fewer columns each, whose sums the kernels add up.
#define ADDED(NAME) (NAME##_MINIMUMS && NAME##_SCALE != 32)

// Takes from `sum` the minimums `m` of 16 columns each times the sums of a token's values there: its `levels`
// times the scales `first` and `second` of its groups of 32 columns.
inline float less_minimums(const int* levels, const float* m, float first, float second, float sum) {
    for (int h = 0; h < 4; ++h) {
        int total = 0;
        for (int k = 0; k < 4; ++k) {
            total = dp4a(levels[4 * h + k], 0x01010101, total);
        }
        sum = fma(-((float)total * (h < 2 ? first : second)), m[h], sum);
    }
    return sum;
}

// Adds a row's dot products with the token at the 64 columns from `col`, a scale's worth each, times both scales.
inline float add_dots(const int* dots, const float* d, const float* m, int scale, bool minimums, int col,
                      __global const float* x_scales, __global const float* x_sums, float sum) {
    for (int h = 0; h < 64 / scale; ++h) {
        const int group = (col + h * scale) / 32;
        sum = fma((float)dots[h] * x_scales[group], d[h], sum);
        if (minimums) {
            sum = fma(-x_sums[group], m[h], sum);
        }
    }
    return sum;
}

// As `add_dots`, the token's scales and sums in local memory.
inline float add_dots_local(const int* dots, const float* d, const float* m, int scale, bool minimums, int col,
                            __local const float* x_scales, __local const float* x_sums, float sum) {
    for (int h = 0; h < 64 / scale; ++h) {
        const int group = (col + h * scale) / 32;
        sum = fma((float)dots[h] * x_scales[group], d[h], sum);
        if (minimums) {
            sum = fma(-x_sums[group], m[h], sum);
        }
    }
    return sum;
}

// The sum of `sum` over the `lanes` lanes of a row, in each of them.
inline float row_sum(float sum, int lanes) {
    for (int offset = lanes / 2; offset > 0; offset /= 2) {
        sum += shfl_xor_f(sum, offset);
    }
    return sum;
}

// Defines the single and few-token products of type `name`, `NAME` its constants' prefix:
//
// `single_product_name`: block `block` of `NAME_ROWS` warps, `single_lanes` lanes a row, the product of the
// matrix's row `row` with one token's int8 row `x`, in each of the row's lanes. Each lane decodes 64 columns a
// step, every `single_lanes`th step, and adds their levels' dot product with the token's, a scale's worth at a
// time, times both scales. `staged` holds STAGED_COLS / 16 int4 of local memory where the type has dots, else one.
//
// `few_product_name`: the same for `count` tokens, at most FEW_TOKENS, token `t`'s int8 row at `tokens[t]`; lanes
// decode once for all.
#define LEVEL_PRODUCTS(name, NAME)                                                                                 \
    inline void dots_by_decode_##name(__global const Block_##name* blocks, int col, const int* levels, int* dots, \
                                      float* d, float* m) {                                                       \
        int q[16];                                                                                                 \
        decode_##name(blocks, col, q, d, m);                                                                      \
        decoded_dots(q, levels, NAME##_SCALE, dots);                                                              \
    }                                                                                                              \
    inline float single_product_##name(__global const Block_##name* w, __global const uchar* x, int rows,         \
                                       int cols, int block, int* row_of, __local int4* staged) {                  \
        /* The IQ types read few weight bytes a level, so the token's levels come from local memory. */           \
        const bool staging = NAME##_DOTS && cols <= STAGED_COLS;                                                   \
        if (staging) {                                                                                             \
            __global const int4* from = (__global const int4*)x;                                                   \
            /* Each 16 bytes go where a quarter warp's reads fall in distinct banks. */                            \
            for (int c = threadIdx_x; c < cols / 16; c += blockDim_x) {                                            \
                staged[c ^ ((c >> 3) & 3)] = from[c];                                                              \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
        }                                                                                                          \
        const int lanes = single_lanes(cols), lane = threadIdx_x % lanes;                                          \
        const int row = (block * NAME##_ROWS + threadIdx_x / 32) * (32 / lanes) + threadIdx_x % 32 / lanes;        \
        *row_of = row;                                                                                             \
        __global const Block_##name* blocks = w + (size_t)row * (cols / NAME##_VALUES);                           \
        __global const float* x_scales = (__global const float*)(x + cols);                                       \
        __global const float* x_sums = x_scales + cols / 32;                                                       \
        float sum = 0.0f;                                                                                          \
        /* Rows past the matrix's add nothing: every lane reaches the shuffles. */                                 \
        for (int col = 64 * lane; row < rows && col < cols; col += 64 * lanes) {                                   \
            int levels[16], dots[64 / NAME##_SCALE];                                                               \
            float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                      \
            token_levels(x, staged, staging, col, levels);                                                         \
            if (NAME##_DOTS) {                                                                                     \
                DOTS_##NAME(blocks, col, levels, dots, d, m);                                                      \
            } else {                                                                                               \
                dots_by_decode_##name(blocks, col, levels, dots, d, m);                                            \
            }                                                                                                      \
            sum = add_dots(dots, d, m, NAME##_SCALE, SUMMED(NAME), col, x_scales, x_sums, sum);                    \
            if (ADDED(NAME)) {                                                                                     \
                sum = less_minimums(levels, m, x_scales[col / 32], x_scales[col / 32 + 1], sum);                   \
            }                                                                                                      \
        }                                                                                                          \
        return row_sum(sum, lanes);                                                                                \
    }                                                                                                              \
    inline void few_product_##name(__global const Block_##name* w, __global const uchar* const* tokens, int rows, \
                                   int cols, int block, int count, int* row_of, float* sums) {                    \
        const int lanes = single_lanes(cols), lane = threadIdx_x % lanes;                                          \
        const int row = (block * NAME##_ROWS + threadIdx_x / 32) * (32 / lanes) + threadIdx_x % 32 / lanes;        \
        *row_of = row;                                                                                             \
        __global const Block_##name* blocks = w + (size_t)row * (cols / NAME##_VALUES);                           \
        for (int t = 0; t < FEW_TOKENS; ++t) {                                                                     \
            sums[t] = 0.0f;                                                                                        \
        }                                                                                                          \
        for (int col = 64 * lane; row < rows && col < cols; col += 64 * lanes) {                                   \
            int q[16];                                                                                             \
            float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                      \
            decode_##name(blocks, col, q, d, m);                                                                  \
            for (int t = 0; t < FEW_TOKENS; ++t) {                                                                 \
                if (t < count) {                                                                                   \
                    __global const float* x_scales = (__global const float*)(tokens[t] + cols);                   \
                    int levels[16], dots[64 / NAME##_SCALE];                                                       \
                    token_levels(tokens[t], 0, false, col, levels);                                                \
                    decoded_dots(q, levels, NAME##_SCALE, dots);                                                   \
                    sums[t] = add_dots(dots, d, m, NAME##_SCALE, SUMMED(NAME), col, x_scales,                      \
                                       x_scales + cols / 32, sums[t]);                                             \
                    if (ADDED(NAME)) {                                                                             \
                        sums[t] = less_minimums(levels, m, x_scales[col / 32], x_scales[col / 32 + 1], sums[t]);   \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        for (int t = 0; t < FEW_TOKENS; ++t) {                                                                     \
            if (t < count) {                                                                                       \
                sums[t] = row_sum(sums[t], lanes);                                                                 \
            }                                                                                                      \
        }                                                                                                          \
    }

// Most times the lanes of a warp that a thread of `packed_product` takes halve to one.
#define HALVINGS 4

// The bits of `n`, less than `count`, a power of two, reversed: the lanes that a warp's shuffles add first come one
// after the other.
inline int reversed(int n, int count) {
    int to = 0;
    for (int bit = 1; bit < count; bit *= 2) {
        to = 2 * to + (n & 1);
        n >>= 1;
    }
    return to;
}

// Defines `packed_product_name_TOKENS`, as `few_product_name` for the first `count` of `tokens`, with `lanes` threads
// to a row, at least 2: each takes the steps of 32 / lanes of a warp's lanes in turn and adds these lanes' sums in the
// order of the warp's shuffles, to the same bits.
#define PACKED_PRODUCT(name, NAME, TOKENS)                                                                         \
    inline void packed_product_##name##_##TOKENS(__global const Block_##name* w, __global const uchar* const* tokens,\
                                                 int rows, int cols, int block, int count, int lanes, int* row_of, \
                                                 float* sums) {                                                    \
        const int lane = threadIdx_x % lanes, each = 32 / lanes;                                                   \
        const int row = block * (blockDim_x / lanes) + threadIdx_x / lanes;                                        \
        *row_of = row;                                                                                             \
        __global const Block_##name* blocks = w + (size_t)row * (cols / NAME##_VALUES);                            \
        /* `kept[k]` waits for the sum of 2^k further lanes. */                                                    \
        float kept[HALVINGS][TOKENS];                                                                              \
        for (int k = 0; k < HALVINGS; ++k) {                                                                       \
            for (int t = 0; t < TOKENS; ++t) {                                                                     \
                kept[k][t] = 0.0f;                                                                                 \
            }                                                                                                      \
        }                                                                                                          \
        for (int n = 0; n < each; ++n) {                                                                           \
            for (int t = 0; t < TOKENS; ++t) {                                                                     \
                sums[t] = 0.0f;                                                                                    \
            }                                                                                                      \
            for (int col = 64 * (lane + reversed(n, each) * lanes); row < rows && col < cols; col += 64 * 32) {    \
                int q[16], dots[64 / NAME##_SCALE];                                                                \
                float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                  \
                if (TOKENS > 1) {                                                                                  \
                    decode_##name(blocks, col, q, d, m);                                                           \
                }                                                                                                  \
                for (int t = 0; t < TOKENS; ++t) {                                                                 \
                    if (t < count) {                                                                               \
                        __global const float* x_scales = (__global const float*)(tokens[t] + cols);                \
                        int levels[16];                                                                            \
                        token_levels(tokens[t], 0, false, col, levels);                                            \
                        if (TOKENS > 1) {                                                                          \
                            decoded_dots(q, levels, NAME##_SCALE, dots);                                           \
                        } else {                                                                                   \
                            DOTS_##NAME(blocks, col, levels, dots, d, m);                                          \
                        }                                                                                          \
                        sums[t] = add_dots(dots, d, m, NAME##_SCALE, SUMMED(NAME), col, x_scales,                  \
                                           x_scales + cols / 32, sums[t]);                                         \
                        if (ADDED(NAME)) {                                                                         \
                            sums[t] = less_minimums(levels, m, x_scales[col / 32], x_scales[col / 32 + 1], sums[t]);\
                        }                                                                                          \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            for (int k = 0; k < HALVINGS; ++k) {                                                                   \
                const bool waits = (n >> k & 1) == 0;                                                              \
                for (int t = 0; t < TOKENS; ++t) {                                                                 \
                    if (waits) {                                                                                   \
                        kept[k][t] = sums[t];                                                                      \
                    } else {                                                                                       \
                        sums[t] += kept[k][t];                                                                     \
                    }                                                                                              \
                }                                                                                                  \
                if (waits) {                                                                                       \
                    break;                                                                                         \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        for (int t = 0; t < TOKENS; ++t) {                                                                         \
            if (t < count) {                                                                                       \
                sums[t] = row_sum(sums[t], lanes);                                                                 \
            }                                                                                                      \
        }                                                                                                          \
    }

// Defines `step_product_name_TOKENS`: the products of a row with each of `tokens`, its `lanes` threads taking one step
// of 64 columns each.
#define STEP_PRODUCT(name, NAME, TOKENS)                                                                           \
    inline void step_product_##name##_##TOKENS(__global const Block_##name* w, __global const uchar* const* tokens,\
                                               int rows, int cols, int block, int lanes, int* row_of,              \
                                               float* sums) {                                                      \
        const int col = 64 * (threadIdx_x % lanes), row = block * (blockDim_x / lanes) + threadIdx_x / lanes;      \
        *row_of = row;                                                                                             \
        __global const Block_##name* blocks = w + (size_t)row * (cols / NAME##_VALUES);                            \
        for (int t = 0; t < TOKENS; ++t) {                                                                         \
            sums[t] = 0.0f;                                                                                        \
        }                                                                                                          \
        if (row < rows && col < cols) {                                                                            \
            int q[16], dots[64 / NAME##_SCALE];                                                                    \
            float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                      \
            if (TOKENS > 1) {                                                                                      \
                decode_##name(blocks, col, q, d, m);                                                               \
            }                                                                                                      \
            for (int t = 0; t < TOKENS; ++t) {                                                                     \
                __global const float* x_scales = (__global const float*)(tokens[t] + cols);                        \
                int levels[16];                                                                                    \
                token_levels(tokens[t], 0, false, col, levels);                                                    \
                if (TOKENS > 1) {                                                                                  \
                    decoded_dots(q, levels, NAME##_SCALE, dots);                                                   \
                } else {                                                                                           \
                    DOTS_##NAME(blocks, col, levels, dots, d, m);                                                  \
                }                                                                                                  \
                sums[t] = add_dots(dots, d, m, NAME##_SCALE, SUMMED(NAME), col, x_scales, x_scales + cols / 32,    \
                                   sums[t]);                                                                       \
                if (ADDED(NAME)) {                                                                                 \
                    sums[t] = less_minimums(levels, m, x_scales[col / 32], x_scales[col / 32 + 1], sums[t]);       \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        for (int t = 0; t < TOKENS; ++t) {                                                                         \
            sums[t] = row_sum(sums[t], lanes);                                                                     \
        }                                                                                                          \
    }

// These types take their dots from their decoded levels.
#define DOTS_Q2_K dots_by_decode_q2_k
#define DOTS_Q3_K dots_by_decode_q3_k
#define DOTS_Q4_K dots_by_decode_q4_k
#define DOTS_Q5_K dots_by_decode_q5_k
#define DOTS_Q6_K dots_by_decode_q6_k
#define DOTS_Q8_0 dots_by_decode_q8_0
#define DOTS_Q8_F32 dots_by_decode_q8_f32
#define DOTS_T4_K dots_by_decode_t4_k
#define DOTS_T5_K dots_by_decode_t5_k
#define DOTS_Q4_0 dots_by_decode_q4_0
#define DOTS_Q4_1 dots_by_decode_q4_1
#define DOTS_Q5_0 dots_by_decode_q5_0
#define DOTS_Q5_1 dots_by_decode_q5_1
#define DOTS_Q2_0 dots_by_decode_q2_0
#define DOTS_S8_K dots_by_decode_s8_k
#define DOTS_S6_K dots_by_decode_s6_k
#define DOTS_S3_K dots_by_decode_s3_k

LEVEL_PRODUCTS(q2_k, Q2_K)
LEVEL_PRODUCTS(q3_k, Q3_K)
LEVEL_PRODUCTS(q4_k, Q4_K)
LEVEL_PRODUCTS(q5_k, Q5_K)
LEVEL_PRODUCTS(q6_k, Q6_K)
LEVEL_PRODUCTS(q8_0, Q8_0)
LEVEL_PRODUCTS(q8_f32, Q8_F32)
LEVEL_PRODUCTS(t4_k, T4_K)
LEVEL_PRODUCTS(t5_k, T5_K)
LEVEL_PRODUCTS(q4_0, Q4_0)
LEVEL_PRODUCTS(q4_1, Q4_1)
LEVEL_PRODUCTS(q5_0, Q5_0)
LEVEL_PRODUCTS(q5_1, Q5_1)
LEVEL_PRODUCTS(q2_0, Q2_0)
LEVEL_PRODUCTS(s8_k, S8_K)
LEVEL_PRODUCTS(s6_k, S6_K)
LEVEL_PRODUCTS(s3_k, S3_K)
