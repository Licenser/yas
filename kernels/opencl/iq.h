// The levels of the IQ types, MXFP4 and IQ4_NL, decoded through ggml's grids, which `grids.h` holds, and their
// single and few-token products, as `levels.h` gives those of the K-quants.

#pragma once

#include "grids.h"
#include "levels.h"

typedef struct {
    ushort d;
    ushort qs[32];
} Block_iq2_xxs;

typedef struct {
    ushort d;
    ushort qs[32];
    uchar scales[8];
} Block_iq2_xs;

typedef struct {
    uchar qs[32];
    uchar qh[16];
    ushort scales[4];
} Block_iq1_m;

typedef struct {
    uchar e;
    uchar qs[16];
} Block_mxfp4;

typedef struct {
    float d;
    uchar scales[8];
    uchar qs[64];
} Block_nvfp4;

typedef struct {
    ushort d;
    uchar qs[16];
} Block_iq4_nl;

typedef struct {
    ushort d;
    ushort scales_h;
    uint scales_l;
    uchar qs[128];
} Block_iq4_xs;

typedef struct {
    ushort d;
    uchar qs[64];
    ushort signs[16];
} Block_iq3_xxs;

typedef struct {
    ushort d;
    uchar qs[32];
    ushort qh[8];
} Block_iq1_s;

typedef struct {
    ushort d;
    uchar qs[64];
    uchar qh[8];
    uchar signs[32];
    uchar scales[4];
} Block_iq3_s;

typedef struct {
    ushort d;
    uchar qs[32];
    uchar signs[32];
    uchar qh[8];
    uchar scales[8];
} Block_iq2_s;

// The four bytes of `grid` negated where their bits of `signs` are set.
inline int signed_bytes(uint grid, uint signs) {
    const uint mask = ((signs * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (int)vsub4(grid ^ mask, mask);
}

// Seven sign bits and their parity as the eighth, so that an even number are set: ggml's `ksigns_iq2xs`.
inline uint with_parity(uint signs) { return signs | (popcount(signs) & 1) << 7; }

// `acc` plus the dot product of the levels `x` with four grid bytes, each negated where `signs` has its bit set.
inline int signed_dot(uint grid, uint signs, int x, int acc) {
    const uint ones = (signs * 0x00204081u) & 0x01010101u;
    return dp4a((int)(grid ^ (ones * 0xFFu)), x, dp4a((int)ones, x, acc));
}

#define IQ2_XXS_VALUES 256
#define IQ2_XXS_SCALE 32
#define IQ2_XXS_MINIMUMS 0
#define IQ2_XXS_ROWS 8
#define IQ2_XXS_DOTS 1
inline void decode_iq2_xxs(__global const Block_iq2_xxs* blocks, int col, int* q, float* d, float* m) {
    __global const Block_iq2_xxs* block = blocks + col / 256;
    const float scale = from_f16(block->d) * 0.25f;
    for (int i = 0; i < 2; ++i) {
        __global const ushort* words = block->qs + 4 * ((col % 256) / 32 + i);
        const uint indices = words[0] | (uint)words[1] << 16, signs = words[2] | (uint)words[3] << 16;
        d[i] = scale * (0.5f + (signs >> 28));
        for (int l = 0; l < 4; ++l) {
            const ulong grid = iq2xxs_grid[(indices >> (8 * l)) & 0xFF];
            const uint sign = with_parity((signs >> (7 * l)) & 127);
            q[8 * i + 2 * l] = signed_bytes((uint)grid, sign & 0xF);
            q[8 * i + 2 * l + 1] = signed_bytes((uint)(grid >> 32), sign >> 4);
        }
    }
}
// TODO: have build.rs write the IQ grids in 4 bits a value: CUDA's IQ1_M takes 23% less for 2 tokens on a 2080 Ti.
inline void dots_iq2_xxs(__global const Block_iq2_xxs* blocks, int col, const int* x, int* dot, float* d, float* m) {
    __global const Block_iq2_xxs* block = blocks + col / 256;
    const float scale = from_f16(block->d) * 0.25f;
    for (int i = 0; i < 2; ++i) {
        __global const ushort* words = block->qs + 4 * ((col % 256) / 32 + i);
        const uint indices = words[0] | (uint)words[1] << 16, signs = words[2] | (uint)words[3] << 16;
        d[i] = scale * (0.5f + (signs >> 28));
        int acc = 0;
        for (int l = 0; l < 4; ++l) {
            const ulong grid = iq2xxs_grid[(indices >> (8 * l)) & 0xFF];
            const uint sign = with_parity((signs >> (7 * l)) & 127);
            acc = signed_dot((uint)grid, sign & 0xF, x[8 * i + 2 * l], acc);
            acc = signed_dot((uint)(grid >> 32), sign >> 4, x[8 * i + 2 * l + 1], acc);
        }
        dot[i] = acc;
    }
}

#define IQ2_XS_VALUES 256
#define IQ2_XS_SCALE 16
#define IQ2_XS_MINIMUMS 0
#define IQ2_XS_ROWS 8
#define IQ2_XS_DOTS 1
inline void iq2_xs_scales(__global const Block_iq2_xs* block, int sub, float* d) {
    const float scale = from_f16(block->d) * 0.25f;
    for (int g = 0; g < 4; ++g) {
        const uchar nibbles = block->scales[sub + g / 2];
        d[g] = scale * (0.5f + (g % 2 ? nibbles >> 4 : nibbles & 0xF));
    }
}
inline void decode_iq2_xs(__global const Block_iq2_xs* blocks, int col, int* q, float* d, float* m) {
    __global const Block_iq2_xs* block = blocks + col / 256;
    const int sub = (col % 256) / 32;
    iq2_xs_scales(block, sub, d);
    for (int i = 0; i < 8; ++i) {
        const ushort word = block->qs[4 * sub + i];
        const ulong grid = iq2xs_grid[word & 511];
        const uint sign = with_parity(word >> 9);
        q[2 * i] = signed_bytes((uint)grid, sign & 0xF);
        q[2 * i + 1] = signed_bytes((uint)(grid >> 32), sign >> 4);
    }
}
inline void dots_iq2_xs(__global const Block_iq2_xs* blocks, int col, const int* x, int* dot, float* d, float* m) {
    __global const Block_iq2_xs* block = blocks + col / 256;
    const int sub = (col % 256) / 32;
    iq2_xs_scales(block, sub, d);
    for (int h = 0; h < 4; ++h) {
        int acc = 0;
        for (int i = 2 * h; i < 2 * h + 2; ++i) {
            const ushort word = block->qs[4 * sub + i];
            const ulong grid = iq2xs_grid[word & 511];
            const uint sign = with_parity(word >> 9);
            acc = signed_dot((uint)grid, sign & 0xF, x[2 * i], acc);
            acc = signed_dot((uint)(grid >> 32), sign >> 4, x[2 * i + 1], acc);
        }
        dot[h] = acc;
    }
}

// Four grid values of -1, 0 or 1 times 8, plus `delta`, as bytes.
inline int eightfold(uint grid, int delta) {
    uint bytes = 0;
    for (int k = 0; k < 4; ++k) {
        const int level = 8 * (char)((grid >> (8 * k)) & 0xFF) + delta;
        bytes |= (uint)(level & 0xFF) << (8 * k);
    }
    return (int)bytes;
}

#define IQ1_M_VALUES 256
#define IQ1_M_SCALE 16
#define IQ1_M_MINIMUMS 0
#define IQ1_M_ROWS 8
#define IQ1_M_DOTS 1
// The parts of an IQ1_M block for the 64 values from `col`: its index bytes, top bits and scale word.
inline float iq1_m_part(__global const Block_iq1_m* blocks, int col, uint2* qs, uint* qh, uint* word) {
    __global const uchar* bytes = (__global const uchar*)(blocks + col / 256);
    const int first = (col % 256) / 32;
    *qs = *(__global const uint2*)(bytes + 4 * first);
    *qh = *(__global const uint*)(bytes + 32 + 2 * first);
    const uint2 sc = *(__global const uint2*)(bytes + 48);
    const uint bits = (sc.x >> 12 & 0x000F) | (sc.x >> 24 & 0x00F0) | (sc.y >> 4 & 0x0F00) | (sc.y >> 16 & 0xF000);
    *word = (first / 2 < 2 ? sc.x : sc.y) >> (16 * ((first / 2) % 2));
    return from_f16((ushort)bits) * 0.125f;
}
inline void decode_iq1_m(__global const Block_iq1_m* blocks, int col, int* q, float* d, float* m) {
    uint2 qs;
    uint qh, word;
    const float scale = iq1_m_part(blocks, col, &qs, &qh, &word);
    for (int i = 0; i < 2; ++i) {
        const int s = word >> (6 * i);
        for (int h = 0; h < 2; ++h) {
            d[2 * i + h] = scale * (2 * ((s >> (3 * h)) & 7) + 1);
        }
        const uint indices = i == 0 ? qs.x : qs.y;
        for (int e = 0; e < 4; ++e) {
            const uint high = qh >> (8 * (2 * i + e / 2));
            const int index = (indices >> (8 * e) & 0xFF) | ((high << (e % 2 ? 4 : 8)) & 0x700);
            const int delta = high & (e % 2 ? 0x80 : 0x08) ? -1 : 1;
            const ulong grid = iq1s_grid[index];
            q[8 * i + 2 * e] = eightfold((uint)grid, delta);
            q[8 * i + 2 * e + 1] = eightfold((uint)(grid >> 32), delta);
        }
    }
}
inline void dots_iq1_m(__global const Block_iq1_m* blocks, int col, const int* x, int* dot, float* d, float* m) {
    uint2 qs;
    uint qh, word;
    const float scale = iq1_m_part(blocks, col, &qs, &qh, &word);
    for (int i = 0; i < 2; ++i) {
        const int s = word >> (6 * i);
        for (int h = 0; h < 2; ++h) {
            d[2 * i + h] = scale * (2 * ((s >> (3 * h)) & 7) + 1);
        }
        const uint indices = i == 0 ? qs.x : qs.y;
        int part[4];
        for (int e = 0; e < 4; ++e) {
            const uint high = qh >> (8 * (2 * i + e / 2));
            const int index = (indices >> (8 * e) & 0xFF) | ((high << (e % 2 ? 4 : 8)) & 0x700);
            const ulong grid = iq1s_grid[index];
            const int low = x[8 * i + 2 * e], upper = x[8 * i + 2 * e + 1];
            const int g = dp4a((int)grid, low, dp4a((int)(grid >> 32), upper, 0));
            const int inputs = dp4a(0x01010101, low, dp4a(0x01010101, upper, 0));
            part[e] = 8 * g + (high & (e % 2 ? 0x80 : 0x08) ? -inputs : inputs);
        }
        dot[2 * i] = part[0] + part[1];
        dot[2 * i + 1] = part[2] + part[3];
    }
}

#define IQ3_XXS_VALUES 256
#define IQ3_XXS_SCALE 32
#define IQ3_XXS_MINIMUMS 0
#define IQ3_XXS_ROWS 8
#define IQ3_XXS_DOTS 1
inline void decode_iq3_xxs(__global const Block_iq3_xxs* blocks, int col, int* q, float* d, float* m) {
    __global const Block_iq3_xxs* block = blocks + col / 256;
    const int first = (col % 256) / 32;
    const float scale = from_f16(block->d) * 0.5f;
    for (int i = 0; i < 2; ++i) {
        __global const ushort* pairs = (__global const ushort*)(block->qs + 8 * (first + i));
        __global const ushort* words = block->signs + 2 * (first + i);
        const uint signs = words[0] | (uint)words[1] << 16;
        d[i] = scale * (0.5f + (signs >> 28));
        for (int l = 0; l < 4; ++l) {
            const uint sign = with_parity((signs >> (7 * l)) & 127);
            q[8 * i + 2 * l] = signed_bytes(iq3xxs_grid[pairs[l] & 0xFF], sign & 0xF);
            q[8 * i + 2 * l + 1] = signed_bytes(iq3xxs_grid[pairs[l] >> 8], sign >> 4);
        }
    }
}
inline void dots_iq3_xxs(__global const Block_iq3_xxs* blocks, int col, const int* x, int* dot, float* d, float* m) {
    __global const Block_iq3_xxs* block = blocks + col / 256;
    const int first = (col % 256) / 32;
    const float scale = from_f16(block->d) * 0.5f;
    for (int i = 0; i < 2; ++i) {
        __global const ushort* pairs = (__global const ushort*)(block->qs + 8 * (first + i));
        __global const ushort* words = block->signs + 2 * (first + i);
        const uint signs = words[0] | (uint)words[1] << 16;
        d[i] = scale * (0.5f + (signs >> 28));
        int acc = 0;
        for (int l = 0; l < 4; ++l) {
            const uint sign = with_parity((signs >> (7 * l)) & 127);
            acc = signed_dot(iq3xxs_grid[pairs[l] & 0xFF], sign & 0xF, x[8 * i + 2 * l], acc);
            acc = signed_dot(iq3xxs_grid[pairs[l] >> 8], sign >> 4, x[8 * i + 2 * l + 1], acc);
        }
        dot[i] = acc;
    }
}

// The levels of eight 4-bit codes, a byte of `codes` holding two: its low nibbles' levels to `low`, its high
// nibbles' to `high`, each in the bytes' order. `l0`, `l4`, `l8` and `l12` hold the codes' levels, four each.
inline void nibble_levels(uint codes, uint l0, uint l4, uint l8, uint l12, int* low, int* high) {
    // A selector nibble's bit 3 takes the byte from the levels of the upper eight codes.
    const uint uppers = 0x32103210u | ((codes & 0x88888888u) >> 1);
    uint pairs[2];
    for (int i = 0; i < 2; ++i) {
        const uint two = codes >> (16 * i);
        pairs[i] = byte_perm(byte_perm(l0, l4, two), byte_perm(l8, l12, two), uppers >> (16 * i));
    }
    *low = (int)byte_perm(pairs[0], pairs[1], 0x6420);
    *high = (int)byte_perm(pairs[0], pairs[1], 0x7531);
}

// The scale of MXFP4's levels, 2^(e - 128), from its E8M0 exponent `e`; subnormal below 2.
inline float e8m0_half(uint e) { return as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23); }

#define MXFP4_VALUES 32
#define MXFP4_SCALE 32
#define MXFP4_MINIMUMS 0
#define MXFP4_ROWS 1
#define MXFP4_DOTS 0
inline void decode_mxfp4(__global const Block_mxfp4* blocks, int col, int* q, float* d, float* m) {
    // Two blocks are 34 bytes, 2-aligned as rows are whole 68 bytes; the nine aligned words from below them
    // end within the row, whose last pair starts 2 past a word.
    __global const uchar* at = (__global const uchar*)(blocks + col / 32);
    const uint misaligned = (uint)((size_t)at & 2);
    __global const uint* words = (__global const uint*)(at - misaligned);
    uint w[9];
    for (int k = 0; k < 9; ++k) {
        w[k] = words[k];
    }
    const uint shift = 8 * misaligned;
    d[0] = e8m0_half((w[0] >> shift) & 0xFF);
    d[1] = e8m0_half((w[4] >> (shift + 8)) & 0xFF);
    // Unrolled, so that the levels stay in registers.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        nibble_levels(funnelshift_rc(w[i], w[i + 1], shift + 8), 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu,
                      &q[i], &q[4 + i]);
        nibble_levels(funnelshift_rc(w[4 + i], w[5 + i], shift + 16), 0x03020100u, 0x0C080604u, 0xFDFEFF00u,
                      0xF4F8FAFCu, &q[8 + i], &q[12 + i]);
    }
}

// Half of the UE4M3 number `x`, which scales doubled levels.
inline float ue4m3_half(uint x) { return x < 8 ? x * 0x1p-10f : as_float((x << 20) + (119u << 23)); }

#define NVFP4_VALUES 128
#define NVFP4_SCALE 16
#define NVFP4_MINIMUMS 0
#define NVFP4_ROWS 1
#define NVFP4_DOTS 0
inline void decode_nvfp4(__global const Block_nvfp4* blocks, int col, int* q, float* d, float* m) {
    __global const Block_nvfp4* block = blocks + col / 128;
    const int side = col % 128 / 64;
    const uint scales = ((__global const uint*)block->scales)[side];
    for (int g = 0; g < 4; ++g) {
        d[g] = ue4m3_half((scales >> (8 * g)) & 0xFF) * block->d;
    }
    __global const uint* codes = (__global const uint*)block->qs + 8 * side;
    // Unrolled, so that the levels stay in registers.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        nibble_levels(codes[i], 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu, &q[i], &q[4 + i]);
        nibble_levels(codes[4 + i], 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu, &q[8 + i], &q[12 + i]);
    }
}

#define IQ4_NL_VALUES 32
#define IQ4_NL_SCALE 32
#define IQ4_NL_MINIMUMS 0
#define IQ4_NL_ROWS 1
#define IQ4_NL_DOTS 0
inline void decode_iq4_nl(__global const Block_iq4_nl* blocks, int col, int* q, float* d, float* m) {
    // Two blocks are 36 bytes and a row holds whole pairs, so the pair is 4-aligned.
    __global const uint* words = (__global const uint*)(blocks + col / 32);
    uint w[9];
    for (int k = 0; k < 9; ++k) {
        w[k] = words[k];
    }
    d[0] = from_f16((ushort)w[0]);
    d[1] = from_f16((ushort)(w[4] >> 16));
    // Unrolled, so that the levels stay in registers.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        nibble_levels(funnelshift_rc(w[i], w[i + 1], 16), IQ4_NL_0, IQ4_NL_4, IQ4_NL_8, IQ4_NL_12, &q[i], &q[4 + i]);
        nibble_levels(w[5 + i], IQ4_NL_0, IQ4_NL_4, IQ4_NL_8, IQ4_NL_12, &q[8 + i], &q[12 + i]);
    }
}

// The scale of the 32 values of sub-block `sub` of an IQ4_XS block, of its two bits in `tops` and nibble in
// `nibbles`.
inline int iq4_xs_scale(uint tops, uint nibbles, int sub) {
    return (int)((nibbles >> (4 * sub) & 0xF) | (tops >> (2 * sub) & 3) << 4) - 32;
}

#define IQ4_XS_VALUES 256
#define IQ4_XS_SCALE 32
#define IQ4_XS_MINIMUMS 0
#define IQ4_XS_ROWS 2
#define IQ4_XS_DOTS 0
inline void decode_iq4_xs(__global const Block_iq4_xs* blocks, int col, int* q, float* d, float* m) {
    // Blocks are 136 bytes, so 8-aligned: the scales and this pair's codes, in loads of 8 bytes.
    __global const uint2* words = (__global const uint2*)(blocks + col / 256);
    const int pair = (col % 256) / 64;
    const uint2 head = words[0];
    uint2 codes[4];
    for (int k = 0; k < 4; ++k) {
        codes[k] = words[1 + 4 * pair + k];
    }
    const float scale = from_f16((ushort)head.x);
    // Unrolled, so that the levels stay in registers.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        d[i] = scale * (float)iq4_xs_scale(head.x >> 16, head.y, 2 * pair + i);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int* to = q + 8 * i + 2 * k;
            const uint2 eight = codes[2 * i + k];
            nibble_levels(eight.x, IQ4_NL_0, IQ4_NL_4, IQ4_NL_8, IQ4_NL_12, &to[0], &to[4]);
            nibble_levels(eight.y, IQ4_NL_0, IQ4_NL_4, IQ4_NL_8, IQ4_NL_12, &to[1], &to[5]);
        }
    }
}

#define IQ1_S_VALUES 256
#define IQ1_S_SCALE 32
#define IQ1_S_MINIMUMS 0
#define IQ1_S_ROWS 8
#define IQ1_S_DOTS 1
inline void decode_iq1_s(__global const Block_iq1_s* blocks, int col, int* q, float* d, float* m) {
    __global const Block_iq1_s* block = blocks + col / 256;
    const int first = (col % 256) / 32;
    const float scale = from_f16(block->d) * 0.125f;
    // The two sub-blocks' index bytes, 2-aligned; the word past them is the block's own.
    uint indices[2];
    aligned_words(block->qs + 4 * first, indices, 2);
    for (int i = 0; i < 2; ++i) {
        const uint qh = block->qh[first + i];
        d[i] = scale * (2 * ((qh >> 12) & 7) + 1);
        const int delta = qh & 0x8000 ? -1 : 1;
        for (int e = 0; e < 4; ++e) {
            const int index = (indices[i] >> (8 * e) & 0xFF) | ((qh >> (3 * e)) & 7) << 8;
            const ulong grid = iq1s_grid[index];
            q[8 * i + 2 * e] = eightfold((uint)grid, delta);
            q[8 * i + 2 * e + 1] = eightfold((uint)(grid >> 32), delta);
        }
    }
}
inline void dots_iq1_s(__global const Block_iq1_s* blocks, int col, const int* x, int* dot, float* d, float* m) {
    __global const Block_iq1_s* block = blocks + col / 256;
    const int first = (col % 256) / 32;
    const float scale = from_f16(block->d) * 0.125f;
    uint indices[2];
    aligned_words(block->qs + 4 * first, indices, 2);
    for (int i = 0; i < 2; ++i) {
        const uint qh = block->qh[first + i];
        d[i] = scale * (2 * ((qh >> 12) & 7) + 1);
        int g = 0, inputs = 0;
        for (int e = 0; e < 4; ++e) {
            const int index = (indices[i] >> (8 * e) & 0xFF) | ((qh >> (3 * e)) & 7) << 8;
            const ulong grid = iq1s_grid[index];
            const int low = x[8 * i + 2 * e], upper = x[8 * i + 2 * e + 1];
            g = dp4a((int)grid, low, dp4a((int)(grid >> 32), upper, g));
            inputs = dp4a(0x01010101, low, dp4a(0x01010101, upper, inputs));
        }
        dot[i] = 8 * g + (qh & 0x8000 ? -inputs : inputs);
    }
}

#define IQ3_S_VALUES 256
#define IQ3_S_SCALE 32
#define IQ3_S_MINIMUMS 0
#define IQ3_S_ROWS 8
#define IQ3_S_DOTS 1
// A block's parts for the 64 values from `col`: 16 grid indices less their top bits, those bits, 32 sign bits
// each in a word per 32 values, and those 32 values' scales.
typedef struct {
    uint qs[4], qh, signs[2];
    float d[2];
} Iq3SPart;
inline Iq3SPart iq3_s_part(__global const Block_iq3_s* blocks, int col) {
    __global const Block_iq3_s* block = blocks + col / 256;
    const int pair = (col % 256) / 64;
    Iq3SPart p;
    // Blocks are 110 bytes, so 2-aligned; the words past the indices and the signs are the block's own.
    aligned_words(block->qs + 16 * pair, p.qs, 4);
    aligned_words(block->signs + 8 * pair, p.signs, 2);
    p.qh = *(__global const ushort*)(block->qh + 2 * pair);
    const int scales = block->scales[pair];
    const float scale = from_f16(block->d);
    for (int i = 0; i < 2; ++i) {
        p.d[i] = scale * (2 * ((scales >> (4 * i)) & 0xF) + 1);
    }
    return p;
}
// Grid index `e` of a part's 16, its top bit from `qh`.
inline uint iq3_s_index(const Iq3SPart* p, int e) {
    return ((p->qs[e / 4] >> (8 * (e % 4))) & 0xFF) | ((p->qh >> e) & 1) << 8;
}
inline void decode_iq3_s(__global const Block_iq3_s* blocks, int col, int* q, float* d, float* m) {
    const Iq3SPart p = iq3_s_part(blocks, col);
    for (int i = 0; i < 2; ++i) {
        d[i] = p.d[i];
        for (int e = 0; e < 8; ++e) {
            q[8 * i + e] = signed_bytes(iq3s_grid[iq3_s_index(&p, 8 * i + e)], (p.signs[i] >> (4 * e)) & 0xF);
        }
    }
}
inline void dots_iq3_s(__global const Block_iq3_s* blocks, int col, const int* x, int* dot, float* d, float* m) {
    const Iq3SPart p = iq3_s_part(blocks, col);
    for (int i = 0; i < 2; ++i) {
        d[i] = p.d[i];
        int acc = 0;
        for (int e = 0; e < 8; ++e) {
            const uint signs = (p.signs[i] >> (4 * e)) & 0xF;
            acc = signed_dot(iq3s_grid[iq3_s_index(&p, 8 * i + e)], signs, x[8 * i + e], acc);
        }
        dot[i] = acc;
    }
}

#define IQ2_S_VALUES 256
#define IQ2_S_SCALE 16
#define IQ2_S_MINIMUMS 0
#define IQ2_S_ROWS 8
#define IQ2_S_DOTS 1
// Grid entry `i` of the 32 values of sub-block `sub` and its sign byte, with the sub-block's scales in `d`.
inline ulong iq2_s_grid(__global const Block_iq2_s* block, int sub, int i, uint* sign) {
    __global const ushort* indices = (__global const ushort*)(block->qs + 4 * sub);
    __global const ushort* signs = (__global const ushort*)(block->signs + 4 * sub);
    const uint high = *(__global const ushort*)(block->qh + sub);
    const uint index = ((indices[i / 2] >> (8 * (i % 2))) & 0xFF) | ((high >> (2 * i)) & 3) << 8;
    *sign = (signs[i / 2] >> (8 * (i % 2))) & 0xFF;
    return iq2s_grid[index];
}
inline void iq2_s_scales(__global const Block_iq2_s* block, int sub, float* d) {
    const uint nibbles = *(__global const ushort*)(block->scales + sub);
    const float scale = from_f16(block->d) * 0.25f;
    for (int g = 0; g < 4; ++g) {
        d[g] = scale * (0.5f + ((nibbles >> (4 * g)) & 0xF));
    }
}
inline void decode_iq2_s(__global const Block_iq2_s* blocks, int col, int* q, float* d, float* m) {
    __global const Block_iq2_s* block = blocks + col / 256;
    const int sub = (col % 256) / 32;
    iq2_s_scales(block, sub, d);
    for (int i = 0; i < 8; ++i) {
        uint sign;
        const ulong grid = iq2_s_grid(block, sub, i, &sign);
        q[2 * i] = signed_bytes((uint)grid, sign & 0xF);
        q[2 * i + 1] = signed_bytes((uint)(grid >> 32), sign >> 4);
    }
}
inline void dots_iq2_s(__global const Block_iq2_s* blocks, int col, const int* x, int* dot, float* d, float* m) {
    __global const Block_iq2_s* block = blocks + col / 256;
    const int sub = (col % 256) / 32;
    iq2_s_scales(block, sub, d);
    for (int h = 0; h < 4; ++h) {
        int acc = 0;
        for (int i = 2 * h; i < 2 * h + 2; ++i) {
            uint sign;
            const ulong grid = iq2_s_grid(block, sub, i, &sign);
            acc = signed_dot((uint)grid, sign & 0xF, x[2 * i], acc);
            acc = signed_dot((uint)(grid >> 32), sign >> 4, x[2 * i + 1], acc);
        }
        dot[h] = acc;
    }
}

typedef struct {
    ushort d;
    uchar scales[4];
    ushort qs[32];
} Block_s2_e8p;

#define S2_E8P_VALUES 256
#define S2_E8P_SCALE 32
#define S2_E8P_MINIMUMS 0
#define S2_E8P_ROWS 1
#define S2_E8P_DOTS 0
inline void decode_s2_e8p(__global const Block_s2_e8p* blocks, int col, int* q, float* d, float* m) {
    __global const Block_s2_e8p* block = blocks + col / 256;
    const int quarter = (col % 256) / 64;
    d[0] = d[1] = quarter_scale(block->d, block->scales, quarter, 1.0f / 255.0f);
    for (int e = 0; e < 8; ++e) {
        const uint code = block->qs[8 * quarter + e];
        const ulong grid = e8p_grid[code & 0xFF];
        q[2 * e] = signed_bytes((uint)grid, code >> 8 & 0xF);
        q[2 * e + 1] = signed_bytes((uint)(grid >> 32), code >> 12);
    }
}
// TODO: have build.rs write the grid in 4 bits a value: up to 0.08 ms a pass less for 1 to 4 tokens on a 2080 Ti.
inline void dots_s2_e8p(__global const Block_s2_e8p* blocks, int col, const int* x, int* dots, float* d, float* m) {
    __global const Block_s2_e8p* block = blocks + col / 256;
    const int quarter = (col % 256) / 64;
    d[0] = d[1] = quarter_scale(block->d, block->scales, quarter, 1.0f / 255.0f);
    dots[0] = dots[1] = 0;
    for (int e = 0; e < 8; ++e) {
        const uint code = block->qs[8 * quarter + e];
        const ulong grid = e8p_grid[code & 0xFF];
        dots[e / 4] = signed_dot((uint)grid, code >> 8 & 0xF, x[2 * e], dots[e / 4]);
        dots[e / 4] = signed_dot((uint)(grid >> 32), code >> 12, x[2 * e + 1], dots[e / 4]);
    }
}

// The types whose single-token steps take the dot products straight from their grids.
#define DOTS_IQ2_XXS dots_iq2_xxs
#define DOTS_IQ2_XS dots_iq2_xs
#define DOTS_IQ1_M dots_iq1_m
#define DOTS_IQ3_XXS dots_iq3_xxs
#define DOTS_IQ1_S dots_iq1_s
#define DOTS_IQ3_S dots_iq3_s
#define DOTS_IQ2_S dots_iq2_s
#define DOTS_S2_E8P dots_s2_e8p
// TODO: time MXFP4 and S3_K with each word in the sums as it comes on an Intel card: CUDA's stay within 1.3% on an A40.
#define DOTS_MXFP4 dots_by_decode_mxfp4
#define DOTS_NVFP4 dots_by_decode_nvfp4
#define DOTS_IQ4_NL dots_by_decode_iq4_nl
#define DOTS_IQ4_XS dots_by_decode_iq4_xs

LEVEL_PRODUCTS(iq2_xxs, IQ2_XXS)
LEVEL_PRODUCTS(iq2_xs, IQ2_XS)
LEVEL_PRODUCTS(iq1_m, IQ1_M)
LEVEL_PRODUCTS(mxfp4, MXFP4)
LEVEL_PRODUCTS(nvfp4, NVFP4)
LEVEL_PRODUCTS(s2_e8p, S2_E8P)
LEVEL_PRODUCTS(iq3_xxs, IQ3_XXS)
LEVEL_PRODUCTS(iq1_s, IQ1_S)
LEVEL_PRODUCTS(iq3_s, IQ3_S)
LEVEL_PRODUCTS(iq2_s, IQ2_S)
LEVEL_PRODUCTS(iq4_nl, IQ4_NL)
LEVEL_PRODUCTS(iq4_xs, IQ4_XS)
