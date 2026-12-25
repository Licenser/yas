// The packed picked kernels of types whose blocks align to 2 or 4 bytes, with their words loaded 16 bytes at a time.

#pragma once

#include "matrix.cuh"

// The first `needed` of the `WORDS` words from the 4-aligned `at` on, in the aligned 16 bytes that these lie in.
template <int WORDS>
__device__ __forceinline__ void load_words(const void* at, uint32_t* w, int needed = WORDS) {
    constexpr int QUADS = (WORDS + 6) / 4;
    const uint32_t past = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at) >> 2) & 3;
    const uint4* quads = reinterpret_cast<const uint4*>(static_cast<const uint32_t*>(at) - past);
    const int last = static_cast<int>(past + needed - 1) / 4;
    uint32_t loaded[4 * QUADS];
#pragma unroll
    for (int k = 0; k < QUADS; ++k) {
        const uint4 quad = quads[4 * k > WORDS - 2 ? min(k, last) : k];
        loaded[4 * k] = quad.x;
        loaded[4 * k + 1] = quad.y;
        loaded[4 * k + 2] = quad.z;
        loaded[4 * k + 3] = quad.w;
    }
    // Moved down by two words and by one, as the bits of `past` tell.
    uint32_t halfway[WORDS + 1];
#pragma unroll
    for (int k = 0; k < WORDS + 1; ++k) {
        halfway[k] = (past & 2) ? loaded[min(k + 2, 4 * QUADS - 1)] : loaded[k];
    }
#pragma unroll
    for (int k = 0; k < WORDS; ++k) {
        w[k] = (past & 1) ? halfway[k + 1] : halfway[k];
    }
}

// As `load_around` by `load_words`; `CLOSING` for bytes that may end their allocation.
template <int N, bool CLOSING>
__device__ __forceinline__ void load_words_around(const uint8_t* at, uint32_t* w) {
    const uint32_t misaligned = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at) & 2);
    load_words<N + 1>(at - misaligned, w, CLOSING ? N + misaligned / 2 : N + 1);
    w[N + 1] = misaligned * 8;
}

struct Q6KQuads : Q6KLevels {
    __device__ static void load(const Block* blocks, int col, Words& w) {
        const Block& block = blocks[col / 256];
        const int part = (col % 256) / 64, half = part / 2, nibble = part % 2;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(block.scales + 8 * half + 4 * nibble);
        w[0] = __half_as_ushort(block.d);
        w[1] = scales[0];
        w[2] = scales[1];
        load_words_around<16, false>(block.ql + 64 * half, w + 3);
        load_words_around<8, false>(block.qh + 32 * half, w + 21);
    }
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&m)[4]) {
        Words w;
        load(blocks, col, w);
        unpack(w, col, q, d, m);
    }
};

template <>
constexpr int PACKED_BLOCKS<Q6KQuads> = 1;

struct S8KQuads : S8KLevels {
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        const Block& block = blocks[col / 256];
        const int quarter = (col % 256) / 64;
        d[0] = d[1] = quarter_scale(block, quarter, 1.0f / 255.0f);
        uint32_t around[18], words[16];
        load_words_around<16, true>(reinterpret_cast<const uint8_t*>(block.qs) + 64 * quarter, around);
        shift_words(around, words);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            q[k] = static_cast<int>(words[k]);
        }
    }
};
template <>
constexpr int PACKED_BLOCKS<S8KQuads> = 1;

struct Iq4NlQuads : Iq4NlLevels {
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        Words w;
        load_words<9>(blocks + col / 32, w);
        unpack(w, col, q, d, m);
    }
};

// TODO: load Q3_K so too, 18% sooner on a 2080 Ti, S2_E8P, S3_K and MXFP4, up to 4%, and rows of a warp, Q6_K 10%.
#define PICKED_QUADS(name, Quads)                                                                                \
    extern "C" __global__ void __launch_bounds__(PACKED_THREADS, PACKED_BLOCKS<Quads>)                           \
        int8_picked_quads_##name##_8(const Quads::Block* const* table, const unsigned* picks, const uint8_t* x,  \
                                     float* out, int rows, int cols, int x_stride, int per_row, int count,       \
                                     int span, int lanes) {                                                      \
        picked_products<Quads>(table, picks, x, out, rows, cols, x_stride, per_row, count, span, lanes);         \
    }

PICKED_QUADS(q6_k, Q6KQuads)
PICKED_QUADS(s8_k, S8KQuads)
PICKED_QUADS(iq4_nl, Iq4NlQuads)
