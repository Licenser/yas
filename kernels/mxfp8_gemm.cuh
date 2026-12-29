// Products in 8-bit floats on tensor cores that scale: of matrices and tokens whose values are those of E4M3, 32 columns
// of a row times a power of two of their own, the least that keeps the largest within 448.
//
// The rows' form and the lanes that give their scales derive from Aether's `moe_mxfp8.cu` and `mxfp8_scale.cuh`, which are
// Basalt's files, under the MIT licences in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#pragma once

#include "fp8_gemm.cuh"

// The columns that a word of four scales holds, a byte for 32, the first in the low one: 127 above the power's exponent.
constexpr int SCALED_BY_WORD = 128;

// The words of a row of `cols` columns.
__device__ __forceinline__ int scale_words(int cols) { return (cols + SCALED_BY_WORD - 1) / SCALED_BY_WORD; }

// Block (row) of whole warps: the `cols` values of `row`, a multiple of 32, as those of E4M3 nearest them into row
// `blockIdx.x` of `codes`, and the powers of two they are times into that of `scales`.
template <Architecture Arch, typename Row>
__device__ __forceinline__ void row_to_mxfp8(uint8_t* codes, uint32_t* scales, const Row& row, int cols) {
    const int lane = threadIdx.x % 32;
    uint8_t* to = codes + static_cast<size_t>(blockIdx.x) * cols;
    uint32_t* words = scales + static_cast<size_t>(blockIdx.x) * scale_words(cols);
    // The lanes of a warp go on together, also past the last column.
    for (int from = threadIdx.x / 32 * 32 * FP8_RUN; from < cols; from += blockDim.x * FP8_RUN) {
        const int at = from + lane * FP8_RUN;
        float v[FP8_RUN] = {}, most = 0x1p-110f;
        if (at < cols) {
            row.run(at, v);
        }
#pragma unroll
        for (int i = 0; i < FP8_RUN; ++i) {
            most = fmaxf(most, fabsf(v[i]));
        }
        // Four lanes hold 32 columns.
        most = fmaxf(most, __shfl_xor_sync(~0u, most, 1));
        most = fmaxf(most, __shfl_xor_sync(~0u, most, 2));
        const float scale = pow2_ceil(most / FP8_MAX);
        if (at < cols) {
            put_fp8_run<Arch>(to + at, v, pow2_inverse(scale));
        }
        uint32_t word = __float_as_uint(scale) >> 23 << (lane / 4 % 4 * 8);
        word |= __shfl_xor_sync(~0u, word, 4);
        word |= __shfl_xor_sync(~0u, word, 8);
        if (lane % 16 == 0 && at < cols) {
            words[at / SCALED_BY_WORD] = word;
        }
    }
}

// Block (row) of whole warps: the codes and scales of the `cols` columns of `blocks`, a multiple of 128, as they are into
// row `blockIdx.x` of `codes` and of `scales`.
__device__ __forceinline__ void mxfp8_apart(uint8_t* codes, uint32_t* scales, const BlockMxfp8* blocks, int cols) {
    uint8_t* to = codes + static_cast<size_t>(blockIdx.x) * cols;
    uint32_t* words = scales + static_cast<size_t>(blockIdx.x) * scale_words(cols);
    for (int at = threadIdx.x * 8; at < cols; at += blockDim.x * 8) {
        const BlockMxfp8& block = blocks[at / 128];
        // A block starts at a multiple of 4 bytes.
        const uint32_t* from = reinterpret_cast<const uint32_t*>(block.codes + at % 128);
        *reinterpret_cast<uint2*>(to + at) = make_uint2(from[0], from[1]);
        if (at % 128 == 0) {
            words[at / 128] = *reinterpret_cast<const uint32_t*>(block.scales);
        }
    }
}

// The products of a fragment of 32 columns in E4M3, two in the place of an f16, with the scales of the tokens' rows and
// the matrices': a step takes 64 columns, so a word serves two.
template <typename Arch>
struct Mxfp8Columns {
    const uint32_t* row_scales;
    const uint32_t* token_scales;
    // The words of a row.
    int words;
    // Of each four lanes a pair gives the scales of two rows of every other 16 tokens, and one of every fourth 8 rows.
    const uint32_t* of_tokens[2];
    const uint32_t* of_rows[2];
    uint32_t tokens[2], rows[2], next_tokens[2], next_rows[2];

    __device__ __forceinline__ void fetch(int word) {
        if (word < words) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                next_tokens[k] = of_tokens[k][word];
                next_rows[k] = of_rows[k][word];
            }
        }
    }

    __device__ __forceinline__ void begin(const GemmTile& tile, const auto& row_at) {
        const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int token = min(tile.wm + (2 * k + t / 2) * 16 + g + t % 2 * 8, tile.count - 1);
            const int row = row_at(tile.first_row, tile.wn + (4 * k + t) * 8 + g);
            of_tokens[k] = token_scales + static_cast<size_t>(tile.first_token + token) * words;
            of_rows[k] = row_scales + static_cast<size_t>(row) * words;
        }
        fetch(0);
    }

    __device__ __forceinline__ void step(int step) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            tokens[k] = step % 2 == 0 ? next_tokens[k] : tokens[k] >> 16;
            rows[k] = step % 2 == 0 ? next_rows[k] : rows[k] >> 16;
        }
        if (step % 2 == 0) {
            fetch(step / 2 + 1);
        }
    }

    __device__ __forceinline__ void add(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int slice,
                                        int mt, int nt) const {
        Arch::mma_mxfp8(c, a, b0, b1, tokens[mt / 2], slice, mt % 2, rows[nt / 4], slice, nt % 4);
    }
};

// As FP8_GEMM, with a word of scales for each 128 columns of a row.
#define MXFP8_GEMM(Arch)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        half_to_fp8(uint8_t* codes, uint32_t* scales, const __half* from, int cols) {                            \
        row_to_mxfp8<Arch>(codes, scales, HalfRow{from + static_cast<size_t>(blockIdx.x) * cols}, cols);         \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        mxfp8_to_fp8(uint8_t* codes, uint32_t* scales, const BlockMxfp8* from, int cols) {                       \
        mxfp8_apart(codes, scales, from + static_cast<size_t>(blockIdx.x) * (cols / 128), cols);                 \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(128, 2)                                                         \
        fp8_gemm(const uint8_t* w, const uint32_t* w_scales, const uint8_t* x, const uint32_t* x_scales,         \
                 HalfOuts of, int all, int cols, int tokens) {                                                   \
        const Mxfp8Columns<Arch> columns{w_scales, x_scales, scale_words(cols)};                                 \
        half_gemm_block<Arch, Mxfp8Columns<Arch>>(reinterpret_cast<const __half*>(w),                            \
                                                  reinterpret_cast<const __half*>(x), of, all, cols / 2, tokens, \
                                                  Unscaled{}, Unscaled{}, columns);                              \
    }
