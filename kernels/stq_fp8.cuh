// Products of matrices in STQ in 8-bit floats on the tensor cores: weights and prepared tokens each take the nearest value
// of E4M3, the weights times 2^15 and a token's row times its own power of two.

#pragma once

#include "stq.cuh"

// What the weights are times for E4M3, which holds the largest, 31, and rounds only the least coarser than the others.
constexpr float STQ_FP8_SCALE = 32768.0f;

// As stq_sums with `Sums` in f32, for the codes `x` of tokens prepared as stq_put lays them, whose rows are times
// `scales`: 32 columns of a lane's fragments are those that it holds of two tiles in f16.
template <Architecture Arch, int EIGHTS, int SPANS>
__device__ __forceinline__ void stq_fp8_sums(const StqPiece& piece, const uint8_t* x, const float* scales, float* out,
                                             int rows, int cols, int parts, size_t stride, bool ahead,
                                             uint4 (&chunk)[64]) {
    const int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, part = unit % parts, two_rows = unit / parts;
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const StqLane<SPANS> at(lane, piece.words);
    const StqCodebook codebook(piece);
    const int count = piece.count, quads = 2 * piece.words, stride_cols = parts * STQ_CHUNK;
    __builtin_assume(__isGlobal(piece.tiles));
    const uint8_t* tokens[EIGHTS];
#pragma unroll
    for (int e = 0; e < EIGHTS; ++e) {
        tokens[e] = x + static_cast<size_t>(piece.first + min(8 * e + g, count - 1)) * cols + 8 * t;
    }
    const uint4* tiles = piece.tiles + (static_cast<size_t>(two_rows) * (cols / STQ_CHUNK) + part) * quads;
    float acc[2][EIGHTS][4] = {};
    StqFetched<EIGHTS, uint2> next;
    Arch::start_dependents();
    if (ahead) {
        stq_prefetch<Arch>(tiles, quads, static_cast<size_t>(parts) * quads, cols - part * STQ_CHUNK, stride_cols,
                           lane);
    }
    Arch::wait_for_previous();
    next.fetch(tiles, quads, tokens, part * STQ_CHUNK, lane);
#pragma unroll 1
    for (int col = part * STQ_CHUNK; col < cols; col += stride_cols) {
        // The warp has read the chunk before.
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (lane + 32 * k < quads) {
                chunk[lane + 32 * k] = next.tiles[k];
            }
        }
        __syncwarp();
        uint2 b[EIGHTS][2];
#pragma unroll
        for (int e = 0; e < EIGHTS; ++e) {
            b[e][0] = next.tokens[e][0];
            b[e][1] = next.tokens[e][1];
        }
        tiles += parts * quads;
        if (col + stride_cols < cols) {
            next.fetch(tiles, quads, tokens, col + stride_cols, lane);
        }
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(chunk);
#pragma unroll
        for (int k = 0; k < STQ_CHUNK / (2 * STQ_SIDE); ++k) {
            // Of each 16 rows, the fragments of both of the 32 columns' tiles.
            uint32_t a[2][4];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t codes[4];
#pragma unroll
                    for (int p = 0; p < SPANS; ++p) {
                        const uint64_t words = static_cast<uint64_t>(tile[at.high[p]]) << 32 | tile[at.low[p]];
                        const uint32_t span = static_cast<uint32_t>(words >> at.down[p]);
#pragma unroll
                        for (int j = 4 * p / SPANS; j < 4 * (p + 1) / SPANS; ++j) {
                            const __half2 weights = codebook.stored(at.window(span, j));
                            codes[j] = Arch::E4m3::codes(__hmul2(weights, __float2half2_rn(STQ_FP8_SCALE)));
                        }
                    }
                    // Row g's columns 2 t and 2 t + 8, then those of row g + 8.
                    a[h][2 * s] = codes[0] | codes[1] << 16;
                    a[h][2 * s + 1] = codes[2] | codes[3] << 16;
                    tile += piece.words;
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int e = 0; e < EIGHTS; ++e) {
                    Arch::mma_fp8(acc[h][e], a[h], b[e][k].x, b[e][k].y);
                }
            }
        }
    }
    float* to = out + part * stride + two_rows * STQ_ROWS + g;
#pragma unroll
    for (int e = 0; e < EIGHTS; ++e) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int token = 8 * e + 2 * t + i;
            if (token < count) {
                // The sums as those of the weights times 4,096.
                const float scale = scales[piece.first + token] * (4096.0f / STQ_FP8_SCALE);
                float* its = to + static_cast<size_t>(piece.first + token) * rows;
                its[0] = acc[0][e][i] * scale;
                its[8] = acc[0][e][2 + i] * scale;
                its[16] = acc[1][e][i] * scale;
                its[24] = acc[1][e][2 + i] * scale;
            }
        }
    }
}

// As STQ_SUMS, for tokens rounded by `half_to_fp8`.
// TODO: time 64 tokens a piece, whose codes take the registers of 32 in f16, on an Ada card.
#define STQ_FP8_SUMS(Arch, name, EIGHTS, BLOCKS)                                                                       \
    extern "C" __global__ void __launch_bounds__(32, BLOCKS)                                                           \
        name(const StqPiece* pieces, const uint8_t* x, const float* scales, float* out, int rows, int cols, int parts, \
             size_t stride, int ahead) {                                                                               \
        __shared__ uint4 chunk[64];                                                                                    \
        const StqPiece piece = pieces[blockIdx.y];                                                                     \
        if (piece.words <= STQ_NARROW) {                                                                               \
            stq_fp8_sums<Arch, EIGHTS, 1>(piece, x, scales, out, rows, cols, parts, stride, ahead != 0, chunk);        \
        } else {                                                                                                       \
            stq_fp8_sums<Arch, EIGHTS, 2>(piece, x, scales, out, rows, cols, parts, stride, ahead != 0, chunk);        \
        }                                                                                                              \
    }
