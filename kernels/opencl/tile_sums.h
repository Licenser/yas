// The sums of the products of matrices in tiles with tokens. What tells one format's tiles from another's is defined
// before: `CHUNK_WORDS`, the most that eight tiles take; `CHUNK_START`, which 16 bytes of a matrix a chunk's begin with,
// and `CHUNK_PLACE`, which from there on its `k`-th are; `CHUNK_TILE`, which of its tiles is that of row `h` and column
// `s`; `TILE_WINDOWS`, which finds a lane's windows in a tile, and `TILE_WEIGHTS`, which decodes those of row g or g + 8.

#pragma once

#include "tiles.h"

// Work-group (32 rows, part of the columns, piece): the sums of the rows' stored weights with up to 8 of the piece's
// tokens, from its `eight` on, over every `parts`-th chunk of columns, a part's `stride` floats after another's.
inline void stq_sums(const StqPiece* piece, uint eight, __global const ushort* x, __global float* out, int rows,
                     int cols, int parts, ulong stride, __local uint* chunk) {
    const int part = blockIdx_x % parts, two_rows = blockIdx_x / parts, lane = threadIdx_x, g = lane / 4, t = lane % 4;
    const int words = piece->words, count = min(piece->count - eight, 8u);
    const size_t first = (size_t)piece->first + eight;
    __global const uint4* tiles = (__global const uint4*)piece->tiles;
    TILE_WINDOWS(lane, words)
    // Of rows g, g + 8, g + 16 and g + 24.
    float sums[4][8] = {{0.0f}};
    for (int col = part * STQ_CHUNK; col < cols; col += parts * STQ_CHUNK) {
        // The 16 bytes of a chunk's tiles, as many as a tile has halves of words.
        const int quads = 2 * words;
        __global const uint4* from = tiles + CHUNK_START(two_rows, col / STQ_CHUNK, cols / STQ_CHUNK, quads);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = lane; k < quads; k += 32) {
            vstore4(from[CHUNK_PLACE(k, cols / STQ_CHUNK, quads)], k, chunk);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 0; s < STQ_CHUNK / 16; ++s) {
            // Each token's inputs of columns 2 t, 2 t + 1, 2 t + 8 and 2 t + 9 of the tile.
            float4 inputs[8];
            for (int token = 0; token < 8; ++token) {
                __global const half* row = (__global const half*)(x + (first + min(token, count - 1)) * cols);
                inputs[token] = vload_half4(0, row + col + s / 2 * 32 + 8 * t + s % 2 * 4);
            }
            for (int h = 0; h < 2; ++h) {
                __local const uint* tile = chunk + CHUNK_TILE(h, s) * words;
                for (int r = 0; r < 2; ++r) {
                    TILE_WEIGHTS(weights, piece, tile, r)
                    for (int token = 0; token < 8; ++token) {
                        sums[2 * h + r][token] += dot(weights, inputs[token]);
                    }
                }
            }
        }
    }
    __global float* to = out + part * stride + two_rows * STQ_ROWS + g;
    for (int token = 0; token < 8; ++token) {
        for (int r = 0; r < 4; ++r) {
            float sum = sums[r][token];
            sum += shfl_xor_f(sum, 1);
            sum += shfl_xor_f(sum, 2);
            if (token / 2 == t && token < count) {
                to[(first + token) * rows + 8 * r] = sum;
            }
        }
    }
}

// The sums of pieces of up to 32 tokens, whatever their rates, eight at a time. `ahead` is read by the CUDA kernels.
#define PIECE_SUMS(name)                                                                                               \
    KERNEL_HOLDING void name(__global const StqPiece* pieces, __global const ushort* x, __global float* out, int rows, \
                             int cols, int parts, ulong stride, int ahead) {                                           \
        __local uint chunk[CHUNK_WORDS];                                                                               \
        const StqPiece piece = pieces[blockIdx_y];                                                                     \
        for (uint eight = 0; eight < piece.count; eight += 8) {                                                        \
            stq_sums(&piece, eight, x, out, rows, cols, parts, stride, chunk);                                         \
        }                                                                                                              \
    }

// The sums of the picks that have a matrix.
#define PICKED_SUMS(name)                                                                                             \
    KERNEL_HOLDING void name(__global const StqPiece* table, __global const uint* ids, __global const ushort* x,      \
                                   __global float* out, int rows, int cols, int parts, ulong stride, int count,       \
                                   int span, int ahead) {                                                             \
        __local uint chunk[CHUNK_WORDS];                                                                              \
        const StqPiece piece = stq_picked(table, ids, blockIdx_y, count, span);                                       \
        if (piece.count > 0) {                                                                                        \
            stq_sums(&piece, 0, x, out, rows, cols, parts, stride, chunk);                                            \
        }                                                                                                             \
    }
