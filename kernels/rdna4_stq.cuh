// Sums of matrices in STQ and EXL3 in 8-bit floats by RDNA 4's WMMA, in the place of `stq_fp8_sums`.

#pragma once

#include "rdna3_stq.cuh"
#include "rdna4.cuh"
#include "stq_fp8.cuh"

// The scales of the tokens that a lane gives as columns, 16 apart: one for 32 columns, which the products of each tile are
// times.
template <typename Scales, int SIXTEENS>
struct ColumnScales;

template <typename Arch, int SIXTEENS>
struct ColumnScales<StqBlockScales<Arch>, SIXTEENS> {
    const uint16_t* from[SIXTEENS];
    uint32_t next[SIXTEENS], now[SIXTEENS];
    HIP_DEVICE ColumnScales(const StqBlockScales<Arch>& of, const StqPiece& piece, int cols) {
#pragma unroll
        for (int j = 0; j < SIXTEENS; ++j) {
            const int token = piece.first + min(16 * j + static_cast<int>(threadIdx.x % 16), piece.count - 1);
            from[j] = reinterpret_cast<const uint16_t*>(of.scales + static_cast<size_t>(token) * ((cols + 127) / 128));
        }
    }
    // Both scales of the chunk from column `col` on.
    HIP_DEVICE void fetch(int col) {
#pragma unroll
        for (int j = 0; j < SIXTEENS; ++j) {
            next[j] = load<uint16_t>(from[j] + col / STQ_CHUNK);
        }
    }
    HIP_DEVICE void take() {
#pragma unroll
        for (int j = 0; j < SIXTEENS; ++j) {
            now[j] = next[j];
        }
    }
    HIP_DEVICE Floats8 add(Floats8 sums, Words2 a, Words2 b, int k, int j) const {
        const Floats8 none = 0.0f, products = wmma_fp8(a, b, none);
        const float scale = power_of(now[j] >> (8 * k) & 0xFFu);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sums[e] = fmaf(products[e], scale, sums[e]);
        }
        return sums;
    }
};

// Wave (32 rows, part of the columns, piece): each half of it takes 8 of a tile's 16 columns, so that a lane decodes the
// windows of one fragment's lane, whose two rows it shares with the lane that gives the other.
template <WholeRows Arch, typename Tiles, int EIGHTS, typename Scales>
__device__ __forceinline__ void stq_fp8_sums(const StqPiece& piece, const uint8_t* x, Scales scales, float* out,
                                             int rows, int cols, int parts, size_t stride, bool ahead,
                                             uint4* chunk) {
    constexpr int SIXTEENS = (EIGHTS + 1) / 2;
    const int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, part = unit % parts, two_rows = unit / parts;
    const int lane = threadIdx.x % 32, half = lane / 16, g = lane % 8;
    const bool lower = lane & 8;
    const typename Tiles::Lane at(4 * g + (lower ? 1 : 0) + 2 * half, piece.words);
    const typename Tiles::Codebook codebook(piece);
    const int count = piece.count, quads = 2 * piece.words, stride_cols = parts * STQ_CHUNK;
    const uint8_t* tokens[SIXTEENS];
#pragma unroll
    for (int j = 0; j < SIXTEENS; ++j) {
        tokens[j] = x + static_cast<size_t>(piece.first + min(16 * j + lane % 16, count - 1)) * cols + 16 * half;
    }
    const int across = cols / STQ_CHUNK;
    const uint4* tiles = piece.tiles + Tiles::start(two_rows, part, quads, across);
    ColumnScales<Scales, SIXTEENS> of_columns(scales, piece, cols);
    // A chunk's tiles, and of each 32 columns of the tokens the 16 that the lane's half takes.
    Words4 next_tiles[Tiles::FETCHED], next_tokens[SIXTEENS][2];
    const auto fetch = [&](int col) {
#pragma unroll
        for (int k = 0; k < Tiles::FETCHED; ++k) {
            if (lane + 32 * k < quads) {
                next_tiles[k] = load<Words4>(tiles + Tiles::place(lane + 32 * k, quads, across));
            }
        }
#pragma unroll
        for (int j = 0; j < SIXTEENS; ++j) {
            next_tokens[j][0] = load<Words4>(tokens[j] + col);
            next_tokens[j][1] = load<Words4>(tokens[j] + col + 32);
        }
        of_columns.fetch(col);
    };
    Floats8 acc[2][SIXTEENS] = {};
    fetch(part * STQ_CHUNK);
#pragma unroll 1
    for (int col = part * STQ_CHUNK; col < cols; col += stride_cols) {
        // The wave has read the chunk before.
        __syncwarp();
#pragma unroll
        for (int k = 0; k < Tiles::FETCHED; ++k) {
            if (lane + 32 * k < quads) {
                stage(chunk + lane + 32 * k, next_tiles[k]);
            }
        }
        __syncwarp();
        Words4 b[SIXTEENS][2];
#pragma unroll
        for (int j = 0; j < SIXTEENS; ++j) {
            b[j][0] = next_tokens[j][0], b[j][1] = next_tokens[j][1];
        }
        of_columns.take();
        tiles += parts * Tiles::step(quads);
        if (col + stride_cols < cols) {
            fetch(col + stride_cols);
        }
        int passed = 0;
#pragma unroll
        for (int two = 0; two < STQ_CHUNK / STQ_SIDE; ++two) {
#pragma unroll
            for (int second = 0; second < 2; ++second) {
                const int h = Tiles::BY_ROWS ? two / 2 : second, s = Tiles::BY_ROWS ? 2 * (two % 2) + second : two;
                const uint32_t* tile = reinterpret_cast<const uint32_t*>(chunk) + anew(passed);
                uint32_t codes[4];
                Tiles::weights(tile, at, codebook, STQ_FP8_SCALE,
                               [&](int j, __half2 pair) { codes[j] = Arch::E4m3::codes(pair); });
                // The fragment's four codes of row g and of row g + 8, one of which goes for the other lane's.
                const uint32_t first = codes[0] | codes[1] << 16, second_row = codes[2] | codes[3] << 16;
                const uint32_t got = __shfl_xor_sync(0xffffffffu, lower ? first : second_row, 8);
                const Words2 a = lower ? Words2{got, second_row} : Words2{first, got};
#pragma unroll
                for (int j = 0; j < SIXTEENS; ++j) {
                    // Tokens alternate the two tiles of 32 columns, four codes each.
                    const Words4& its = b[j][s / 2];
                    acc[h][j] = of_columns.add(acc[h][j], a, Words2{its[s % 2], its[2 + s % 2]}, s / 2, j);
                }
                passed += piece.words;
            }
        }
    }
    float* to = out + part * stride + two_rows * STQ_ROWS + 8 * half;
#pragma unroll
    for (int j = 0; j < SIXTEENS; ++j) {
        const int token = 16 * j + lane % 16;
        if (token < count) {
            constexpr float scale = 1.0f / STQ_FP8_SCALE;
            float* its = to + static_cast<size_t>(piece.first + token) * rows;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    its[16 * h + e] = acc[h][j][e] * scale;
                }
            }
        }
    }
}
