// Products of matrices in STQ and EXL3 with tokens by WMMA, by the lanes and codebooks of `stq.cuh` and `exl3.cuh`.

#pragma once

#include "rdna3_tiles.cuh"
#include "stq.cuh"

// What a lane fetches of a chunk: its part of the `Tiles`, and all 64 columns of a token for each 16 of them.
template <typename Tiles, int SIXTEENS>
struct StqComing {
    Words4 tiles[Tiles::FETCHED];
    Words4 tokens[SIXTEENS][STQ_CHUNK / 8];

    HIP_DEVICE void fetch(const uint4* from, int quads, int across, const __half* const (&rows)[SIXTEENS], int col,
                          int lane) {
#pragma unroll
        for (int k = 0; k < Tiles::FETCHED; ++k) {
            if (lane + 32 * k < quads) {
                tiles[k] = load<Words4>(from + Tiles::place(lane + 32 * k, quads, across));
            }
        }
#pragma unroll
        for (int j = 0; j < SIXTEENS; ++j) {
#pragma unroll
            for (int i = 0; i < STQ_CHUNK / 8; ++i) {
                tokens[j][i] = load<Words4>(rows[j] + col + 8 * i);
            }
        }
    }

    // The token's columns 16 * s on, whose pairs `stq_put` left as two tiles' fragments take them.
    HIP_DEVICE Halves16 columns(int j, int s) const {
        Words8 pairs;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            pairs[p] = tokens[j][s / 2 * 4 + p % 4][s % 2 * 2 + p / 4];
        }
        return (Halves16)pairs;
    }
};

// RDNA's kernels sum in f32 alone.
#undef STQ_HALF_SUMS
#define STQ_HALF_SUMS(...)

// `stq_sums`, in f32 whatever `Sums` takes, with whole weights: a lane decodes the four windows of a fragment's lane, and
// the four lanes that give the same two rows trade them.
// TODO: time a lane a row with `v_dot2_f32_f16` for a single token, of whose 16 columns WMMA leaves 15 unused.
// TODO: time sums in f16, which RDNA has a WMMA for too.
template <WholeRows Arch, typename Tiles, typename Sums, int EIGHTS, bool IN_HALVES>
__device__ __forceinline__ bool stq_sums(const StqPiece& piece, const __half* x, float* out, int rows, int cols,
                                         int parts, size_t stride, bool ahead, uint4* chunk) {
    constexpr int SIXTEENS = (EIGHTS + 1) / 2, ODD = RDNA_4 ? 8 : 1;
    const int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, part = unit % parts, two_rows = unit / parts;
    const int lane = threadIdx.x % 32, half = lane / 16;
    // The fragment's lane whose windows this one decodes: rows g and g + 8 go to the lanes that give them for operand A.
    const int g = register_of(lane % 16);
    const typename Tiles::Lane at(4 * g + half_with(lane % 16) + 2 * half, piece.words);
    const typename Tiles::Codebook codebook(piece);
    const int count = piece.count, quads = 2 * piece.words, stride_cols = parts * STQ_CHUNK;
    const __half* tokens[SIXTEENS];
#pragma unroll
    for (int j = 0; j < SIXTEENS; ++j) {
        tokens[j] = x + static_cast<size_t>(piece.first + min(16 * j + lane % 16, count - 1)) * cols;
    }
    const int across = cols / STQ_CHUNK;
    const uint4* tiles = piece.tiles + Tiles::start(two_rows, part, quads, across);
    Floats8 acc[2][SIXTEENS] = {};
    StqComing<Tiles, SIXTEENS> next;
    next.fetch(tiles, quads, across, tokens, part * STQ_CHUNK, lane);
#pragma unroll 1
    for (int col = part * STQ_CHUNK; col < cols; col += stride_cols) {
        // The wave has read the chunk before.
        __syncwarp();
#pragma unroll
        for (int k = 0; k < Tiles::FETCHED; ++k) {
            if (lane + 32 * k < quads) {
                stage(chunk + lane + 32 * k, next.tiles[k]);
            }
        }
        __syncwarp();
        Halves16 b[SIXTEENS][STQ_CHUNK / STQ_SIDE];
#pragma unroll
        for (int j = 0; j < SIXTEENS; ++j) {
#pragma unroll
            for (int s = 0; s < STQ_CHUNK / STQ_SIDE; ++s) {
                b[j][s] = next.columns(j, s);
            }
        }
        tiles += parts * Tiles::step(quads);
        if (col + stride_cols < cols) {
            next.fetch(tiles, quads, across, tokens, col + stride_cols, lane);
        }
        int passed = 0;
#pragma unroll
        for (int two = 0; two < STQ_CHUNK / STQ_SIDE; ++two) {
#pragma unroll
            for (int second = 0; second < 2; ++second) {
                const int h = Tiles::BY_ROWS ? two / 2 : second, s = Tiles::BY_ROWS ? 2 * (two % 2) + second : two;
                // They come as columns 2t and 2t + 8 of row g, then of row g + 8; the lanes trade columns 2t of both rows first.
                const auto place = [](int j) { return j / 2 + 2 * (j % 2); };
                const uint32_t* tile = reinterpret_cast<const uint32_t*>(chunk) + anew(passed);
                uint32_t pairs[4];
                Tiles::weights(tile, at, codebook, 1.0f, [&](int j, __half2 pair) { pairs[place(j)] = stq_bits(pair); });
                turn_four<ODD, 16>(pairs);
                const Halves16 a = joined_halves(Words4{pairs[0], pairs[1], pairs[2], pairs[3]});
#pragma unroll
                for (int j = 0; j < SIXTEENS; ++j) {
                    acc[h][j] = wmma(a, b[j][s], acc[h][j]);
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
            float* its = to + static_cast<size_t>(piece.first + token) * rows;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    its[16 * h + e] = acc[h][j][e];
                }
            }
        }
    }
    return true;
}

// A piece's sums, whose weights are whole for every count of tokens.
template <WholeRows Arch, typename Format, int EIGHTS>
__device__ __forceinline__ void stq_piece_in_f32(const StqPiece& piece, const __half* x, float* out, int rows, int cols,
                                                 int parts, size_t stride, bool ahead, uint4* chunk) {
    stq_piece<Arch, Format, StqSums<Arch>, EIGHTS>(piece, x, out, rows, cols, parts, stride, ahead, chunk);
}
