// Products of matrices in STQ in 8-bit floats on the tensor cores: weights and prepared tokens each take the nearest value
// of E4M3, the weights times 2^15 and a token's row, or 32 columns of it, times a power of two of its own.
//
// Matrices decoded to MXFP8 before their products derive from Aether's `stq_prompt_mxfp8.cu`, which is Basalt's file,
// under the MIT licences in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#pragma once

#include "levels.cuh"
#include "stq.cuh"

// What the weights that f16 multiplies are times for E4M3, which holds the largest, 31, and rounds only the least coarser
// than the others.
constexpr float STQ_FP8_SCALE = 8.0f;

// The scales of tokens rounded by `row_to_fp8`, one a row, which the sums are times in the end.
template <typename Arch>
struct StqRowScales {
    using Scale = float;
    const float* scales;
    __device__ __forceinline__ void begin(const StqPiece&, int) {}
    __device__ __forceinline__ void fetch(int) {}
    __device__ __forceinline__ void take() {}
    // Adds the products of 32 columns, the chunk's `k`th, with the tokens from 8 `e` on.
    __device__ __forceinline__ void add(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int, int) const {
        Arch::mma_fp8(c, a, b0, b1);
    }
    __device__ __forceinline__ float of_token(int token) const { return scales[token]; }
};

// The scales of tokens rounded by `row_to_mxfp8`, one for 32 columns, which the tensor cores take: of each four lanes one
// holds those of every fourth 8 tokens.
template <typename Arch>
struct StqBlockScales {
    using Scale = uint32_t;
    static constexpr int COLUMNS = 32;
    const uint32_t* scales;
    const unsigned short* own;
    uint32_t next, now;
    __device__ __forceinline__ void begin(const StqPiece& piece, int cols) {
        const int lane = threadIdx.x % 32, token = piece.first + min(lane % 4 * 8 + lane / 4, piece.count - 1);
        own = reinterpret_cast<const unsigned short*>(scales + static_cast<size_t>(token) * ((cols + 127) / 128));
    }
    // Both scales of the chunk from column `col` on.
    __device__ __forceinline__ void fetch(int col) { next = own[col / (2 * COLUMNS)]; }
    __device__ __forceinline__ void take() { now = next; }
    __device__ __forceinline__ void add(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int k,
                                        int e) const {
        // The weights are times 2^0.
        Arch::mma_mxfp8(c, a, b0, b1, 0x7f7f7f7fu, k, 0, now, k, e);
    }
    __device__ __forceinline__ float of_token(int) const { return 1.0f; }
};

// A lane's fragments of four tiles from `tile` on, two of 16 rows and 32 columns and what it holds of both columns'
// tiles in each: values 2 `s` those of row g and 2 `s` + 1 those of row g + 8, in the order that stq_put gives tokens'.
template <Architecture Arch, typename Tiles>
__device__ __forceinline__ void stq_fp8_fragments(uint32_t (&a)[2][4], const uint32_t* tile, int words,
                                                  const typename Tiles::Lane& at,
                                                  const typename Tiles::Codebook& codebook) {
#pragma unroll
    for (int two = 0; two < 2; ++two) {
#pragma unroll
        for (int second = 0; second < 2; ++second) {
            uint32_t codes[4];
            Tiles::weights(tile, at, codebook, STQ_FP8_SCALE,
                           [&](int j, __half2 pair) { codes[j] = Arch::E4m3::codes(pair); });
            // Row g's columns 2 t and 2 t + 8, then those of row g + 8.
            const int fragment = Tiles::BY_ROWS ? two : second, s = Tiles::BY_ROWS ? second : two;
            a[fragment][2 * s] = codes[0] | codes[1] << 16;
            a[fragment][2 * s + 1] = codes[2] | codes[3] << 16;
            tile += words;
        }
    }
}

// Which 16 rows of a chunk fragment `fragment` of its four tiles `four` is of, and which 32 columns.
template <typename Tiles>
__device__ __forceinline__ int stq_fragment_rows(int four, int fragment) {
    return Tiles::BY_ROWS ? four : fragment;
}
template <typename Tiles>
__device__ __forceinline__ int stq_fragment_columns(int four, int fragment) {
    return Tiles::BY_ROWS ? fragment : four;
}

// As stq_sums with `Sums` in f32, for the codes `x` of tokens prepared as stq_put lays them, times `scales`: 32 columns of
// a lane's fragments are those that it holds of two tiles in f16.
template <Architecture Arch, typename Tiles, int EIGHTS, typename Scales>
__device__ __forceinline__ void stq_fp8_sums(const StqPiece& piece, const uint8_t* x, Scales scales, float* out,
                                             int rows, int cols, int parts, size_t stride, bool ahead,
                                             uint4* chunk) {
    static_assert(EIGHTS <= 4, "a lane of four for each 8 tokens' scales");
    const int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, part = unit % parts, two_rows = unit / parts;
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const typename Tiles::Lane at(lane, piece.words);
    const typename Tiles::Codebook codebook(piece);
    const int count = piece.count, quads = 2 * piece.words, stride_cols = parts * STQ_CHUNK;
    __builtin_assume(__isGlobal(piece.tiles));
    const uint8_t* tokens[EIGHTS];
#pragma unroll
    for (int e = 0; e < EIGHTS; ++e) {
        tokens[e] = x + static_cast<size_t>(piece.first + min(8 * e + g, count - 1)) * cols + 8 * t;
    }
    const int across = cols / STQ_CHUNK;
    const uint4* tiles = piece.tiles + Tiles::start(two_rows, part, quads, across);
    float acc[2][EIGHTS][4] = {};
    StqFetched<Tiles, EIGHTS, uint2> next;
    if constexpr (SIZED<0, 0, 1> == 0) {
        Arch::start_dependents();
    }
    next.fetch_tiles(tiles, quads, across, lane);
    if (ahead && SIZED<1, 0> != 0) {
        Tiles::template prefetch<Arch>(tiles, quads, across, parts, cols - part * STQ_CHUNK, stride_cols, lane);
    }
    Arch::wait_for_previous();
    next.fetch_tokens(tokens, part * STQ_CHUNK);
    scales.begin(piece, cols);
    scales.fetch(part * STQ_CHUNK);
#pragma unroll 1
    for (int col = part * STQ_CHUNK; col < cols; col += stride_cols) {
        // The warp has read the chunk before.
        __syncwarp();
#pragma unroll
        for (int k = 0; k < Tiles::FETCHED; ++k) {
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
        tiles += parts * Tiles::step(quads);
        scales.take();
        if (col + stride_cols < cols) {
            scales.fetch(col + stride_cols);
            next.fetch(tiles, quads, across, tokens, col + stride_cols, lane);
        }
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(chunk);
#pragma unroll
        for (int four = 0; four < 2; ++four) {
            uint32_t a[2][4];
            stq_fp8_fragments<Arch, Tiles>(a, tile, piece.words, at, codebook);
            tile += 4 * piece.words;
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int h = stq_fragment_rows<Tiles>(four, f), k = stq_fragment_columns<Tiles>(four, f);
#pragma unroll
                for (int e = 0; e < EIGHTS; ++e) {
                    scales.add(acc[h][e], a[f], b[e][k].x, b[e][k].y, k, e);
                }
            }
        }
    }
    if constexpr (SIZED<0, 0, 1> != 0) {
        Arch::start_dependents();
    }
    float* to = out + part * stride + two_rows * STQ_ROWS + g;
#pragma unroll
    for (int e = 0; e < EIGHTS; ++e) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int token = 8 * e + 2 * t + i;
            if (token < count) {
                const float scale = scales.of_token(piece.first + token) * (1.0f / STQ_FP8_SCALE);
                float* its = to + static_cast<size_t>(piece.first + token) * rows;
                its[0] = acc[0][e][i] * scale;
                its[8] = acc[0][e][2 + i] * scale;
                its[16] = acc[1][e][i] * scale;
                its[24] = acc[1][e][2 + i] * scale;
            }
        }
    }
}

// The power of two of the decoded weights, 127 above its exponent: their sums are those of the weights that f16
// multiplies.
constexpr uint8_t STQ_MXFP8_SCALE = 127 - 3;

// Chunk `unit` of the piece's matrix, a warp's 32 rows of 64 columns, as MXFP8 into the `blocks` of the matrix, of `cols`
// columns: each 32 in the order that stq_put gives tokens'.
template <Architecture Arch, typename Tiles>
__device__ __forceinline__ void stq_decode(const StqPiece& piece, BlockMxfp8* blocks, int unit, int cols,
                                           uint4* chunk) {
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, quads = 2 * piece.words;
    const int chunks = cols / STQ_CHUNK, first_row = unit / chunks * STQ_ROWS, col = unit % chunks * STQ_CHUNK;
    const typename Tiles::Lane at(lane, piece.words);
    const typename Tiles::Codebook codebook(piece);
    // Chunks lie one after another through all rows where their tiles do column by column.
    const int before = Tiles::BY_ROWS ? unit / chunks : 0;
    const uint4* tiles = piece.tiles + Tiles::start(before, unit - before * chunks, quads, chunks);
#pragma unroll
    for (int k = 0; k < Tiles::FETCHED; ++k) {
        if (lane + 32 * k < quads) {
            chunk[lane + 32 * k] = tiles[Tiles::place(lane + 32 * k, quads, chunks)];
        }
    }
    __syncwarp();
    const uint32_t* tile = reinterpret_cast<const uint32_t*>(chunk);
#pragma unroll
    for (int four = 0; four < 2; ++four) {
        uint32_t a[2][4];
        stq_fp8_fragments<Arch, Tiles>(a, tile, piece.words, at, codebook);
        tile += 4 * piece.words;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int run = col % 128 / 32 + stq_fragment_columns<Tiles>(four, i / 2);
            const int row = first_row + 16 * stq_fragment_rows<Tiles>(four, i / 2) + 8 * (i % 2) + g;
            BlockMxfp8& block = blocks[static_cast<size_t>(row) * (cols / 128) + col / 128];
            // Codes start at a multiple of 4 bytes.
            uint32_t* to = reinterpret_cast<uint32_t*>(block.codes + 32 * run + 8 * t);
            to[0] = a[i / 2][i % 2];
            to[1] = a[i / 2][2 + i % 2];
            if (t == 0) {
                block.scales[run] = STQ_MXFP8_SCALE;
            }
        }
    }
}

// Block (8 chunks, piece): the matrix in `Format` of each of `pieces`, of `rows` rows of `cols` columns, into `out`
// after the one before.
#define STQ_TO_MXFP8(Arch, Format, name)                                                                               \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
        name(const StqPiece* pieces, BlockMxfp8* out, int rows, int cols) {                                            \
        __shared__ uint4 chunks[8][Format::QUADS];                                                                     \
        const StqPiece piece = pieces[blockIdx.y];                                                                     \
        const int warp = threadIdx.x / 32, unit = blockIdx.x * 8 + warp;                                               \
        BlockMxfp8* blocks = out + static_cast<size_t>(blockIdx.y) * rows * (cols / 128);                              \
        Format::with_tiles(piece.words, [&]<typename Tiles>(Tiles*) {                                                  \
            stq_decode<Arch, Tiles>(piece, blocks, unit, cols, chunks[warp]);                                          \
        });                                                                                                            \
    }

// As STQ_SUMS, for tokens rounded by `half_to_fp8`, whose scales are `Scales`.
// TODO: time 64 tokens a piece, whose codes take the registers of 32 in f16, on an Ada card.
#define STQ_FP8_SUMS(Arch, Format, name, EIGHTS, BLOCKS, Scales)                                                       \
    extern "C" __global__ void __launch_bounds__(32, STQ_BLOCKS<BLOCKS>)                                               \
        name(const StqPiece* pieces, const uint8_t* x, const Scales::Scale* scales, float* out, int rows, int cols,    \
             int parts, size_t stride, int ahead) {                                                                    \
        __shared__ uint4 chunk[Format::QUADS];                                                                         \
        const StqPiece piece = pieces[blockIdx.y];                                                                     \
        const Scales of{scales};                                                                                       \
        Format::with_tiles(piece.words, [&]<typename Tiles>(Tiles*) {                                                  \
            stq_fp8_sums<Arch, Tiles, EIGHTS>(piece, x, of, out, rows, cols, parts, stride, ahead != 0, chunk);        \
        });                                                                                                            \
    }
