// Products of experts' matrices in MXFP8 and MXFP4, their weights as they are, with tokens rounded by `row_to_mxfp8`:
// each expert with the tokens that picked it, many experts a launch.
//
// The tiles, the stages in shared memory and the lanes that give the weights' scales derive from Aether's
// `moe_mxfp8.cu`, which is Basalt's file, under the MIT licences in `third_party/aether/LICENSE` and
// `third_party/basalt/LICENSE`.

#pragma once

#include "mxfp8_gemm.cuh"

// Rows of a matrix and columns of a stage that a block of `mxfp8_experts` takes, and its threads.
constexpr int EXPERT_ROWS = 128, EXPERT_COLS = 128, EXPERT_THREADS = 256;

// 128 columns of a row of MXFP8, a block, in shared memory: its bytes, those of the 16-byte pieces that hold them wherever
// a row starts, a multiple of 4, and the tokens of a tile.
struct Mxfp8Weights {
    static constexpr int BYTES = 132, ROOM = 144, TOKENS = 128;
    // The word of a lane, `t` of its four, that holds scales.
    __device__ __forceinline__ static uint32_t scales(const uint8_t* block, int) {
        return *reinterpret_cast<const uint32_t*>(block);
    }
    // The lane's fragments of the 32 columns `k`.
    __device__ __forceinline__ static uint2 codes(const uint8_t* block, int k, int t) {
        const uint32_t* words = reinterpret_cast<const uint32_t*>(block + 4 + 32 * k);
        return make_uint2(words[t], words[4 + t]);
    }
    template <typename Arch>
    __device__ __forceinline__ static void add(float (&c)[4], const uint32_t (&a)[4], uint2 b, uint32_t tokens, int pair,
                                               uint32_t scales, int k) {
        Arch::mma_mxfp8(c, a, b.x, b.y, tokens, k, pair, scales, k, 0);
    }
};

// As Mxfp8Weights, four blocks of MXFP4: each a scale and 16 bytes, values `j` and `j + 16` in byte `j`'s nibbles.
struct Mxfp4Weights {
    static constexpr int BLOCK = 17, BYTES = 4 * BLOCK, ROOM = 80, TOKENS = 96;
    // Each lane holds the scale of one block.
    __device__ __forceinline__ static uint32_t scales(const uint8_t* blocks, int t) { return blocks[t * BLOCK]; }
    __device__ __forceinline__ static uint2 codes(const uint8_t* blocks, int k, int t) {
        const int at = k * BLOCK + 1, off = at % 4;
        const uint32_t* words = reinterpret_cast<const uint32_t*>(blocks + at - off + 4 * t);
        const uint32_t two = off == 0 ? words[0] : __funnelshift_r(words[0], words[1], 8 * off);
        // The tensor cores take a code from the middle four bits of its byte.
        return make_uint2((two & 0x0f0f0f0fu) << 2, two >> 2 & 0x3c3c3c3cu);
    }
    template <typename Arch>
    __device__ __forceinline__ static void add(float (&c)[4], const uint32_t (&a)[4], uint2 b, uint32_t tokens, int pair,
                                               uint32_t scales, int k) {
        Arch::mma_mxfp4(c, a, b.x, b.y, tokens, k, pair, scales, 0, k);
    }
};

// The offset of 16-byte piece `q` of row `r` in a tile of 128 bytes a row, swapped by rows to spread banks.
__device__ __forceinline__ int swizzled_128(int r, int q) { return r * EXPERT_COLS + (q ^ (r % 8)) * 16; }

// The tokens of the tiles of experts that few picked, whose blocks leave room for others: the host's `INT8_NARROW`.
constexpr int NARROW_TOKENS = 32;

// Block (128 rows, tile) of 256 threads, the shared memory two stages of 128 columns: the products of the matrix `w` with
// `count` tokens from `first` on into their rows of `out`; token `i` reads row `listed[i]` of `x` and `scales`, or row
// `i` without a list.
// TODO: activate the products in their launch, as `int8_grouped_*_squared` do and Aether's kernel for SwiGLU too.
// TODO: walk an expert's tiles of tokens by one tile of its rows, as Aether does for MXFP4, so that the L2 holds those.
template <Architecture Arch, typename Weights, int TOKENS = Weights::TOKENS>
__device__ __forceinline__ void mxfp8_experts(const uint8_t* w, int first, int count, const uint8_t* x,
                                              const unsigned* listed, float* out, int rows, int cols,
                                              const uint32_t* scales) {
    constexpr int STAGES = 2, FRAGMENTS = TOKENS / 2 / 16, PIECES = Weights::ROOM / 16;
    constexpr int TOKEN_BYTES = TOKENS * EXPERT_COLS, STAGE = TOKEN_BYTES + EXPERT_ROWS * Weights::ROOM;
    constexpr int TOKEN_COPIES = TOKENS * 8 / EXPERT_THREADS;
    constexpr int ROW_COPIES = (EXPERT_ROWS * PIECES + EXPERT_THREADS - 1) / EXPERT_THREADS;
    extern __shared__ __align__(16) uint8_t stages[];
    const int first_row = blockIdx.x * EXPERT_ROWS, steps = cols / EXPERT_COLS;
    const auto token_at = [&](int i) {
        const int at = first + min(i, count - 1);
        return static_cast<size_t>(listed ? listed[at] : at);
    };
    // Past the last row a block takes rows from the first on.
    const auto row_from = [&](int r) {
        return w + static_cast<size_t>(first_row + r < rows ? first_row + r : r % rows) * steps * Weights::BYTES;
    };
    const uint8_t* tokens_from[TOKEN_COPIES];
    const uint8_t* rows_from[ROW_COPIES];
#pragma unroll
    for (int j = 0; j < TOKEN_COPIES; ++j) {
        const int i = threadIdx.x + j * EXPERT_THREADS;
        tokens_from[j] = x + token_at(i / 8) * cols + i % 8 * 16;
    }
#pragma unroll
    for (int j = 0; j < ROW_COPIES; ++j) {
        rows_from[j] = row_from((threadIdx.x + j * EXPERT_THREADS) / PIECES % EXPERT_ROWS);
    }
    const auto stage = [&](int step) {
        uint8_t* to = stages + step % STAGES * STAGE;
#pragma unroll
        for (int j = 0; j < TOKEN_COPIES; ++j) {
            const int i = threadIdx.x + j * EXPERT_THREADS;
            Arch::copy_16(to + swizzled_128(i / 8, i % 8), tokens_from[j] + step * EXPERT_COLS, i / 8 < count ? 16 : 0);
        }
#pragma unroll
        for (int j = 0; j < ROW_COPIES; ++j) {
            const int i = threadIdx.x + j * EXPERT_THREADS;
            if (i < EXPERT_ROWS * PIECES) {
                // Of the last piece only the row's bytes, as the matrix may end with them.
                const uint8_t* from = rows_from[j] + step * Weights::BYTES;
                const int start = static_cast<int>(reinterpret_cast<uintptr_t>(from) % 16), piece = i % PIECES * 16;
                const int bytes = min(16, start + Weights::BYTES - piece);
                Arch::copy_16(to + TOKEN_BYTES + i * 16, from - start + piece, bytes);
            }
        }
        Arch::copies_grouped();
    };
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    // Two warps' tokens by four warps' rows.
    const int wm = warp / 4 * (TOKENS / 2), wn = warp % 4 * 32;
    const int live = min(FRAGMENTS, (count - wm + 15) / 16);
    // Of each four lanes a pair holds the scales of two rows of every other 16 tokens.
    const uint32_t* of_tokens[2];
    uint32_t next[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        of_tokens[k] = scales + token_at(wm + (2 * k + t / 2) * 16 + g + t % 2 * 8) * steps;
        next[k] = of_tokens[k][0];
    }
    // Where the lane's four rows start within their pieces.
    int starts[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        starts[nt] = static_cast<int>(reinterpret_cast<uintptr_t>(row_from(wn + nt * 8 + g)) % 16);
    }
    float acc[FRAGMENTS][4][4] = {};
    stage(0);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        // This step's tiles have landed, and no warp still reads those before, whose place the next take.
        Arch::template copies_pending<0>();
        __syncthreads();
        const uint32_t now[2] = {next[0], next[1]};
        if (step + 1 < steps) {
            stage(step + 1);
            next[0] = of_tokens[0][step + 1];
            next[1] = of_tokens[1][step + 1];
        }
        if (live <= 0) {
            continue;
        }
        const uint8_t* xs = stages + step % STAGES * STAGE;
        const uint8_t* blocks[4];
        uint32_t of_rows[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int start = (starts[nt] + step * Weights::BYTES) % 16;
            blocks[nt] = xs + TOKEN_BYTES + (wn + nt * 8 + g) * Weights::ROOM + start;
            of_rows[nt] = Weights::scales(blocks[nt], t);
        }
#pragma unroll
        for (int k = 0; k < EXPERT_COLS / 32; ++k) {
            uint2 b[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                b[nt] = Weights::codes(blocks[nt], k, t);
            }
#pragma unroll
            for (int mt = 0; mt < FRAGMENTS; ++mt) {
                if (mt < live) {
                    uint32_t a[4];
                    Arch::ldmatrix_x4(a, xs + swizzled_128(wm + mt * 16 + lane % 16, 2 * k + lane / 16));
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        Weights::template add<Arch>(acc[mt][nt], a, b[nt], now[mt / 2], mt % 2, of_rows[nt], k);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < FRAGMENTS; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int token = wm + mt * 16 + 8 * h + g;
            if (token < count) {
                float* to = out + static_cast<size_t>(first + token) * rows;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = first_row + wn + i / 2 * 8 + 2 * t + i % 2;
                    if (row < rows) {
                        to[row] = acc[mt][i / 2][2 * h + i % 2];
                    }
                }
            }
        }
    }
}

// The grouped kernels of matrices in MXFP8 and in MXFP4, whose tiles are those of INT8_PRODUCTS.
#define MXFP8_EXPERTS(Arch)                                                                                        \
    extern "C" __global__ void __launch_bounds__(EXPERT_THREADS, 1)                                                \
        fp8_grouped_mxfp8(const uint8_t* const* matrices, const int* tiles, const uint8_t* x,                      \
                          const unsigned* x_rows, float* out, int rows, int cols, const uint32_t* scales) {        \
        const int* tile = tiles + 3 * blockIdx.y;                                                                  \
        mxfp8_experts<Arch, Mxfp8Weights>(matrices[tile[0]], tile[1], tile[2], x, x_rows, out, rows, cols,         \
                                          scales);                                                                 \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(EXPERT_THREADS, 2)                                                \
        fp8_grouped_mxfp4(const uint8_t* const* matrices, const int* tiles, const uint8_t* x,                      \
                          const unsigned* x_rows, float* out, int rows, int cols, const uint32_t* scales) {        \
        const int* tile = tiles + 3 * blockIdx.y;                                                                  \
        mxfp8_experts<Arch, Mxfp4Weights>(matrices[tile[0]], tile[1], tile[2], x, x_rows, out, rows, cols,         \
                                          scales);                                                                 \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(EXPERT_THREADS, 2)                                                \
        fp8_grouped_mxfp8_narrow(const uint8_t* const* matrices, const int* tiles, const uint8_t* x,               \
                                 const unsigned* x_rows, float* out, int rows, int cols, const uint32_t* scales) { \
        const int* tile = tiles + 3 * blockIdx.y;                                                                  \
        mxfp8_experts<Arch, Mxfp8Weights, NARROW_TOKENS>(matrices[tile[0]], tile[1], tile[2], x, x_rows, out,      \
                                                         rows, cols, scales);                                      \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(EXPERT_THREADS, 3)                                                \
        fp8_grouped_mxfp4_narrow(const uint8_t* const* matrices, const int* tiles, const uint8_t* x,               \
                                 const unsigned* x_rows, float* out, int rows, int cols, const uint32_t* scales) { \
        const int* tile = tiles + 3 * blockIdx.y;                                                                  \
        mxfp8_experts<Arch, Mxfp4Weights, NARROW_TOKENS>(matrices[tile[0]], tile[1], tile[2], x, x_rows, out,      \
                                                         rows, cols, scales);                                      \
    }
