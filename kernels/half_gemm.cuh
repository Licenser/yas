// Products of f16 rows and tokens on the tensor cores, whose sums a kernel writes out or goes on with.

#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

#include "architecture.cuh"

// Offset in halves of chunk `c` of row `r` in a 32-column tile, swapped by pairs of rows to spread banks.
__device__ __forceinline__ int swizzled_32(int r, int c) {
    return r * 32 + ((c ^ (r % 8 / 2)) * 8);
}

// What a block of `half_gemm_sums` multiplies: `count` tokens from `first_token` on, the rows that `row_at(first_row, r)`
// names, of which a warp takes 64 tokens from its `wm` on and 64 rows from its `wn` on, in `steps` steps of columns.
struct GemmTile {
    int first_row, first_token, count, wm, wn, steps;
};

// Columns whose values are all that a product takes: what `half_gemm_sums` asks of its `Columns` beside `add`.
struct BareColumns {
    // Before the first step, and before the products of each.
    __device__ __forceinline__ void begin(const GemmTile&, const auto&) {}
    __device__ __forceinline__ void step(int) {}
};

// The products of a fragment of 16 columns in f16.
template <Architecture Arch>
struct HalfColumns : BareColumns {
    // Adds those of slice `slice` of a step, the warp's 16 tokens `mt` and 8 rows `nt`.
    __device__ __forceinline__ void add(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int, int,
                                        int) const {
        Arch::mma_f16(c, a, b0, b1);
    }
};

// TODO: split a launch's columns among the multiprocessors its tiles leave idle: few tiles take their columns' time.
// Block (128 rows, 128 tokens) of 4 warps, 64 x 64 each, two blocks a multiprocessor: products of the f16 rows `w`
// with the tokens' f16 rows in `x`, 32 columns a step, the steps' tiles copied ahead through a ring in shared memory.
// `row_at(first_row, r)` names the row of `w` that is row `r` of the block, and `put(sums, first_row, first_token, count)`
// takes each lane's sums: `sums[mt][nt][2 * h + k]` of 16 tokens' steps `mt`, 8 rows' steps `nt`, half `h` and row `k`.
// `Columns` multiplies the fragments, which may hold other values in the place of f16.
template <Architecture Arch, typename Columns = HalfColumns<Arch>>
__device__ __forceinline__ void half_gemm_sums(const __half* w, const __half* x, int rows, int cols, int tokens,
                                               const auto& row_at, const auto& put, Columns columns = {}) {
    // Stages of the ring of tiles in shared memory, halves in each tile, and chunks of it each thread copies.
    constexpr int GEMM_STAGES = Arch::STAGES, TILE = 128 * 32, COPIES = 128 * 4 / 128;
    // Tiles of tokens the blocks walk the rows' tiles with at once, so L2 keeps the tiles they share.
    constexpr int GEMM_GROUP = 8;
    extern __shared__ __align__(16) __half tiles[];
    const int row_tiles = (rows + 127) / 128, token_tiles = (tokens + 127) / 128;
    const int group = blockIdx.x / (GEMM_GROUP * row_tiles), first_tile = group * GEMM_GROUP;
    const int in_group = blockIdx.x % (GEMM_GROUP * row_tiles), size = min(token_tiles - first_tile, GEMM_GROUP);
    const int first_row = in_group / size * 128, first_token = (first_tile + in_group % size) * 128;
    const int count = min(128, tokens - first_token), steps = cols / 32;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = (warp / 2) * 64, wn = (warp % 2) * 64;
    // Where each of a thread's chunks comes from and goes to, and its bytes: none past the last token.
    const __half* token_from[COPIES];
    const __half* row_from[COPIES];
    int at[COPIES], bytes[COPIES];
#pragma unroll
    for (int j = 0; j < COPIES; ++j) {
        const int i = threadIdx.x + j * blockDim.x, r = i / 4, c = i % 4;
        token_from[j] = x + static_cast<size_t>(first_token + min(r, count - 1)) * cols + c * 8;
        row_from[j] = w + static_cast<size_t>(row_at(first_row, r)) * cols + c * 8;
        at[j] = swizzled_32(r, c);
        bytes[j] = r < count ? 16 : 0;
    }
    const auto stage = [&](int step) {
        __half* xs = tiles + (step % GEMM_STAGES) * 2 * TILE;
#pragma unroll
        for (int j = 0; j < COPIES; ++j) {
            Arch::copy_16(xs + at[j], token_from[j] + step * 32, bytes[j]);
            Arch::copy_16(xs + TILE + at[j], row_from[j] + step * 32, 16);
        }
    };
    const int swap = lane % 8 / 2;
    const int a_at = (wm + lane % 16) * 32, a_chunk = lane / 16;
    const int b_at = TILE + (wn + (lane / 16) * 8 + lane % 8) * 32, b_chunk = (lane / 8) % 2;
    // Each 16-column slice's fragments of the tokens and rows, loaded while the slice before multiplies.
    uint32_t a[2][4][4], b[2][4][4];
    const auto fragments = [&](int slot, int slice, int into) {
        const __half* xs = tiles + slot * 2 * TILE;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            Arch::ldmatrix_x4(b[into][p], xs + b_at + p * 16 * 32 + (((2 * slice + b_chunk) ^ swap) * 8));
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            Arch::ldmatrix_x4(a[into][mt], xs + a_at + mt * 16 * 32 + (((2 * slice + a_chunk) ^ swap) * 8));
        }
    };
    columns.begin(GemmTile{first_row, first_token, count, wm, wn, steps}, row_at);
    float acc[4][8][4] = {};
#pragma unroll
    for (int s = 0; s < GEMM_STAGES - 1; ++s) {
        if (s < steps) {
            stage(s);
        }
        Arch::copies_grouped();
    }
    Arch::template copies_pending<GEMM_STAGES - 2>();
    __syncthreads();
    const bool active = wm < count;
    if (active) {
        fragments(0, 0, 0);
    }
    for (int step = 0, slot = 0; step < steps; ++step) {
        // TODO: hold the next step's tiles in registers where copies wait: the tokens' alone 4% less to 5% more, both 8% less to 23% more, by shape (RTX 2080 Ti).
        if (step + GEMM_STAGES - 1 < steps) {
            stage(step + GEMM_STAGES - 1);
        }
        Arch::copies_grouped();
        columns.step(step);
#pragma unroll
        for (int slice = 0; slice < 2; ++slice) {
            if (slice == 1) {
                // The next step's tiles have landed, and no warp still reads this step's slot, refilled next.
                Arch::template copies_pending<GEMM_STAGES - 2>();
                __syncthreads();
                slot = slot + 1 == GEMM_STAGES ? 0 : slot + 1;
            }
            if (active) {
                fragments(slot, 1 - slice, 1 - slice);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        columns.add(acc[mt][nt], a[slice][mt], b[slice][nt / 2][2 * (nt % 2)],
                                    b[slice][nt / 2][2 * (nt % 2) + 1], slice, mt, nt);
                    }
                }
            }
        }
    }
    put(acc, first_row, first_token, count);
}

// The most matrices a launch of half_gemm multiplies.
constexpr int HALF_MATRICES = 4;

// The matrices of a launch, whose rows lie one after another, each one's from a whole tile on: where the products of each
// go, its first row and its rows; one that is none starts past them all.
struct HalfOuts {
    float* out[HALF_MATRICES];
    int first[HALF_MATRICES];
    int rows[HALF_MATRICES];
};

// The place in `of` of the matrix that holds row `row`.
__device__ __forceinline__ int matrix_of(const HalfOuts& of, int row) {
    int m = 0;
#pragma unroll
    for (int i = 1; i < HALF_MATRICES; ++i) {
        m += row >= of.first[i];
    }
    return m;
}

// The factor of rows and tokens that hold their own values.
struct Unscaled {
    __device__ __forceinline__ float operator()(int) const { return 1.0f; }
};

// half_gemm_sums of the matrices `of` with `all` rows, each one's times the factors of its row and its token written to
// its output, a token's products after another's.
template <Architecture Arch, typename Columns = HalfColumns<Arch>, typename Factor = Unscaled>
__device__ __forceinline__ void half_gemm_block(const __half* w, const __half* x, const HalfOuts& of, int all, int cols,
                                                int tokens, const Factor& row_factor = {},
                                                const Factor& token_factor = {}, const Columns& columns = {}) {
    // Past its matrix's last row a block loads rows from the first on, as blocks that all load one row wait for each other.
    const auto row_at = [&](int first_row, int r) {
        const int m = matrix_of(of, first_row), first = of.first[m], rows = of.rows[m];
        return first_row + r < first + rows ? first_row + r : first + r % rows;
    };
    const auto put = [&](const float (&acc)[4][8][4], int first_row, int first_token, int count) {
        const int m = matrix_of(of, first_row), rows = of.rows[m];
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int wm = (warp / 2) * 64, wn = first_row - of.first[m] + (warp % 2) * 64;
        // A lane's two neighbouring outputs of a token as one 8-byte store where the rows keep them aligned.
        const int g = lane / 4, t = lane % 4;
        const bool pairs = rows % 2 == 0;
        float by_row[8][2];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            by_row[i / 2][i % 2] = row_factor(of.first[m] + min(wn + i / 2 * 8 + 2 * t + i % 2, rows - 1));
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const float by_token[2] = {token_factor(first_token + min(wm + mt * 16 + g, count - 1)),
                                       token_factor(first_token + min(wm + mt * 16 + g + 8, count - 1))};
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = wm + mt * 16 + g + 8 * h, n = wn + nt * 8 + 2 * t;
                    const float first = acc[mt][nt][2 * h] * by_row[nt][0] * by_token[h];
                    const float second = acc[mt][nt][2 * h + 1] * by_row[nt][1] * by_token[h];
                    float* to = of.out[m] + static_cast<size_t>(first_token + r) * rows + n;
                    if (r >= count || n >= rows) {
                        continue;
                    }
                    if (pairs) {
                        *reinterpret_cast<float2*>(to) = make_float2(first, second);
                    } else {
                        to[0] = first;
                        if (n + 1 < rows) {
                            to[1] = second;
                        }
                    }
                }
            }
        }
    };
    half_gemm_sums<Arch, Columns>(w, x, all, cols, tokens, row_at, put, columns);
}
