// The products of f16 rows and tokens by WMMA, in the place of `half_gemm_sums`.

#pragma once

#include "half_gemm.cuh"
#include "rdna3_tiles.cuh"

// What `half_gemm_sums` asks of the `Columns` that it multiplies: here 16 values in f16 a row and slice.
template <typename Columns>
struct TileColumns;

template <typename Arch>
struct TileColumns<HalfColumns<Arch>> {
    HIP_DEVICE explicit TileColumns(const HalfColumns<Arch>&) {}
    // Before the first step, then what a step needs beside its columns: asked of the card's memory, and placed in the
    // block's before the step's products.
    HIP_DEVICE void begin(const GemmTile&, const auto&) {}
    HIP_DEVICE void ask(int) {}
    HIP_DEVICE void place(int) {}
    // `sums` plus the products of slice `slice` of step `step`, of the wave's 16 tokens `mt` with its 16 rows `nt`.
    HIP_DEVICE Floats8 add(const Floats8& sums, Halves16 a, Halves16 b, int, int, int, int) const { return wmma(a, b, sums); }
};

// Block (128 rows, 128 tokens) of 4 waves, 64 x 64 each, as the function it takes the place of: 32 columns a step through a
// ring of two tiles in shared memory. A step's loads go out before the products of the one before it and are put into
// shared memory after them, so no wave waits for the card's memory while it could multiply.
template <WholeRows Arch, typename Columns = HalfColumns<Arch>>
__device__ __forceinline__ void half_gemm_sums(const __half* w, const __half* x, int rows, int cols, int tokens,
                                               const auto& row_at, const auto& put, Columns columns = {}) {
    constexpr int TILE = 128 * 32, COPIES = 128 * 4 / 128, GEMM_GROUP = 8;
    extern __shared__ __align__(16) __half tiles[];
    const int row_tiles = (rows + 127) / 128, token_tiles = (tokens + 127) / 128;
    const int group = blockIdx.x / (GEMM_GROUP * row_tiles), first_tile = group * GEMM_GROUP;
    const int in_group = blockIdx.x % (GEMM_GROUP * row_tiles), size = min(token_tiles - first_tile, GEMM_GROUP);
    const int first_row = in_group / size * 128, first_token = (first_tile + in_group % size) * 128;
    const int count = min(128, tokens - first_token), steps = cols / 32;
    const int warp = uniform(threadIdx.x / 32), lane = threadIdx.x % 32;
    const int wm = (warp / 2) * 64, wn = (warp % 2) * 64;
    const __half* token_from[COPIES];
    const __half* row_from[COPIES];
    int at[COPIES];
    bool holds[COPIES];
#pragma unroll
    for (int j = 0; j < COPIES; ++j) {
        const int i = threadIdx.x + j * blockDim.x, r = i / 4, c = i % 4;
        token_from[j] = x + static_cast<size_t>(first_token + min(r, count - 1)) * cols + c * 8;
        row_from[j] = w + static_cast<size_t>(row_at(first_row, r)) * cols + c * 8;
        at[j] = swizzled_32(r, c);
        holds[j] = r < count;
    }
    TileColumns<Columns> multiplied(columns);
    multiplied.begin(GemmTile{first_row, first_token, count, wm, wn, steps}, row_at);
    // A step's chunks on their way from the card's memory: the tokens' and the rows'.
    Words4 coming[COPIES][2];
    const auto ask = [&](int step) {
#pragma unroll
        for (int j = 0; j < COPIES; ++j) {
            coming[j][0] = load<Words4>(token_from[j] + step * 32);
            coming[j][1] = load<Words4>(row_from[j] + step * 32);
        }
        multiplied.ask(step);
    };
    const auto place = [&](int step) {
        __half* xs = tiles + step % 2 * 2 * TILE;
#pragma unroll
        for (int j = 0; j < COPIES; ++j) {
            stage(xs + at[j], holds[j] ? coming[j][0] : Words4{0, 0, 0, 0});
            stage(xs + TILE + at[j], coming[j][1]);
        }
        multiplied.place(step);
    };
    Floats8 acc[4][4] = {};
    const bool active = wm < count;
    const int row_of_tile = row_given(lane), column_of_tile = column_given(lane);
    ask(0);
    place(0);
    __syncthreads();
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) {
            ask(step + 1);
        }
        if (active) {
            const __half* xs = tiles + step % 2 * 2 * TILE;
#pragma unroll
            for (int slice = 0; slice < 2; ++slice) {
                Halves16 b[4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int row = wn + 16 * nt + column_of_tile;
                    b[nt] = staged_halves(xs + TILE + swizzled_32(row, 2 * slice),
                                          xs + TILE + swizzled_32(row, 2 * slice + 1));
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int token = wm + 16 * mt + row_of_tile;
                    const Halves16 a =
                        staged_halves(xs + swizzled_32(token, 2 * slice), xs + swizzled_32(token, 2 * slice + 1));
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        acc[mt][nt] = multiplied.add(acc[mt][nt], a, b[nt], step, slice, mt, nt);
                    }
                }
            }
        }
        // Every wave has read the other tile a step ago, so this one's may take its place.
        if (step + 1 < steps) {
            place(step + 1);
        }
        __syncthreads();
    }
    float sums[4][8][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            as_fragments(acc[mt][nt], sums[mt][2 * nt], sums[mt][2 * nt + 1]);
        }
    }
    put(sums, first_row, first_token, count);
}
