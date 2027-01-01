// Products in 8-bit floats by RDNA 4's WMMA: of dense matrices through `half_gemm_sums`, whose rows take a power of two for
// every 32 columns, and of experts in MXFP8 and MXFP4 with weights as they are.

#pragma once

#include "mxfp8_experts.cuh"
#include "rdna3_half.cuh"
#include "rdna4.cuh"

// 32 values in E4M3 in the place of 16 in f16, with a scale for each 32 columns of a row, which are a slice: a step's lie in
// shared memory beside its tiles, each thread bringing those of one token and one row.
template <typename Arch>
struct TileColumns<Mxfp8Columns<Arch>> {
    const Mxfp8Columns<Arch>& given;
    const uint16_t *of_token, *of_row;
    uint32_t token, row;
    int wm, column;
    // By the tile of the ring, the slice, tokens or rows, and which of them.
    float (*held)[2][2][128];

    HIP_DEVICE explicit TileColumns(const Mxfp8Columns<Arch>& columns) : given(columns) {}
    HIP_DEVICE void begin(const GemmTile& tile, const auto& row_at) {
        __shared__ float scales[2][2][2][128];
        held = scales;
        const int own = threadIdx.x, lane = own % 32;
        const size_t words = given.words;
        of_token = reinterpret_cast<const uint16_t*>(given.token_scales + (tile.first_token + min(own, tile.count - 1)) * words);
        of_row = reinterpret_cast<const uint16_t*>(given.row_scales + row_at(tile.first_row, own) * words);
        wm = tile.wm, column = tile.wn + column_given(lane);
    }
    // A step has 64 columns, two bytes of scales.
    HIP_DEVICE void ask(int step) {
        token = load<uint16_t>(of_token + step);
        row = load<uint16_t>(of_row + step);
    }
    HIP_DEVICE void place(int step) {
#pragma unroll
        for (int slice = 0; slice < 2; ++slice) {
            held[step % 2][slice][0][threadIdx.x] = power_of(token >> (8 * slice) & 0xFFu);
            held[step % 2][slice][1][threadIdx.x] = power_of(row >> (8 * slice) & 0xFFu);
        }
    }
    HIP_DEVICE Floats8 add(const Floats8& sums, Halves16 a, Halves16 b, int step, int slice, int mt, int nt) const {
        const Floats8 none = 0.0f;
        const float (&scales)[2][128] = held[step % 2][slice];
        return plus_scaled(sums, wmma_fp8(a, b, none), of_rows(scales[0] + wm + 16 * mt), scales[1][column + 16 * nt]);
    }
};

// 16 bytes at a multiple of `ALIGNED` bytes.
template <int ALIGNED>
struct __attribute__((packed, aligned(ALIGNED))) WordsBy {
    Words4 words;
};

// Half `half` of a block's 128 columns of a row, on its way from the card's memory, in codes of E4M3.
template <typename Weights>
struct ComingCodes;

template <>
struct ComingCodes<Mxfp8Weights> {
    Words4 codes[4];
    uint32_t scales;
    HIP_DEVICE void ask(const uint8_t* block, int half) {
        scales = load<uint32_t>(block) >> (16 * half);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            codes[i] = load<WordsBy<4>>(block + 4 + 64 * half + 16 * i).words;
        }
    }
    // Its 16 columns `i`, and the scale of its 32 columns `k`.
    HIP_DEVICE Words4 columns(int i) const { return codes[i]; }
    HIP_DEVICE float scale(int k) const { return power_of(scales >> (8 * k) & 0xFFu); }
};

template <>
struct ComingCodes<Mxfp4Weights> {
    Words4 nibbles[2];
    uint32_t scales[2];
    HIP_DEVICE void ask(const uint8_t* blocks, int half) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint8_t* block = blocks + (2 * half + k) * Mxfp4Weights::BLOCK;
            scales[k] = load<uint8_t>(block);
            nibbles[k] = load<WordsBy<1>>(block + 1).words;
        }
    }
    HIP_DEVICE Words4 columns(int i) const {
        // The codes of 0, 0.5, 1, 1.5, 2, 3, 4 and 6, which three bits count, below the sign.
        constexpr uint32_t LOW = 0x3C383000u, HIGH = 0x4C484440u;
        const Words4 four = nibbles[i / 2] >> (4u * (i % 2));
        Words4 codes;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            codes[w] = hip_perm(LOW, HIGH, four[w] & 0x07070707u) | (four[w] & 0x08080808u) << 4;
        }
        return codes;
    }
    HIP_DEVICE float scale(int k) const { return power_of(scales[k]); }
};

// `mxfp8_experts`: block (128 rows, tile) of 8 waves, 128 columns a step. The tokens are WMMA's rows and the matrix's rows
// its columns; two threads bring a row's codes and scales, asked for while the step before is multiplied.
template <WholeRows Arch, typename Weights, int TOKENS = Weights::TOKENS>
__device__ __forceinline__ void mxfp8_experts(const uint8_t* w, int first, int count, const uint8_t* x,
                                              const unsigned* listed, float* out, int rows, int cols,
                                              const uint32_t* scales) {
    constexpr int M_TILES = TOKENS / 2 / 16, N_TILES = 2, COPIES = TOKENS * 8 / EXPERT_THREADS, RUNS = EXPERT_COLS / 32;
    // Bytes between rows in shared memory: the padding spreads a wave's reads over the banks.
    constexpr int STRIDE = EXPERT_COLS + 16;
    static_assert((TOKENS + EXPERT_ROWS) * (STRIDE + RUNS * 4) <= 2 * (TOKENS * EXPERT_COLS + EXPERT_ROWS * Weights::ROOM),
                  "the tiles fit the launch's shared memory");
    extern __shared__ __align__(16) uint8_t stages[];
    uint8_t* const xs = stages;
    uint8_t* const ws = xs + TOKENS * STRIDE;
    float (*const x_scales)[TOKENS] = reinterpret_cast<float (*)[TOKENS]>(ws + EXPERT_ROWS * STRIDE);
    float (*const w_scales)[EXPERT_ROWS] = reinterpret_cast<float (*)[EXPERT_ROWS]>(x_scales + RUNS);
    const int tid = threadIdx.x, warp = uniform(tid / 32), lane = tid % 32;
    const int first_row = blockIdx.x * EXPERT_ROWS, steps = cols / EXPERT_COLS;
    const int wm = warp / 4 * (TOKENS / 2), wn = warp % 4 * 32;
    const auto token_at = [&](int i) {
        const int at = first + min(i, count - 1);
        return static_cast<size_t>(listed ? listed[at] : at);
    };
    const uint8_t* tokens_from[COPIES];
#pragma unroll
    for (int j = 0; j < COPIES; ++j) {
        const int i = tid + j * EXPERT_THREADS;
        tokens_from[j] = x + token_at(i / 8) * cols + i % 8 * 16;
    }
    const uint32_t* scales_from = scales + token_at(min(tid, TOKENS - 1)) * steps;
    const int decoded_row = tid / 2, half = tid % 2;
    const uint8_t* row_from = w + static_cast<size_t>(min(first_row + decoded_row, rows - 1)) * steps * Weights::BYTES;

    Words4 tokens[COPIES];
    uint32_t token_scales = 0;
    ComingCodes<Weights> codes;
    const auto ask = [&](int step) {
#pragma unroll
        for (int j = 0; j < COPIES; ++j) {
            tokens[j] = load<Words4>(tokens_from[j] + step * EXPERT_COLS);
        }
        if (tid < TOKENS) {
            token_scales = load<uint32_t>(scales_from + step);
        }
        codes.ask(row_from + step * Weights::BYTES, half);
    };
    const auto place = [&] {
#pragma unroll
        for (int j = 0; j < COPIES; ++j) {
            const int i = tid + j * EXPERT_THREADS;
            stage(xs + i / 8 * STRIDE + i % 8 * 16, i / 8 < count ? tokens[j] : Words4{0, 0, 0, 0});
        }
        if (tid < TOKENS) {
#pragma unroll
            for (int k = 0; k < RUNS; ++k) {
                x_scales[k][tid] = power_of(token_scales >> (8 * k) & 0xFFu);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            stage(ws + decoded_row * STRIDE + 64 * half + 16 * i, codes.columns(i));
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            w_scales[2 * half + k][decoded_row] = codes.scale(k);
        }
    };
    const int own_token = wm + row_given(lane), column = wn + column_given(lane);
    Floats8 acc[M_TILES][N_TILES] = {};
    ask(0);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        place();
        __syncthreads();
        if (step + 1 < steps) {
            ask(step + 1);
        }
        if (wm < count) {
#pragma unroll
            for (int k = 0; k < RUNS; ++k) {
                Words4 b[N_TILES][2];
                float by_row[N_TILES];
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const uint8_t* from = ws + (anew(column) + 16 * nt) * STRIDE + 32 * k;
                    b[nt][0] = staged_row(from), b[nt][1] = staged_row(from + 16);
                    by_row[nt] = w_scales[k][column + 16 * nt];
                }
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (wm + 16 * mt >= count) {
                        break;
                    }
                    const uint8_t* from = xs + (anew(own_token) + 16 * mt) * STRIDE + 32 * k;
                    const Words4 a[2] = {staged_row(from), staged_row(from + 16)};
                    const Floats8 by_token = of_rows(x_scales[k] + wm + 16 * mt);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const Floats8 none = 0.0f;
                        const Floats8 products = wmma_fp8(a[1], b[nt][1], wmma_fp8(a[0], b[nt][0], none));
                        acc[mt][nt] = plus_scaled(acc[mt][nt], products, by_token, by_row[nt]);
                        settle(acc[mt][nt]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int token = wm + 16 * mt + tile_row(lane / 16, e);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int row = first_row + column + 16 * nt;
                if (token < count && row < rows) {
                    out[static_cast<size_t>(first + token) * rows + row] = acc[mt][nt][e];
                }
            }
        }
    }
}
