// The int8 products of whole IQ blocks by WMMA, by the decoders of `matrix.cuh`.

#pragma once

#include "matrix.cuh"
#include "rdna3_tiles.cuh"

// `whole_products`: the matrix's rows are WMMA's columns, so that a lane decodes the row whose products it gets and
// keeps the row's scales in registers; the tokens' lie in shared memory. A stage is asked for while the one before it
// multiplies.
template <WholeRows Arch, typename Whole>
__device__ __forceinline__ void whole_products(const uint8_t* w, const uint8_t* x, const unsigned* x_rows, float* out,
                                               int rows, int cols, int first_token, int count) {
    constexpr int SEGMENTS = Whole::SEGMENTS, SLOT = 16 * SEGMENTS, TILES = WHOLE_TOKENS / 16;
    constexpr int TOKEN_BYTES = WHOLE_TOKENS * WHOLE_COLS, SCALE_BYTES = WHOLE_TOKENS * 16;
    constexpr int STAGE = TOKEN_BYTES + SCALE_BYTES + WHOLE_ROWS * SLOT;
    constexpr int TOKEN_COPIES = WHOLE_TOKENS * 8 / 256, WEIGHT_COPIES = (WHOLE_ROWS * SEGMENTS + 255) / 256;
    static_assert(STAGE + 4 * (Whole::ENTRIES + Whole::SIGNS) <= WHOLE_SHARED<Arch>, "the stage and tables fit");
    extern __shared__ __align__(16) uint8_t shared[];
    // By a token's group of 32 columns, and then by token.
    float (*const token_scales)[WHOLE_TOKENS] = reinterpret_cast<float (*)[WHOLE_TOKENS]>(shared + TOKEN_BYTES);
    uint8_t* const weights = shared + TOKEN_BYTES + SCALE_BYTES;
    uint32_t* const codes = reinterpret_cast<uint32_t*>(shared + STAGE);
    uint32_t* const signs = codes + Whole::ENTRIES;
    const int tid = threadIdx.x, warp = uniform(tid / 32), lane = tid % 32;
    const int first_row = blockIdx.x * WHOLE_ROWS, steps = cols / WHOLE_COLS;
    const size_t token_bytes = int8_row_bytes(cols), row_bytes = static_cast<size_t>(cols / 256) * Whole::BYTES;
    const auto x_row = [&](int r) {
        const int token = first_token + min(r, count - 1);
        return x + (x_rows ? x_rows[token] : static_cast<size_t>(token)) * token_bytes;
    };
    const auto row_at = [&](int r) { return w + static_cast<size_t>(min(first_row + r, rows - 1)) * row_bytes; };
    // Where chunk `chunk` of 16 levels of token `r` lies: 8 tokens' at one chunk fall in distinct banks.
    const auto chunk_of = [&](int r, int chunk) { return shared + r * WHOLE_COLS + (chunk ^ (r % 8)) * 16; };

    // This thread's copies, the same each stage: chunk `c` of tokens r0 + 32 k, a token's scales, rows' segments.
    const int c = tid % 8, r0 = tid / 8;
    const uint8_t *token_from[TOKEN_COPIES], *row_from[WEIGHT_COPIES];
#pragma unroll
    for (int k = 0; k < TOKEN_COPIES; ++k) {
        token_from[k] = x_row(r0 + 32 * k) + c * 16;
    }
    const uint8_t* const scales_from = x_row(tid) + cols;
#pragma unroll
    for (int k = 0; k < WEIGHT_COPIES; ++k) {
        row_from[k] = row_at((tid + 256 * k) / SEGMENTS);
    }
    Words4 chunks[TOKEN_COPIES], segments[WEIGHT_COPIES] = {};
    Floats4 scales = 0.0f;
    // A row's block holds two stages' columns.
    const auto ask = [&](int step) {
#pragma unroll
        for (int k = 0; k < TOKEN_COPIES; ++k) {
            chunks[k] = load<Words4>(token_from[k] + step * WHOLE_COLS);
        }
        if (tid < WHOLE_TOKENS) {
            scales = load<Floats4>(scales_from + step * 16);
        }
        if (step % 2 == 0) {
#pragma unroll
            for (int k = 0; k < WEIGHT_COPIES; ++k) {
                const int i = tid + 256 * k, from = 16 * (i % SEGMENTS);
                const uint8_t* block = row_from[k] + (step / 2) * Whole::BYTES;
                const int misaligned = static_cast<int>(reinterpret_cast<uintptr_t>(block) & 15);
                if (i < WHOLE_ROWS * SEGMENTS && from < misaligned + Whole::BYTES) {
                    segments[k] = load<Words4>(block - misaligned + from);
                }
            }
        }
    };
    const auto place = [&](int step) {
#pragma unroll
        for (int k = 0; k < TOKEN_COPIES; ++k) {
            const int r = r0 + 32 * k;
            stage(chunk_of(r, c), r < count ? chunks[k] : Words4{0, 0, 0, 0});
        }
        if (tid < WHOLE_TOKENS) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                token_scales[j][tid] = scales[j];
            }
        }
        if (step % 2 == 0) {
#pragma unroll
            for (int k = 0; k < WEIGHT_COPIES; ++k) {
                const int i = tid + 256 * k;
                if (i < WHOLE_ROWS * SEGMENTS) {
                    stage(weights + 16 * i, segments[k]);
                }
            }
        }
    };

    Floats8 acc[TILES] = {};
    const int own_row = 16 * warp + lane % 16;
    const auto multiply = [&](int step) {
        // The lane's row as operands, by group of 32 columns and its halves, their scales, and the block's.
        Words4 b[4][2];
        int s[4][2];
        float scale = 0.0f;
        const uint8_t* block = row_at(own_row) + (step / 2) * Whole::BYTES;
        const uint8_t* staged = weights + own_row * SLOT + (reinterpret_cast<uintptr_t>(block) & 15);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t low[4], high[4];
            int s_low[4], s_high[4];
            scale = Whole::stage(staged, step % 2, t, reinterpret_cast<const uint16_t*>(codes) + t % 2,
                                 reinterpret_cast<const uint16_t*>(signs) + t % 2, low, high, s_low, s_high);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                b[j][0][t] = low[j], b[j][1][t] = high[j];
                s[j][0] = s_low[j], s[j][1] = s_high[j];
            }
        }
#pragma unroll
        for (int p = 0; p < TILES; ++p) {
            if (16 * p >= count) {
                continue;
            }
            const int token = 16 * p + row_given(lane);
            Floats8 sums = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const Floats8 dx = of_rows(token_scales[j] + 16 * p);
                const Ints8 none = 0;
                const Words4 a[2] = {load_staged<Words4>(chunk_of(token, 2 * j)),
                                     load_staged<Words4>(chunk_of(token, 2 * j + 1))};
                Ints8 dots = wmma(a[0], b[j][0], none), others = none;
                if constexpr (Whole::HALVES) {
                    others = wmma(a[1], b[j][1], none);
                } else {
                    dots = wmma(a[1], b[j][1], dots);
                }
                if constexpr (Whole::TILE_SUMS) {
                    acc[p] = __builtin_elementwise_fma(__builtin_convertvector(dots, Floats8) * dx,
                                                       Floats8(scale * static_cast<float>(s[j][0])), acc[p]);
                    if constexpr (Whole::HALVES) {
                        acc[p] = __builtin_elementwise_fma(__builtin_convertvector(others, Floats8) * dx,
                                                           Floats8(scale * static_cast<float>(s[j][1])), acc[p]);
                    }
                } else {
                    const Ints8 levels = Whole::HALVES ? dots * s[j][0] + others * s[j][1] : dots * s[j][0];
                    const Floats8 all = __builtin_convertvector(levels, Floats8);
                    sums = j == 0 ? all * dx : __builtin_elementwise_fma(all, dx, sums);
                }
                settle(Whole::TILE_SUMS ? acc[p] : sums);
            }
            if constexpr (!Whole::TILE_SUMS) {
                acc[p] = __builtin_elementwise_fma(sums, Floats8(scale), acc[p]);
            }
        }
    };

    Whole::fill(codes, signs);
    ask(0);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        place(step);
        __syncthreads();
        if (step + 1 < steps) {
            ask(step + 1);
        }
        multiply(step);
        __syncthreads();
    }
    const int row = first_row + own_row;
#pragma unroll
    for (int p = 0; p < TILES; ++p) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int token = 16 * p + tile_row(lane / 16, e);
            if (token < count && row < rows) {
                out[static_cast<size_t>(first_token + token) * rows + row] = acc[p][e];
            }
        }
    }
}
