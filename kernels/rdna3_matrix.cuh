// The int8 products of tiles of tokens by WMMA, in the place of `int8_products`.

#pragma once

#include "matrix.cuh"
#include "rdna3_half.cuh"

// Block (128 rows from `first_row`, `TOKENS` tokens) of 8 waves, 16 for 256 tokens, as the function it takes the place of,
// with the same arguments and the same additions in the same order. The tokens are WMMA's rows and the matrix's rows its
// columns, so that neighbouring lanes write neighbouring outputs. BY_LDMATRIX is the form for yas to time beside it: each
// lane loads its tokens' levels straight from the card's memory, which leaves the shared memory to the matrix's rows.
template <WholeRows Arch, typename Levels, int TOKENS, bool BY_LDMATRIX = false, typename Sums = FloatSums>
__device__ __forceinline__ void int8_products(const typename Levels::Block* w, const uint8_t* x,
                                              const unsigned* x_rows, float* out, int rows, int cols,
                                              int first_row, int first_token, int count, int first_step,
                                              int last_step, int summed = -1, const Sums& sums = {}) {
    constexpr int ROWS = Arch::ROWS, SCALE = Levels::SCALE, SCALES = 128 / SCALE, HALF = 64 / SCALE;
    // Tiles of 16 tokens and of 16 rows a wave, and the chunks of the tokens a thread copies in a step.
    constexpr int M_TILES = TOKENS == 32 ? 2 : 4, N_TILES = TOKENS == 32 ? 1 : 2;
    constexpr int COPIES = TOKENS * 8 / (TOKENS > 128 ? 512 : 256);
    static_assert(ROWS == 128, "the waves' tiles cover 128 rows");
    // Bytes between rows of 128 levels in shared memory: the padding spreads a wave's reads over the banks.
    constexpr int TILE_STRIDE = 144;
    constexpr bool MINIMUMS = Levels::MINIMUMS;
    int8_t *xq, *wq;
    // By a token's group of 32 columns, or of 16 for the totals, and then by token.
    float (*x_scales)[TOKENS], (*x_sums)[TOKENS];
    int16_t (*x_totals)[TOKENS];
    float (*w_scales)[ROWS], (*w_minimums)[ROWS];
    if constexpr (TOKENS > 128) {
        // Tiles of 256 tokens take `INT8_TILE_BYTES` of the launch's shared memory.
        extern __shared__ __align__(16) uint8_t given_tiles[];
        xq = reinterpret_cast<int8_t*>(given_tiles);
        wq = xq + TOKENS * TILE_STRIDE;
        x_scales = reinterpret_cast<float (*)[TOKENS]>(wq + ROWS * TILE_STRIDE);
        x_sums = x_scales + 4;
        x_totals = reinterpret_cast<int16_t (*)[TOKENS]>(x_sums + (SUMMED<Levels> ? 4 : 0));
        w_scales = reinterpret_cast<float (*)[ROWS]>(x_totals + (ADDED<Levels> ? 8 : 0));
        w_minimums = w_scales + SCALES;
    } else {
        __shared__ __align__(16) int8_t own_xq[TOKENS * TILE_STRIDE], own_wq[ROWS * TILE_STRIDE];
        __shared__ __align__(16) float own_x_scales[4][TOKENS], own_x_sums[SUMMED<Levels> ? 4 : 1][TOKENS];
        __shared__ __align__(16) int16_t own_x_totals[ADDED<Levels> ? 8 : 1][TOKENS];
        __shared__ float own_w_scales[SCALES][ROWS], own_w_minimums[MINIMUMS ? SCALES : 1][ROWS];
        xq = own_xq, wq = own_wq;
        x_scales = own_x_scales, x_sums = own_x_sums, x_totals = own_x_totals;
        w_scales = own_w_scales, w_minimums = own_w_minimums;
    }
    const int warp = uniform(threadIdx.x / 32), lane = threadIdx.x % 32;
    const int wm = TOKENS == 32 ? 0 : (warp / 4) * 64, wn = TOKENS == 32 ? warp * 16 : (warp % 4) * 32;
    const size_t row_bytes = int8_row_bytes(cols);
    const auto x_row = [&](int token) {
        return x + (x_rows ? x_rows[token] : static_cast<size_t>(token)) * row_bytes;
    };

    // A thread's chunks of the tokens' levels, and the token whose scales and sums it copies.
    const uint8_t* chunk_from[COPIES];
#pragma unroll
    for (int j = 0; j < COPIES; ++j) {
        const int i = threadIdx.x + j * blockDim.x;
        chunk_from[j] = x_row(first_token + min(i / 8, count - 1)) + i % 8 * 16;
    }
    const int scaled = threadIdx.x;
    const float* scales_from =
        reinterpret_cast<const float*>(x_row(first_token + min(min(scaled, TOKENS - 1), count - 1)) + cols);
    // Two threads a matrix row, each its half of a step's columns: of 16 waves the first 8.
    const int decoded_row = threadIdx.x / 2, half = threadIdx.x % 2;
    const bool decodes = TOKENS <= 128 || threadIdx.x < 2 * ROWS;
    const typename Levels::Block* blocks =
        w + static_cast<size_t>(min(first_row + min(decoded_row, ROWS - 1), rows - 1)) * (cols / Levels::VALUES);

    // What a step takes from the card's memory, asked for while the step before it multiplies.
    Words4 chunks[COPIES];
    Floats4 token_scales, token_sums;
    Coming<Levels> levels;
    const auto ask = [&](int step) {
        if constexpr (!BY_LDMATRIX || ADDED<Levels>) {
#pragma unroll
            for (int j = 0; j < COPIES; ++j) {
                chunks[j] = load<Words4>(chunk_from[j] + step * 128);
            }
        }
        if (scaled < TOKENS) {
            token_scales = load<Floats4>(scales_from + step * 4);
            if constexpr (SUMMED<Levels>) {
                token_sums = load<Floats4>(scales_from + cols / 32 + step * 4);
            }
        }
        if (decodes) {
            levels.ask(blocks, step * 128 + half * 64);
        }
    };
    const auto place = [&] {
#pragma unroll
        for (int j = 0; j < (!BY_LDMATRIX || ADDED<Levels> ? COPIES : 0); ++j) {
            const int i = threadIdx.x + j * blockDim.x, r = i / 8, chunk = i % 8;
            const Words4 values = r < count ? chunks[j] : Words4{0, 0, 0, 0};
            if constexpr (!BY_LDMATRIX) {
                stage(xq + r * TILE_STRIDE + chunk * 16, values);
            }
            if constexpr (ADDED<Levels>) {
                int total = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    total = __dp4a(static_cast<int>(values[k]), 0x01010101, total);
                }
                x_totals[chunk][r] = static_cast<int16_t>(total);
            }
        }
        if (scaled < TOKENS) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x_scales[k][scaled] = token_scales[k];
                if constexpr (SUMMED<Levels>) {
                    x_sums[k][scaled] = token_sums[k];
                }
            }
        }
        if (decodes) {
            int q[16];
            float d[HALF], m[HALF];
            levels.decode(q, d, m);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const Words4 four = {static_cast<uint32_t>(q[4 * i]), static_cast<uint32_t>(q[4 * i + 1]),
                                     static_cast<uint32_t>(q[4 * i + 2]), static_cast<uint32_t>(q[4 * i + 3])};
                stage(wq + decoded_row * TILE_STRIDE + half * 64 + 16 * i, four);
            }
#pragma unroll
            for (int i = 0; i < HALF; ++i) {
                w_scales[half * HALF + i][decoded_row] = d[i];
                if constexpr (MINIMUMS) {
                    w_minimums[half * HALF + i][decoded_row] = m[i];
                }
            }
        }
    };

    Floats8 acc[M_TILES][N_TILES] = {};
    const int8_t* own_tokens = xq + (wm + row_given(lane)) * TILE_STRIDE;
    const int8_t* own_rows = wq + (wn + column_given(lane)) * TILE_STRIDE;
    const int column = wn + column_given(lane);
    // The lane's token of each tile in the card's memory, the last one past the tokens.
    const uint8_t* direct[M_TILES];
    if constexpr (BY_LDMATRIX) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            direct[mt] = x_row(first_token + min(wm + 16 * mt + row_given(lane), count - 1));
        }
    }
    // The products of the 16 levels at `at` of a tile of tokens and one of rows, added to `dots`.
    const auto multiply = [&](int step) {
#pragma unroll 1
        for (int h = 0; h < SCALES; ++h) {
            Words4 loaded[M_TILES][SCALE / 16];
            if constexpr (BY_LDMATRIX) {
#pragma unroll
                for (int i = 0; i < M_TILES * (SCALE / 16); ++i) {
                    const uint8_t* from = direct[i / (SCALE / 16)] + step * 128;
                    loaded[i / (SCALE / 16)][i % (SCALE / 16)] = load<Words4>(from + h * SCALE + 16 * (i % (SCALE / 16)));
                }
            }
            Words4 b[N_TILES][SCALE / 16];
            float wd[N_TILES], wmin[N_TILES];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
                for (int k = 0; k < SCALE / 16; ++k) {
                    b[nt][k] = staged_row(own_rows + 16 * nt * TILE_STRIDE + h * SCALE + 16 * k);
                }
                wd[nt] = w_scales[h][column + 16 * nt];
                wmin[nt] = MINIMUMS ? w_minimums[h][column + 16 * nt] : 0.0f;
            }
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (wm + 16 * mt >= count) {
                    break;
                }
                Words4 a[SCALE / 16];
#pragma unroll
                for (int k = 0; k < SCALE / 16; ++k) {
                    a[k] = BY_LDMATRIX ? loaded[mt][k]
                                       : staged_row(own_tokens + 16 * mt * TILE_STRIDE + h * SCALE + 16 * k);
                }
                const int tile = wm + 16 * mt;
                const Floats8 xd = of_rows(x_scales[h * SCALE / 32] + tile);
                Floats8 xs = 0.0f;
                if constexpr (SUMMED<Levels>) {
                    xs = of_rows(x_sums[h * SCALE / 32] + tile);
                } else if constexpr (ADDED<Levels>) {
                    const int16_t* totals = x_totals[h] + tile + 4 * (lane / 16);
                    const Words2 pairs[2] = {load_staged<Words2>(totals), load_staged<Words2>(totals + 8)};
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const uint32_t two = pairs[e / 4][e % 4 / 2];
                        xs[e] = static_cast<float>(static_cast<int16_t>(two >> (16 * (e % 2)))) * xd[e];
                    }
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    Ints8 dots = 0;
#pragma unroll
                    for (int k = 0; k < SCALE / 16; ++k) {
                        dots = wmma(a[k], b[nt][k], dots);
                    }
                    const Floats8 products = __builtin_convertvector(dots, Floats8) * xd;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float sum = fmaf(products[e], wd[nt], acc[mt][nt][e]);
                        if constexpr (MINIMUMS) {
                            sum = fmaf(-xs[e], wmin[nt], sum);
                        }
                        acc[mt][nt][e] = sum;
                    }
                }
            }
        }
    };

    if (first_step < last_step) {
        ask(first_step);
    }
#pragma unroll 1
    for (int step = first_step; step < last_step; ++step) {
        place();
        __syncthreads();
        if (step + 1 < last_step) {
            ask(step + 1);
        }
        if (wm < count) {
            multiply(step);
        }
        __syncthreads();
    }

    if constexpr (Sums::ACTIVATED) {
        float fragments[M_TILES][2 * N_TILES][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                as_fragments(acc[mt][nt], fragments[mt][2 * nt], fragments[mt][2 * nt + 1]);
            }
        }
        sums.write(fragments, xq, wq, rows, first_row, first_token, count);
    } else {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = wm + 16 * mt + tile_row(lane / 16, e);
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int n = first_row + column + 16 * nt;
                    if (r < count && n < rows) {
                        float* to = out + static_cast<size_t>(first_token + r) * rows + n;
                        *to = summed < 0 ? acc[mt][nt][e] : (summed == 0 ? 0.0f : *to) + acc[mt][nt][e];
                    }
                }
            }
        }
    }
}
