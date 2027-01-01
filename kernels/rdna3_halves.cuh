// Products of matrices of few bits a weight with f16 tokens by WMMA: tiles of many tokens, and rows dealt to waves for a
// few. All add the products of 16 columns at a time in their order, so that they give the same floats.

#pragma once

#include "experts_few.cuh"
#include "matrix.cuh"
#include "rdna3_tiles.cuh"

// `half_products`: block (128 rows, `TOKENS` tokens) of 8 waves, 64 columns a step, its rows decoded to f16 in shared
// memory while the products of the step before are done. The tokens are WMMA's rows and the matrix's rows its columns.
template <WholeRows Arch, typename Levels, int TOKENS>
__device__ __forceinline__ void half_products(const typename Levels::Block* w, const __half* x,
                                              const unsigned* x_rows, float* out, int rows, int cols,
                                              int first_token, int count) {
    constexpr int ROWS = Arch::ROWS, M_TILES = TOKENS == 32 ? 2 : 4, N_TILES = TOKENS == 32 ? 1 : 2, THREADS = 256;
    static_assert(ROWS == 128, "the waves' tiles cover 128 rows");
    constexpr int STAGED = Levels::STAGED, CHUNKS = STAGED / 8, COPIES = TOKENS * 8 / THREADS;
    constexpr int BYTE_COPIES = (ROWS * CHUNKS + THREADS - 1) / THREADS;
    __shared__ __align__(16) __half xs[TOKENS * 64], ws[ROWS * 64];
    __shared__ __align__(16) uint8_t staged[STAGED > 0 ? ROWS * STAGED : 16];
    __shared__ __align__(16) typename Levels::Entry table[Levels::ENTRIES];
    const int first_row = blockIdx.x * ROWS, steps = cols / 64, tid = threadIdx.x;
    const int warp = uniform(tid / 32), lane = tid % 32;
    const int wm = TOKENS == 32 ? 0 : (warp / 4) * 64, wn = TOKENS == 32 ? warp * 16 : (warp % 4) * 32;
    const size_t row_blocks = cols / Levels::VALUES;
    const auto row_bytes = [&](int r) {
        return reinterpret_cast<const uint8_t*>(w + static_cast<size_t>(min(first_row + r, rows - 1)) * row_blocks);
    };
    const __half* token_from[COPIES];
#pragma unroll
    for (int j = 0; j < COPIES; ++j) {
        const int i = tid + j * THREADS, token = first_token + min(i / 8, count - 1);
        token_from[j] = x + (x_rows ? x_rows[token] : static_cast<size_t>(token)) * cols + i % 8 * 8;
    }
    // What a step takes from the card's memory: the tokens' chunks, and the bytes of the rows of `STAGED` types.
    Words4 tokens[COPIES];
    Words2 bytes[STAGED > 0 ? BYTE_COPIES : 1];
    const auto ask = [&](int step) {
#pragma unroll
        for (int j = 0; j < COPIES; ++j) {
            tokens[j] = load<Words4>(token_from[j] + step * 64);
        }
        if constexpr (STAGED > 0) {
#pragma unroll
            for (int j = 0; j < BYTE_COPIES; ++j) {
                const int i = min(tid + j * THREADS, ROWS * CHUNKS - 1);
                bytes[j] = load<Words2>(row_bytes(i / CHUNKS) + Levels::staged_from(step * 64, i % CHUNKS));
            }
        }
    };
    const auto place_bytes = [&] {
        if constexpr (STAGED > 0) {
#pragma unroll
            for (int j = 0; j < BYTE_COPIES; ++j) {
                const int i = tid + j * THREADS;
                if (i < ROWS * CHUNKS) {
                    stage(staged + 8 * i, bytes[j]);
                }
            }
        }
    };
    // Two threads a row, each decoding half of the step's columns.
    const auto place = [&](int step) {
#pragma unroll
        for (int j = 0; j < COPIES; ++j) {
            const int i = tid + j * THREADS;
            stage(xs + swizzled(i / 8, i % 8), i / 8 < count ? tokens[j] : Words4{0, 0, 0, 0});
        }
        const int row = tid / 2, part = tid % 2;
        uint32_t h[16];
        Levels::decode_halves(STAGED > 0 ? staged + row * STAGED : row_bytes(row), step * 64 + 32 * part, table, h);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            stage(ws + swizzled(row, 4 * part + c), Words4{h[4 * c], h[4 * c + 1], h[4 * c + 2], h[4 * c + 3]});
        }
    };
    const int own_row = row_given(lane), column = wn + column_given(lane);
    Floats8 acc[M_TILES][N_TILES] = {};
    Levels::fill(table);
    ask(0);
    place_bytes();
    __syncthreads();
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        place(step);
        __syncthreads();
        if (step + 1 < steps) {
            ask(step + 1);
        }
        if (wm < count) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                Halves16 b[N_TILES];
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    b[nt] = staged_halves(ws + swizzled(column + 16 * nt, 2 * kk),
                                          ws + swizzled(column + 16 * nt, 2 * kk + 1));
                }
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int token = wm + 16 * mt + own_row;
                    const Halves16 a =
                        staged_halves(xs + swizzled(token, 2 * kk), xs + swizzled(token, 2 * kk + 1));
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        acc[mt][nt] = wmma(a, b[nt], acc[mt][nt]);
                    }
                }
            }
        }
        if (step + 1 < steps) {
            // No wave decodes now, so the next step's bytes may take the place of this one's.
            place_bytes();
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = wm + 16 * mt + tile_row(lane / 16, e);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int n = first_row + column + 16 * nt;
                if (r < count && n < rows) {
                    out[static_cast<size_t>(first_token + r) * rows + n] = acc[mt][nt][e];
                }
            }
        }
    }
}

// The products of a wave's 16 rows of `cols` columns, lane `l` giving row `l % 16` at `block` bytes into `w`, with the
// staged f16 token at `token` that the lane gives as a column: those of the rows that `owned_row` names. Every lane decodes
// the 16 values that WMMA takes of it, so both halves of a wave decode each row.
// TODO: time a decoder that gives RDNA 4's lanes only the 8 columns that they multiply.
template <typename Decoder>
HIP_DEVICE Floats8 half_rows(const uint8_t* w, uint32_t block, uint32_t token, uint32_t cols) {
    using Int8 = typename Decoder::Int8;
    using Chunk = typename Int8::Chunk;
    const auto fetch = [&](Chunk (&to)[4]) {
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            to[part] = Int8::load(w, block, part);
        }
    };
    Floats8 sums = 0.0f;
    Chunk next[4];
    fetch(next);
#pragma unroll 1
    for (uint32_t col = 0; col < cols; col += 256, token += 512) {
        const uint32_t at = block;
        Chunk now[4];
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            now[part] = next[part];
        }
        block += Decoder::BYTES;
        if (col + 256 < cols) {
            fetch(next);
        }
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            uint32_t held[Decoder::HELD];
            Decoder::hold(now[part], at, held);
            const __half2 d = __half2half2(__ushort_as_half(now[part].d));
            // Pairs `t` and `t + 4` of each 16 columns.
            Words8 row[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint32_t h[4][2];
                Decoder::pairs(held, d, t, h);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    row[i][t] = h[i][0], row[i][4 + t] = h[i][1];
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t from = token + 128 * part + 32 * i;
                const Halves16 b = staged_halves(spread_shared + from, spread_shared + from + 16);
                sums = wmma((Halves16)row[i], b, sums);
            }
        }
    }
    return sums;
}

// `SpreadHalves` for the rows of a wave.
template <WholeRows Arch, typename Decoder>
struct SpreadHalves<Arch, Decoder> : NothingAhead {
    using Tokens = HalfTokens;
    static constexpr int ROWS = 16;
    template <int TOKENS>
    __device__ __forceinline__ static void run(const SpreadRows& to, const SpreadShape& shape,
                                               const uint32_t (&x)[TOKENS], Ahead&) {
        static_assert(TOKENS <= 16, "a wave's columns");
        const uint32_t lane = threadIdx.x % 32, n = lane % 16;
        uint32_t token = x[0];
#pragma unroll
        for (int i = 1; i < TOKENS; ++i) {
            token = n == i ? x[i] : token;
        }
        const Floats8 sums = half_rows<Decoder>(to.weights(), to.at + n * shape.row_bytes, token, shape.cols);
        if (n < TOKENS) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                to.product(shape, n, owned_row(e, lane)) = sums[e];
            }
        }
    }
};

// `few_halves` for up to 16 tokens, a wave's columns.
template <WholeRows Arch, typename Decoder, int MOST>
__device__ __forceinline__ void few_halves(const FewTile& tile, const unsigned* x_rows, float* out, int rows,
                                           int cols) {
    static_assert(MOST <= 16, "a wave's columns");
    const uint32_t lane = threadIdx.x % 32, n = lane % 16, bytes = cols * sizeof(__half);
    const uint32_t stride = few_stride(bytes, 0), row_bytes = cols / 256 * Decoder::BYTES;
    const int count = tile.count, first_row = 16 * (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    stage_rows<Arch>(Decoder::TABLES, tile.x, bytes, x_rows + tile.first, count, stride);
    fill_tables<Decoder>();
    __syncthreads();
    if (first_row >= rows) {
        return;
    }
    const uint32_t token = Decoder::TABLES + (n < count ? n : 0) * stride;
    const Floats8 sums = half_rows<Decoder>(tile.w, min(first_row + static_cast<int>(n), rows - 1) * row_bytes, token, cols);
    if (n < count) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = first_row + owned_row(e, lane);
            if (r < rows) {
                out[static_cast<size_t>(tile.to + n) * rows + r] = sums[e];
            }
        }
    }
}
