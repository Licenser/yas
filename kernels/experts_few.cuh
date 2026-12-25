// Products of a prompt's experts with the few tokens that picked each. A block takes rows of one matrix and stages that
// matrix's tokens alone, so a launch holds any number of matrices, of any types.

#pragma once

#include "spread_halves.cuh"

// A matrix with tokens of its own: its products with the rows of `x` that the launch's list names in the `count` places
// from `first` on, into the rows of products from `to` on. `type` is its type's place in the crate's `WeightType::ALL`.
struct FewTile {
    const uint8_t* w;
    const uint8_t* x;
    uint32_t to, first, count, type;
};

// `Levels` in the place of a decoder of `spread.cuh`, with the minimums of the types that have them.
template <typename Levels>
struct FromLevels : NoTables<Levels> {
    using Of = Levels;
    static constexpr int SCALES = 64 / Levels::SCALE;
    __device__ __forceinline__ static uint32_t row_bytes(uint32_t cols) {
        return cols / Levels::VALUES * sizeof(typename Levels::Block);
    }
    // The levels, scales and minimums of the 64 columns `chunk` of the row `row` bytes into `w`.
    __device__ __forceinline__ static void levels(const uint8_t* w, uint32_t row, uint32_t chunk, uint32_t,
                                                  uint32_t (&q)[16], float (&d)[SCALES], float (&m)[SCALES]) {
        Levels::decode(reinterpret_cast<const typename Levels::Block*>(w + row), 64 * chunk,
                       reinterpret_cast<int(&)[16]>(q), d, m);
    }
};

// A decoder of `spread.cuh` with tables, for types without minimums.
template <typename Decoder>
struct FromTables : Decoder {
    struct Of {
        static constexpr bool MINIMUMS = false;
        static constexpr int SCALE = 64 / Decoder::SCALES;
    };
    __device__ __forceinline__ static uint32_t row_bytes(uint32_t cols) { return cols / 256 * Decoder::BYTES; }
    __device__ __forceinline__ static void levels(const uint8_t* w, uint32_t row, uint32_t chunk, uint32_t positive,
                                                  uint32_t (&q)[16], float (&d)[Decoder::SCALES],
                                                  float (&)[Decoder::SCALES]) {
        Scaled<Decoder>::scaled(w, row + (chunk >> 2) * Decoder::BYTES, chunk & 3, positive, q, d);
    }
};

// Fills the start of a block's shared memory with the tables of `Decoder` .
template <typename Decoder>
__device__ __forceinline__ void fill_tables() {
    if constexpr (Decoder::WORDS > 0) {
        for (uint32_t i = threadIdx.x; i < Decoder::WORDS; i += blockDim.x) {
            Decoder::fill(i, static_cast<const uint32_t*>(Decoder::grid())[i]);
        }
        Decoder::fill_signs();
    }
}

// Bytes between rows of tokens of `bytes` bytes, with `more` of their own: each starts 16 bytes further into the banks.
__device__ __forceinline__ uint32_t few_stride(uint32_t bytes, uint32_t more) {
    return (bytes + more + 127) / 128 * 128 + 16;
}

// Copies the `count` rows of `bytes` bytes of `x` that `named` names to `at` in the shared memory, `stride` apart.
template <Architecture Arch>
__device__ __forceinline__ void stage_rows(uint32_t at, const uint8_t* x, uint32_t bytes, const unsigned* named,
                                           uint32_t count, uint32_t stride) {
    __builtin_assume(__isGlobal(x));
    __builtin_assume(__isGlobal(named));
    const uint32_t quads = bytes / 16;
    for (uint32_t i = threadIdx.x; i < count * quads; i += blockDim.x) {
        const uint32_t r = i / quads, from = 16 * (i - r * quads);
        Arch::copy_16(spread_shared + at + r * stride + from, x + static_cast<size_t>(named[r]) * bytes + from, 16);
    }
}

// How a warp adds up 16 rows' products with eight tokens, in the order of `AsTiles` : a row's scale and minimum to each
// group of columns.
template <typename Decoder>
struct FewSums {
    using Of = typename Decoder::Of;
    static constexpr int SCALES = 64 / Of::SCALE;
    using Scale = float2;
    __device__ __forceinline__ static void decode(const uint8_t* w, uint32_t row, uint32_t chunk, uint32_t positive,
                                                  uint32_t (&q)[16], Scale (&scales)[SCALES]) {
        float d[SCALES], m[SCALES];
        Decoder::levels(w, row, chunk, positive, q, d, m);
#pragma unroll
        for (int h = 0; h < SCALES; ++h) {
            scales[h] = make_float2(d[h], Of::MINIMUMS ? m[h] : 0.0f);
        }
    }
    float sums[4] = {};
    // Adds the products `c` of rows g and g + 8 with tokens 2t and 2t + 1 over a group's columns: `row` scales the
    // rows, `x` the tokens, whose sums there are `totals`.
    __device__ __forceinline__ void add(const int (&c)[4], const Scale (&row)[2], const float (&x)[2],
                                        const float (&totals)[2]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sums[i] = fmaf(static_cast<float>(c[i]) * x[i % 2], row[i / 2].x, sums[i]);
            if constexpr (Of::MINIMUMS) {
                sums[i] = fmaf(-totals[i % 2], row[i / 2].y, sums[i]);
            }
        }
    }
};

// Block of a warp to 16 rows: the products of the tile's rows with its tokens' int8 rows, as the grouped int8 kernels
// give them. A warp decodes CHUNKS * 64 columns of its rows at a time into shared memory of its own and multiplies them
// with all the tokens on the tensor cores, the rows the left operand; its next columns are on their way meanwhile.
// A function of its own, so that a kernel of many types holds the registers of one.
template <Architecture Arch, typename Decoder, int MOST, int CHUNKS>
__device__ __noinline__ void few_warps(const FewTile& tile, const unsigned* x_rows, float* out, int rows, int cols) {
    using Of = typename Decoder::Of;
    using Sum = FewSums<Decoder>;
    using Scale = typename Sum::Scale;
    // Rows whose chunks a warp decodes at once, and how often it does.
    constexpr int SCALES = Sum::SCALES, DECODED = 32 / CHUNKS, ROUNDS = 16 / DECODED;
    constexpr uint32_t LEVELS = 16 * 64 * CHUNKS, STEP = LEVELS + 16 * CHUNKS * SCALES * sizeof(Scale);
    const int count = tile.count, warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, t = lane % 4, first_row = 16 * (blockIdx.x * warps + warp), chunks = cols / 64;
    const uint32_t bytes = static_cast<uint32_t>(int8_row_bytes(cols));
    const uint32_t stride = few_stride(bytes, ADDED<Of> ? cols / 4 : 0);
    const uint32_t mine = Decoder::TABLES + warp * STEP, tokens_at = Decoder::TABLES + warps * STEP;
    const uint32_t positive_at = tokens_at + count * stride;
    stage_rows<Arch>(tokens_at, tile.x, bytes, x_rows + tile.first, count, stride);
    fill_tables<Decoder>();
    if (Decoder::WORDS > 0 && threadIdx.x == 0) {
        shared_at<uint32_t>(positive_at) = Decoder::POSITIVE;
    }
    Arch::copies_landed();
    __syncthreads();
    if constexpr (ADDED<Of>) {
        // The sums of a token's 16 levels each times their scale.
        const uint32_t sums = cols / 16;
        for (uint32_t i = threadIdx.x; i < count * sums; i += blockDim.x) {
            const uint32_t at = tokens_at + i / sums * stride, h = i % sums;
            const int4 four = shared_at<int4>(at + 16 * h);
            constexpr int ONES = 0x01010101;
            const int total = __dp4a(four.x, ONES, __dp4a(four.y, ONES, __dp4a(four.z, ONES, __dp4a(four.w, ONES, 0))));
            const float scale = shared_at<float>(at + cols + 4 * (h / 2));
            shared_at<float>(at + bytes + 4 * h) = static_cast<float>(total) * scale;
        }
        __syncthreads();
    }
    if (first_row >= rows) {
        return;
    }
    const uint32_t positive = Decoder::WORDS > 0 ? shared_at<uint32_t>(positive_at) : 0;
    const uint8_t* w = tile.w;
    __builtin_assume(__isGlobal(w));
    const int part = lane % CHUNKS;
    uint32_t at[ROUNDS];
    uint32_t q[ROUNDS][16];
    Scale scales[ROUNDS][SCALES];
    const auto decode = [&](int first) {
#pragma unroll
        for (int k = 0; k < ROUNDS; ++k) {
            Sum::decode(w, at[k], min(first + part, chunks - 1), positive, q[k], scales[k]);
        }
    };
#pragma unroll
    for (int k = 0; k < ROUNDS; ++k) {
        at[k] = min(first_row + k * DECODED + lane / CHUNKS, rows - 1) * Decoder::row_bytes(cols);
    }
    constexpr int TILES = MOST / 8;
    Sum sums[TILES];
    decode(0);
#pragma unroll 1
    for (int first = 0; first < chunks; first += CHUNKS) {
#pragma unroll
        for (int k = 0; k < ROUNDS; ++k) {
            const int r = k * DECODED + lane / CHUNKS;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                shared_at<uint4>(mine + r * 64 * CHUNKS + 16 * ((4 * part + c) ^ (r % 8))) =
                    make_uint4(q[k][4 * c], q[k][4 * c + 1], q[k][4 * c + 2], q[k][4 * c + 3]);
            }
#pragma unroll
            for (int h = 0; h < SCALES; ++h) {
                shared_at<Scale>(mine + LEVELS + 8 * ((r * CHUNKS + part) * SCALES + h)) = scales[k][h];
            }
        }
        __syncwarp();
        if (first + CHUNKS < chunks) {
            decode(first + CHUNKS);
        }
#pragma unroll
        for (int p = 0; p < CHUNKS; ++p) {
            if (p >= 2 && first + p >= chunks) {
                break;
            }
            uint32_t a[2][4];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                Arch::ldmatrix_x4(a[k], spread_shared + mine + lane % 16 * 64 * CHUNKS +
                                            16 * ((4 * p + 2 * k + lane / 16) ^ (lane % 8)));
            }
            Scale row[SCALES][2];
#pragma unroll
            for (int h = 0; h < SCALES; ++h) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    row[h][i] = shared_at<Scale>(mine + LEVELS + 8 * (((g + 8 * i) * CHUNKS + p) * SCALES + h));
                }
            }
            const uint32_t col = 64 * (first + p);
#pragma unroll
            for (int n = 0; n < TILES; ++n) {
                if (8 * n >= count) {
                    break;
                }
                const auto token_at = [&](int token) { return tokens_at + (token < count ? token : 0) * stride; };
                uint32_t b[4];
                Arch::ldmatrix_x4(b, spread_shared + token_at(8 * n + lane % 8) + col + 16 * (lane / 8));
                float2 x_scale[2], x_sum[2][SCALES / 2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t of = token_at(8 * n + 2 * t + j) + cols;
                    x_scale[j] = shared_at<float2>(of + col / 8);
                    if constexpr (SUMMED<Of>) {
                        x_sum[j][0] = shared_at<float2>(of + cols / 8 + col / 8);
                    }
                    if constexpr (ADDED<Of>) {
                        const float4 four = shared_at<float4>(of + cols / 4 + col / 4);
                        x_sum[j][0] = make_float2(four.x, four.y);
                        x_sum[j][SCALES / 2 - 1] = make_float2(four.z, four.w);
                    }
                }
#pragma unroll
                for (int h = 0; h < SCALES; ++h) {
                    int c[4];
                    if constexpr (SCALES == 2) {
                        Arch::mma_k32(c, a[h], {b[2 * h], b[2 * h + 1]});
                    } else {
                        Arch::mma_k16(c, {a[h / 2][2 * (h % 2)], a[h / 2][2 * (h % 2) + 1], 0, 0}, {b[h], 0});
                    }
                    const auto of_group = [&](const float2& two, int at) { return at % 2 == 0 ? two.x : two.y; };
                    const float x[2] = {of_group(x_scale[0], 2 * h / SCALES), of_group(x_scale[1], 2 * h / SCALES)};
                    const int four = h / 2 * (SCALES / 4);
                    const float totals[2] = {Of::MINIMUMS ? of_group(x_sum[0][four], h) : 0.0f,
                                             Of::MINIMUMS ? of_group(x_sum[1][four], h) : 0.0f};
                    sums[n].add(c, row[h], x, totals);
                }
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int n = 0; n < TILES; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = 8 * n + 2 * t + i % 2, r = first_row + g + 8 * (i / 2);
            if (token < count && r < rows) {
                out[static_cast<size_t>(tile.to + token) * rows + r] = sums[n].sums[i];
            }
        }
    }
}

// Block of a warp to 16 rows: the products of the tile's rows with its tokens' f16 rows, as the grouped f16 kernels
// give them, a multiple of 256 columns. Each lane loads a chunk of two rows' blocks, and the four lanes of those rows
// give one another its words, from which each decodes its fragment of the rows, the tensor cores' left operand.
template <Architecture Arch, typename Decoder, int MOST>
__device__ __forceinline__ void few_halves(const FewTile& tile, const unsigned* x_rows, float* out, int rows,
                                           int cols) {
    using Int8 = typename Decoder::Int8;
    constexpr int TILES = MOST / 8;
    const uint32_t lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, bytes = cols * sizeof(__half);
    const uint32_t stride = few_stride(bytes, 0), row_bytes = cols / 256 * Decoder::BYTES;
    const int count = tile.count, first_row = 16 * (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    stage_rows<Arch>(Decoder::TABLES, tile.x, bytes, x_rows + tile.first, count, stride);
    fill_tables<Decoder>();
    Arch::copies_landed();
    __syncthreads();
    if (first_row >= rows) {
        return;
    }
    const uint8_t* w = tile.w;
    __builtin_assume(__isGlobal(w));
    uint32_t at[2];
    float sums[TILES][4] = {};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        at[r] = min(first_row + static_cast<int>(g) + 8 * r, rows - 1) * row_bytes;
    }
    uint32_t token = Decoder::TABLES + 4 * t;
#pragma unroll 1
    for (int col = 0; col < cols; col += 256, token += 512) {
        uint32_t held[2][Decoder::HELD];
        __half2 d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const typename Int8::Chunk chunk = Int8::load(w, at[r], t);
            Decoder::hold(chunk, at[r], held[r]);
            d[r] = __half2half2(__ushort_as_half(chunk.d));
            at[r] += Decoder::BYTES;
        }
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            uint32_t h[2][4][2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                uint32_t its[Decoder::HELD];
#pragma unroll
                for (int i = 0; i < Decoder::HELD; ++i) {
                    its[i] = __shfl_sync(0xffffffffu, held[r][i], part, 4);
                }
                Decoder::pairs(its, d[r], t, h[r]);
            }
#pragma unroll
            for (int n = 0; n < TILES; ++n) {
                if (8 * n >= count) {
                    break;
                }
                const uint32_t its = token + (8 * n + g < count ? 8 * n + g : 0) * stride + 128 * part;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a[4] = {h[0][i][0], h[1][i][0], h[0][i][1], h[1][i][1]};
                    const uint32_t from = its + 32 * i;
                    Arch::mma_f16(sums[n], a, shared_at<uint32_t>(from), shared_at<uint32_t>(from + 16));
                }
            }
        }
    }
#pragma unroll
    for (int n = 0; n < TILES; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = 8 * n + 2 * t + i % 2, r = first_row + g + 8 * (i / 2);
            if (at < count && r < rows) {
                out[static_cast<size_t>(tile.to + at) * rows + r] = sums[n][i];
            }
        }
    }
}

// A type of the int8 kernels: its place in the crate's `WeightType::ALL` and its decoder.
template <int AT, typename Levels>
struct FewOf {
    static constexpr uint32_t PLACE = AT;
    using Decoder = FromLevels<Levels>;
};
template <int AT, typename Tables>
struct FewTables {
    static constexpr uint32_t PLACE = AT;
    using Decoder = FromTables<Tables>;
};

// Tile `blockIdx.y` of `tiles`, of one of the types that follow, with up to `MOST` tokens, whose rows the list `x_rows`
// names, in steps of `COLUMNS` columns. The bounds leave a thread 128 registers, so that two blocks of 256 run at once.
#define EXPERTS_FEW(Arch, COLUMNS, MOST, ...)                                                                      \
    extern "C" __global__ void __launch_bounds__(512, 1) int8_experts_few_##COLUMNS(                               \
        const FewTile* tiles, const unsigned* x_rows, float* out, int rows, int cols) {                            \
        const auto run = [&]<typename... Types>(const FewTile& tile) {                                             \
            ((tile.type == Types::PLACE                                                                            \
                  ? few_warps<Arch, typename Types::Decoder, MOST, COLUMNS / 64>(tile, x_rows, out, rows, cols)    \
                  : void()),                                                                                       \
             ...);                                                                                                 \
        };                                                                                                         \
        run.template operator()<__VA_ARGS__>(tiles[blockIdx.y]);                                                   \
    }

// The same with up to 16 f16 tokens.
#define HALF_EXPERTS_FEW(Arch, name, Decoder)                                                                      \
    extern "C" __global__ void __launch_bounds__(512, 1) half_experts_few_##name(                                  \
        const FewTile* tiles, const unsigned* x_rows, float* out, int rows, int cols) {                            \
        few_halves<Arch, Decoder, 16>(tiles[blockIdx.y], x_rows, out, rows, cols);                                 \
    }
