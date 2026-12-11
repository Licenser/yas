// Products of a matrix with tokens: a warp per row, each lane taking every 32nd column.

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

// The sum of `value` over the warp's lanes, in every lane.
__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// A bfloat16 is the top half of an f32.
__device__ __forceinline__ float from_bf16(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// Tokens a warp multiplies its row with at once, each value decoded once for all of them.
constexpr int TOKENS = 8;

// Adds the products of a run of decoded values with a token's inputs at the same columns to `sum`.
template <int RUN>
__device__ __forceinline__ void accumulate(float& sum, const float (&w)[RUN], const float* inputs) {
    if constexpr (RUN % 4 == 0) {
        // A run starts at a multiple of its length, so its inputs are 16-byte aligned.
        const float4* quads = reinterpret_cast<const float4*>(inputs);
#pragma unroll
        for (int k = 0; k < RUN / 4; ++k) {
            const float4 in = quads[k];
            sum += w[4 * k] * in.x;
            sum += w[4 * k + 1] * in.y;
            sum += w[4 * k + 2] * in.z;
            sum += w[4 * k + 3] * in.w;
        }
    } else {
#pragma unroll
        for (int k = 0; k < RUN; ++k) {
            sum += w[k] * inputs[k];
        }
    }
}

// Writes `N` tokens' products with this warp's row; each lane decodes `RUN` consecutive values at
// a time with `decode(col, w)`. `N` is known when compiling, so the sums stay in registers.
template <int N, int RUN, typename Decode>
__device__ __forceinline__ void some_products(Decode decode, int row, const float* x, float* out,
                                              int rows, int cols) {
    const int lane = threadIdx.x % 32;
    float sums[N] = {};
    for (int col = RUN * lane; col < cols; col += 32 * RUN) {
        float w[RUN];
        decode(col, w);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            accumulate<RUN>(sums[t], w, x + static_cast<size_t>(t) * cols + col);
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const float sum = warp_sum(sums[t]);
        if (lane == 0) {
            out[static_cast<size_t>(t) * rows + row] = sum;
        }
    }
}

// Writes `count` tokens' products, `count` from 1 to `N`.
template <int N, int RUN, typename Decode>
__device__ __forceinline__ void counted_products(int count, Decode decode, int row,
                                                 const float* x, float* out, int rows, int cols) {
    if constexpr (N > 1) {
        if (count < N) {
            counted_products<N - 1, RUN>(count, decode, row, x, out, rows, cols);
            return;
        }
    }
    some_products<N, RUN>(decode, row, x, out, rows, cols);
}

// Writes each token's product with this warp's row into `out`, a token's outputs after another's;
// `decode(col, w)` decodes the `RUN` values of the row from column `col`, which `cols` holds whole.
// The blocks along the grid's second dimension share the tokens, whole groups of `TOKENS` each.
template <int RUN, typename Decode>
__device__ void products(Decode decode, int row, const float* x, float* out, int rows, int cols,
                         int tokens) {
    if (tokens == 1) {
        some_products<1, RUN>(decode, row, x, out, rows, cols);
        return;
    }
    const int groups = (tokens + TOKENS - 1) / TOKENS;
    const int share = (groups + gridDim.y - 1) / gridDim.y * TOKENS;
    const int begin = blockIdx.y * share, end = min(tokens, begin + share);
    for (int first = begin; first < end; first += TOKENS) {
        counted_products<TOKENS, RUN>(min(TOKENS, end - first), decode, row,
                                      x + static_cast<size_t>(first) * cols,
                                      out + static_cast<size_t>(first) * rows, rows, cols);
    }
}

// Eight bytes from `at`, which is 2-byte aligned.
__device__ __forceinline__ void eight_bytes(const uint8_t* at, uint8_t (&bytes)[8]) {
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(at);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint16_t pair = pairs[k];
        bytes[2 * k] = pair & 0xFF;
        bytes[2 * k + 1] = pair >> 8;
    }
}

// Threads in a block, a warp per row; the host launches blocks of `ROWS_PER_BLOCK` warps.
constexpr int THREADS = 256;

// Four blocks fit on a multiprocessor at 64 registers a thread, which keeps enough rows in flight.
#define FOUR_BLOCKS __launch_bounds__(THREADS, 4)

// The row this warp computes.
__device__ __forceinline__ int warp_row() {
    return blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
}

extern "C" __global__ void FOUR_BLOCKS matrix_f32(const float* w, const float* x, float* out, int rows,
                                      int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const float* values = w + static_cast<size_t>(row) * cols;
    products<1>([=](int col, float (&run)[1]) { run[0] = values[col]; }, row, x, out, rows, cols,
                tokens);
}

extern "C" __global__ void FOUR_BLOCKS matrix_bf16(const uint16_t* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const uint16_t* values = w + static_cast<size_t>(row) * cols;
    products<1>([=](int col, float (&run)[1]) { run[0] = from_bf16(values[col]); }, row, x, out,
                rows, cols, tokens);
}

// Tokens and rows of a block of the tiled kernels, and the columns they take a step.
constexpr int TILE_TOKENS = 128, TILE_ROWS = 64, TILE_COLS = 32;

// Writes the products of 64 rows with 128 tokens, a block of 256 threads each taking 8 tokens of
// 4 rows; `load(row, col, v)` decodes 8 values of a row, from a column that is a multiple of 8.
template <typename Load>
__device__ __forceinline__ void tiled_products(Load load, const float* x, float* out, int rows, int cols,
                                               int tokens) {
    // A step's columns of the tokens and the rows, transposed; the padding spreads the stores' banks.
    __shared__ __align__(16) float xs[TILE_COLS][TILE_TOKENS + 4], ws[TILE_COLS][TILE_ROWS + 4];
    const int first_row = blockIdx.x * TILE_ROWS, first_token = blockIdx.y * TILE_TOKENS;
    const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    float acc[8][4] = {};
    for (int k0 = 0; k0 < cols; k0 += TILE_COLS) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = tid / 8 + 32 * i, c = (tid % 8) * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (first_token + t < tokens) {
                v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(first_token + t) * cols + k0 + c);
            }
            xs[c][t] = v.x;
            xs[c + 1][t] = v.y;
            xs[c + 2][t] = v.z;
            xs[c + 3][t] = v.w;
        }
        {
            const int r = tid / 4, c = (tid % 4) * 8;
            float v[8];
            // A row past the matrix loads its last row, and its products are never written.
            load(min(first_row + r, rows - 1), k0 + c, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ws[c + j][r] = v[j];
            }
        }
        __syncthreads();
        // A sum of its own for each step keeps each chain of roundings as short as a warp's.
        float part[8][4] = {};
#pragma unroll
        for (int k = 0; k < TILE_COLS; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k][ty * 8]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k][ty * 8 + 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tx * 4]);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float w[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    part[i][j] = fmaf(a[i], w[j], part[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] += part[i][j];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = first_token + ty * 8 + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = first_row + tx * 4 + j;
            if (token < tokens && row < rows) {
                out[static_cast<size_t>(token) * rows + row] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) tiled_f32(const float* w, const float* x, float* out, int rows,
                                                            int cols, int tokens) {
    const auto load = [=](int row, int col, float (&v)[8]) {
        const float4* at = reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * cols + col);
        const float4 a = at[0], b = at[1];
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    };
    tiled_products(load, x, out, rows, cols, tokens);
}

extern "C" __global__ void __launch_bounds__(256) tiled_bf16(const uint16_t* w, const float* x, float* out,
                                                             int rows, int cols, int tokens) {
    const auto load = [=](int row, int col, float (&v)[8]) {
        const uint4 q = *reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols + col);
        const uint32_t pairs[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = __uint_as_float(pairs[i] << 16);
            v[2 * i + 1] = __uint_as_float(pairs[i] & 0xFFFF0000u);
        }
    };
    tiled_products(load, x, out, rows, cols, tokens);
}

// 32 values: a scale, then each value's level.
struct BlockQ8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "a Q8_0 block is 34 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_q8_0(const BlockQ8_0* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ8_0* blocks = w + static_cast<size_t>(row) * (cols / 32);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockQ8_0& block = blocks[col / 32];
            uint8_t levels[8];
            eight_bytes(reinterpret_cast<const uint8_t*>(block.qs) + col % 32, levels);
            const float d = __half2float(block.d);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                run[k] = d * static_cast<int8_t>(levels[k]);
            }
        },
        row, x, out, rows, cols, tokens);
}

// 256 values in 8 sub-blocks of 32: scales, mins, and each value's low 4 bits and fifth bit.
struct BlockQ5_K {
    __half d;
    __half dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176, "a Q5_K block is 176 bytes");

// The 6-bit scale and min of sub-block `j` of a K-quant super-block.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& scale, int& min) {
    if (j < 4) {
        scale = q[j] & 63;
        min = q[j + 4] & 63;
    } else {
        scale = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Values `v` to `v + 7` of a Q5_K block: sub-blocks pair up, the first taking low nibbles, the
// second high.
__device__ __forceinline__ void q5_k(const BlockQ5_K& block, int v, float (&run)[8]) {
    const int pair = v / 64, high = (v / 32) % 2, l = v % 32;
    uint8_t lows[8], fifths[8];
    eight_bytes(block.qs + 32 * pair + l, lows);
    eight_bytes(block.qh + l, fifths);
    int scale, min;
    scale_min_k4(2 * pair + high, block.scales, scale, min);
    const float d = __half2float(block.d) * scale;
    const float m = __half2float(block.dmin) * min;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int fifth = (fifths[k] >> (2 * pair + high)) & 1;
        const int level = (high ? lows[k] >> 4 : lows[k] & 0xF) + 16 * fifth;
        run[k] = d * level - m;
    }
}

// Bounded to 64 registers, it spills and loses a fifth of its speed on a single token.
extern "C" __global__ void matrix_q5_k(const BlockQ5_K* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ5_K* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>([=](int col, float (&run)[8]) { q5_k(blocks[col / 256], col % 256, run); }, row, x,
                out, rows, cols, tokens);
}

// 256 values in 16 sub-blocks of 16: each value's low 4 bits and high 2 bits, and scales.
struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    __half d;
};
static_assert(sizeof(BlockQ6_K) == 210, "a Q6_K block is 210 bytes");

// Values `v` to `v + 7` of a Q6_K block: each half's four quarters share bytes of low and high
// bits, and the eight share a scale.
__device__ __forceinline__ void q6_k(const BlockQ6_K& block, int v, float (&run)[8]) {
    const int half = v / 128, quarter = (v % 128) / 32, l = v % 32;
    uint8_t lows[8], highs[8];
    eight_bytes(block.ql + 64 * half + 32 * (quarter % 2) + l, lows);
    eight_bytes(block.qh + 32 * half + l, highs);
    const float d = __half2float(block.d) * block.scales[8 * half + l / 16 + 2 * quarter];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int high = (highs[k] >> (2 * quarter)) & 3;
        const int level = ((quarter < 2 ? lows[k] & 0xF : lows[k] >> 4) | (high << 4)) - 32;
        run[k] = d * level;
    }
}

extern "C" __global__ void FOUR_BLOCKS matrix_q6_k(const BlockQ6_K* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ6_K* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>([=](int col, float (&run)[8]) { q6_k(blocks[col / 256], col % 256, run); }, row, x,
                out, rows, cols, tokens);
}

// The IQ grids and sign patterns, filled from ggml's tables when the host loads the module.
__device__ uint8_t ksigns_iq2xs[128];
__device__ uint64_t iq2xxs_grid[256];
__device__ uint64_t iq2xs_grid[512];
__device__ uint64_t iq1s_grid[2048];

// Eight grid magnitudes times `scale`, each negated where its bit of `signs` is set.
__device__ __forceinline__ void signed_grid(float scale, uint64_t grid, uint8_t signs,
                                            float (&run)[8]) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float magnitude = scale * static_cast<float>((grid >> (8 * k)) & 0xFF);
        run[k] = (signs >> k) & 1 ? -magnitude : magnitude;
    }
}

// 256 values: a scale, then per 32 values four grid indices and a word of signs and sub-scale.
struct BlockIQ2_XXS {
    __half d;
    uint16_t qs[32];
};
static_assert(sizeof(BlockIQ2_XXS) == 66, "an IQ2_XXS block is 66 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_iq2_xxs(const BlockIQ2_XXS* w, const float* x,
                                                      float* out, int rows, int cols,
                                                      int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ2_XXS* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ2_XXS& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const uint16_t* q = block.qs + 4 * sub;
            const uint32_t signs = q[2] | static_cast<uint32_t>(q[3]) << 16;
            const float scale = __half2float(block.d) * (0.5f + (signs >> 28)) * 0.25f;
            const uint8_t index = (q[eighth / 2] >> (8 * (eighth % 2))) & 0xFF;
            signed_grid(scale, iq2xxs_grid[index], ksigns_iq2xs[(signs >> (7 * eighth)) & 127],
                        run);
        },
        row, x, out, rows, cols, tokens);
}

// 256 values: a scale, per 8 a 9-bit grid index and 7 sign bits, per 32 two 4-bit sub-scales.
struct BlockIQ2_XS {
    __half d;
    uint16_t qs[32];
    uint8_t scales[8];
};
static_assert(sizeof(BlockIQ2_XS) == 74, "an IQ2_XS block is 74 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_iq2_xs(const BlockIQ2_XS* w, const float* x,
                                                     float* out, int rows, int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ2_XS* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ2_XS& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const uint8_t scales = block.scales[sub];
            const int nibble = eighth < 2 ? scales & 0xF : scales >> 4;
            const float scale = __half2float(block.d) * (0.5f + nibble) * 0.25f;
            const uint16_t q = block.qs[4 * sub + eighth];
            signed_grid(scale, iq2xs_grid[q & 511], ksigns_iq2xs[q >> 9], run);
        },
        row, x, out, rows, cols, tokens);
}

// 256 values: 11-bit grid indices split over qs and qh; the scales' top nibbles hold the f16 scale.
struct BlockIQ1_M {
    uint8_t qs[32];
    uint8_t qh[16];
    uint16_t scales[4];
};
static_assert(sizeof(BlockIQ1_M) == 56, "an IQ1_M block is 56 bytes");

extern "C" __global__ void FOUR_BLOCKS matrix_iq1_m(const BlockIQ1_M* w, const float* x,
                                                    float* out, int rows, int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockIQ1_M* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products<8>(
        [=](int col, float (&run)[8]) {
            const BlockIQ1_M& block = blocks[col / 256];
            const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
            const uint16_t* sc = block.scales;
            const uint16_t bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) |
                                  ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
            const float d = __half2float(__ushort_as_half(bits));
            const int s = sc[sub / 2] >> (6 * (sub % 2));
            const float scale = d * (2 * ((s >> (3 * (eighth / 2))) & 7) + 1);
            const uint8_t high = block.qh[2 * sub + eighth / 2];
            const int shift = eighth % 2 ? 4 : 8;
            const int index = block.qs[4 * sub + eighth] | ((high << shift) & 0x700);
            const float delta = high & (eighth % 2 ? 0x80 : 0x08) ? -0.125f : 0.125f;
            const uint64_t grid = iq1s_grid[index];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                run[k] = scale * (static_cast<int8_t>((grid >> (8 * k)) & 0xFF) + delta);
            }
        },
        row, x, out, rows, cols, tokens);
}

// Int8 products of a chunk's tokens on the tensor cores, for GPUs of compute capability 8 and later.

// Bytes of a token's row of int8 values: `cols` values, then a scale and a sum for each 32 of them.
__host__ __device__ constexpr size_t int8_row_bytes(int cols) {
    return static_cast<size_t>(cols) + static_cast<size_t>(cols) / 32 * 2 * sizeof(float);
}

// Block (token, eight groups of 32 values), a warp a group: rounds the token's row of `cols` floats
// in `x` to int8 levels, each group scaled so its largest magnitude is 127, into its row of `out`,
// with each group's scale and the sum of the values its levels stand for.
extern "C" __global__ void __launch_bounds__(256) round_to_int8(uint8_t* out, const float* x, int cols) {
    const int group = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (group * 32 >= cols) {
        return;
    }
    const float value = x[static_cast<size_t>(blockIdx.x) * cols + group * 32 + lane];
    float amax = fabsf(value);
    for (int offset = 16; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float scale = amax / 127.0f;
    const int level = amax == 0.0f ? 0 : __float2int_rn(value / scale);
    uint8_t* row = out + static_cast<size_t>(blockIdx.x) * int8_row_bytes(cols);
    row[group * 32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(level));
    const float sum = warp_sum(static_cast<float>(level)) * scale;
    if (lane == 0) {
        float* scales = reinterpret_cast<float*>(row + cols);
        scales[group] = scale;
        scales[cols / 32 + group] = sum;
    }
}

// The four bytes of `grid` negated where their bits of `signs` are set.
__device__ __forceinline__ int signed_bytes(uint32_t grid, uint32_t signs) {
    const uint32_t mask = ((signs * 0x00204081u) & 0x01010101u) * 0xFFu;
    return static_cast<int>(__vsub4(grid ^ mask, mask));
}

// Each decoder gives the 64 levels of a row from column `col`, a multiple of 64, four to an int in
// `q`, with the scale of each `SCALE` of them in `d` and, where the type has them, minimums in `m`:
// value = d * level - m.

struct Iq2XxsLevels {
    using Block = BlockIQ2_XXS;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
        const Block& block = blocks[col / 256];
        const float scale = __half2float(block.d) * 0.25f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint16_t* words = block.qs + 4 * ((col % 256) / 32 + i);
            const uint32_t indices = words[0] | static_cast<uint32_t>(words[1]) << 16;
            const uint32_t signs = words[2] | static_cast<uint32_t>(words[3]) << 16;
            d[i] = scale * (0.5f + (signs >> 28));
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t grid = iq2xxs_grid[(indices >> (8 * l)) & 0xFF];
                const uint32_t sign = ksigns_iq2xs[(signs >> (7 * l)) & 127];
                q[8 * i + 2 * l] = signed_bytes(static_cast<uint32_t>(grid), sign & 0xF);
                q[8 * i + 2 * l + 1] = signed_bytes(static_cast<uint32_t>(grid >> 32), sign >> 4);
            }
        }
    }
};

struct Iq2XsLevels {
    using Block = BlockIQ2_XS;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = false;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        const Block& block = blocks[col / 256];
        const int sub = (col % 256) / 32;
        const float scale = __half2float(block.d) * 0.25f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint8_t nibbles = block.scales[sub + g / 2];
            d[g] = scale * (0.5f + (g % 2 ? nibbles >> 4 : nibbles & 0xF));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t word = block.qs[4 * sub + i];
            const uint64_t grid = iq2xs_grid[word & 511];
            const uint32_t sign = ksigns_iq2xs[word >> 9];
            q[2 * i] = signed_bytes(static_cast<uint32_t>(grid), sign & 0xF);
            q[2 * i + 1] = signed_bytes(static_cast<uint32_t>(grid >> 32), sign >> 4);
        }
    }
};

// Four grid values of -1, 0 or 1 times 8, plus `delta`, as bytes.
__device__ __forceinline__ int eightfold(uint32_t grid, int delta) {
    uint32_t bytes = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int level = 8 * static_cast<int8_t>((grid >> (8 * k)) & 0xFF) + delta;
        bytes |= static_cast<uint32_t>(level & 0xFF) << (8 * k);
    }
    return static_cast<int>(bytes);
}

// IQ1_M's levels are eight times the grid value plus its delta's sign, so they stay integers.
struct Iq1MLevels {
    using Block = BlockIQ1_M;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = false;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        // A block's bytes, 8-aligned as rows are whole blocks: this half's qs, its qh and the scales, a load each.
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(blocks + col / 256);
        const int first = (col % 256) / 32;
        const uint2 qs = *reinterpret_cast<const uint2*>(bytes + 4 * first);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(bytes + 32 + 2 * first);
        const uint2 sc = *reinterpret_cast<const uint2*>(bytes + 48);
        const uint32_t bits = (sc.x >> 12 & 0x000F) | (sc.x >> 24 & 0x00F0) | (sc.y >> 4 & 0x0F00) | (sc.y >> 16 & 0xF000);
        const float scale = __half2float(__ushort_as_half(static_cast<uint16_t>(bits))) * 0.125f;
        const uint32_t word = (first / 2 < 2 ? sc.x : sc.y) >> (16 * ((first / 2) % 2));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int s = word >> (6 * i);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                d[2 * i + h] = scale * (2 * ((s >> (3 * h)) & 7) + 1);
            }
            const uint32_t indices = i == 0 ? qs.x : qs.y;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t high = qh >> (8 * (2 * i + e / 2));
                const int index = (indices >> (8 * e) & 0xFF) | ((high << (e % 2 ? 4 : 8)) & 0x700);
                const int delta = high & (e % 2 ? 0x80 : 0x08) ? -1 : 1;
                const uint64_t grid = iq1s_grid[index];
                q[8 * i + 2 * e] = eightfold(static_cast<uint32_t>(grid), delta);
                q[8 * i + 2 * e + 1] = eightfold(static_cast<uint32_t>(grid >> 32), delta);
            }
        }
    }
};

struct Q5KLevels {
    using Block = BlockQ5_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = true;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&m)[2]) {
        // Blocks are 176 bytes, so 16-aligned: the scales, fifth bits and this pair's low bits, in wide loads.
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(blocks + col / 256);
        const int pair = (col % 256) / 64;
        const uint4 head = *reinterpret_cast<const uint4*>(bytes);
        const uint4 fifths[2] = {*reinterpret_cast<const uint4*>(bytes + 16), *reinterpret_cast<const uint4*>(bytes + 32)};
        const uint4 lows[2] = {*reinterpret_cast<const uint4*>(bytes + 48 + 32 * pair),
                               *reinterpret_cast<const uint4*>(bytes + 64 + 32 * pair)};
        const float dd = __half2float(__ushort_as_half(static_cast<uint16_t>(head.x)));
        const float dm = __half2float(__ushort_as_half(static_cast<uint16_t>(head.x >> 16)));
        const uint32_t sw[3] = {head.y, head.z, head.w};
        auto byte = [&](int k) { return static_cast<int>((sw[k / 4] >> (8 * (k % 4))) & 0xFF); };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = 2 * pair + i;
            int scale, min;
            if (j < 4) {
                scale = byte(j) & 63;
                min = byte(j + 4) & 63;
            } else {
                scale = (byte(j + 4) & 0xF) | ((byte(j - 4) >> 6) << 4);
                min = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4);
            }
            d[i] = dd * scale;
            m[i] = dm * min;
        }
        const uint32_t lw[8] = {lows[0].x, lows[0].y, lows[0].z, lows[0].w, lows[1].x, lows[1].y, lows[1].z, lows[1].w};
        const uint32_t fw[8] = {fifths[0].x, fifths[0].y, fifths[0].z, fifths[0].w,
                                fifths[1].x, fifths[1].y, fifths[1].z, fifths[1].w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t low = lw[k], fifth = fw[k];
            q[k] = static_cast<int>((low & 0x0F0F0F0Fu) | (((fifth >> (2 * pair)) & 0x01010101u) << 4));
            q[8 + k] =
                static_cast<int>(((low >> 4) & 0x0F0F0F0Fu) | (((fifth >> (2 * pair + 1)) & 0x01010101u) << 4));
        }
    }
};

// Four bytes from two 16-bit words, as blocks of an odd number of words align only to 2 bytes.
__device__ __forceinline__ uint32_t two_words(const uint16_t* words) {
    return words[0] | static_cast<uint32_t>(words[1]) << 16;
}

// Q6_K's levels less 32 fit in int8: each 64 of a block take the low or high nibbles of one half's
// low bits, with their two high bits.
struct Q6KLevels {
    using Block = BlockQ6_K;
    static constexpr int VALUES = 256;
    static constexpr int SCALE = 16;
    static constexpr bool MINIMUMS = false;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[4], float (&)[4]) {
        const Block& block = blocks[col / 256];
        const int part = (col % 256) / 64, half = part / 2, nibble = part % 2;
        const float scale = __half2float(block.d);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            d[g] = scale * block.scales[8 * half + g % 2 + 2 * (2 * nibble + g / 2)];
        }
        const uint16_t* lows = reinterpret_cast<const uint16_t*>(block.ql + 64 * half);
        const uint16_t* highs = reinterpret_cast<const uint16_t*>(block.qh + 32 * half);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t low = (two_words(lows + 16 * i + 2 * k) >> (4 * nibble)) & 0x0F0F0F0Fu;
                const uint32_t high = (two_words(highs + 2 * k) >> (2 * (2 * nibble + i))) & 0x03030303u;
                q[8 * i + k] = static_cast<int>(__vsub4(low | high << 4, 0x20202020u));
            }
        }
    }
};

// Q8_0's levels are its bytes, with a scale to each block of 32.
struct Q8_0Levels {
    using Block = BlockQ8_0;
    static constexpr int VALUES = 32;
    static constexpr int SCALE = 32;
    static constexpr bool MINIMUMS = false;
    __device__ static void decode(const Block* blocks, int col, int (&q)[16], float (&d)[2], float (&)[2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Block& block = blocks[col / 32 + i];
            d[i] = __half2float(block.d);
            const uint16_t* words = reinterpret_cast<const uint16_t*>(block.qs);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                q[8 * i + k] = static_cast<int>(two_words(words + 2 * k));
            }
        }
    }
};

#if __CUDA_ARCH__ >= 800
// Bytes between rows of 128 levels in shared memory: the padding spreads a warp's reads over the banks.
constexpr int TILE_STRIDE = 144;

// C = A B on the tensor cores: A 16 x 32 levels by row, B 32 x 8 by column.
__device__ __forceinline__ void mma_k32(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}

// C = A B on the tensor cores: A 16 x 16 levels by row, B 16 x 8 by column.
__device__ __forceinline__ void mma_k16(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(0));
}
#endif

// Block (128 rows, `TOKENS` tokens) of 8 warps: the products of the matrix's rows with the tokens'
// int8 rows in `x`, the rows `x_rows` names when given, 128 columns a step, into `out`, a token's
// outputs after another's. Each pair of
// threads decodes a row's 128 levels of the step; the warps then multiply the levels on the tensor
// cores, a scale's worth at a time, and add each product times its scales.
template <typename Levels, int TOKENS>
__device__ __forceinline__ void int8_products(const typename Levels::Block* w, const uint8_t* x,
                                              const unsigned* x_rows, float* out, int rows, int cols,
                                              int first_token, int count) {
#if __CUDA_ARCH__ >= 800
    constexpr int SCALE = Levels::SCALE, SCALES = 128 / SCALE, M_TILES = TOKENS == 32 ? 2 : 4,
                  N_TILES = TOKENS == 32 ? 2 : 4;
    constexpr bool MINIMUMS = Levels::MINIMUMS;
    __shared__ __align__(16) int8_t xq[TOKENS * TILE_STRIDE], wq[128 * TILE_STRIDE];
    __shared__ float x_scales[TOKENS][4], x_sums[MINIMUMS ? TOKENS : 1][4];
    __shared__ float w_scales[SCALES][128], w_minimums[MINIMUMS ? SCALES : 1][128];
    const int first_row = blockIdx.x * 128;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    // The tokens and rows of this warp's outputs.
    const int wm = TOKENS == 32 ? 0 : (warp / 4) * 64, wn = TOKENS == 32 ? warp * 16 : (warp % 4) * 32;
    const size_t row_bytes = int8_row_bytes(cols);
    auto x_row = [&](int token) { return x + (x_rows ? x_rows[token] : static_cast<size_t>(token)) * row_bytes; };
    const int decoded_row = threadIdx.x / 2, half = threadIdx.x % 2;
    const typename Levels::Block* blocks =
        w + static_cast<size_t>(min(first_row + decoded_row, rows - 1)) * (cols / Levels::VALUES);
    float acc[M_TILES][N_TILES][4] = {};
    for (int step = 0; step < cols / 128; ++step) {
        for (int i = threadIdx.x; i < TOKENS * 8; i += blockDim.x) {
            const int r = i / 8, chunk = i % 8;
            int4 values = make_int4(0, 0, 0, 0);
            if (r < count) {
                const uint8_t* row = x_row(first_token + r);
                values = *reinterpret_cast<const int4*>(row + step * 128 + chunk * 16);
            }
            *reinterpret_cast<int4*>(xq + r * TILE_STRIDE + chunk * 16) = values;
        }
        for (int r = threadIdx.x; r < TOKENS; r += blockDim.x) {
            const float* scales = reinterpret_cast<const float*>(x_row(first_token + min(r, count - 1)) + cols);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x_scales[r][k] = scales[step * 4 + k];
                if (MINIMUMS) {
                    x_sums[r][k] = scales[cols / 32 + step * 4 + k];
                }
            }
        }
        int q[16];
        float d[64 / SCALE], m[64 / SCALE];
        Levels::decode(blocks, step * 128 + half * 64, q, d, m);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<int4*>(wq + decoded_row * TILE_STRIDE + half * 64 + 16 * i) =
                make_int4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]);
        }
#pragma unroll
        for (int i = 0; i < 64 / SCALE; ++i) {
            w_scales[half * (64 / SCALE) + i][decoded_row] = d[i];
            if (MINIMUMS) {
                w_minimums[half * (64 / SCALE) + i][decoded_row] = m[i];
            }
        }
        __syncthreads();
        if (wm < count) {
#pragma unroll 1
            for (int h = 0; h < SCALES; ++h) {
                uint32_t b[N_TILES][2];
                float wd[N_TILES][2], wmin[N_TILES][2];
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int n = wn + nt * 8;
                    const int8_t* levels = wq + (n + g) * TILE_STRIDE + h * SCALE + 4 * t;
                    b[nt][0] = *reinterpret_cast<const uint32_t*>(levels);
                    b[nt][1] = SCALE == 32 ? *reinterpret_cast<const uint32_t*>(levels + 16) : 0;
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        wd[nt][e] = w_scales[h][n + 2 * t + e];
                        wmin[nt][e] = MINIMUMS ? w_minimums[h][n + 2 * t + e] : 0.0f;
                    }
                }
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r = wm + mt * 16 + g;
                    const int8_t* levels = xq + r * TILE_STRIDE + h * SCALE + 4 * t;
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t*>(levels);
                    a[1] = *reinterpret_cast<const uint32_t*>(levels + 8 * TILE_STRIDE);
                    a[2] = SCALE == 32 ? *reinterpret_cast<const uint32_t*>(levels + 16) : 0;
                    a[3] = SCALE == 32 ? *reinterpret_cast<const uint32_t*>(levels + 8 * TILE_STRIDE + 16) : 0;
                    float xd[2], xs[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        xd[i] = x_scales[r + 8 * i][h * SCALE / 32];
                        xs[i] = MINIMUMS ? x_sums[r + 8 * i][h * SCALE / 32] : 0.0f;
                    }
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        int c[4];
                        if (SCALE == 32) {
                            mma_k32(c, a, b[nt]);
                        } else {
                            mma_k16(c, a, b[nt]);
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float product = static_cast<float>(c[i]) * xd[i / 2];
                            acc[mt][nt][i] = fmaf(product, wd[nt][i % 2], acc[mt][nt][i]);
                            if (MINIMUMS) {
                                acc[mt][nt][i] = fmaf(-xs[i / 2], wmin[nt][i % 2], acc[mt][nt][i]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = wm + mt * 16 + g + 8 * (i / 2), n = first_row + wn + nt * 8 + 2 * t + i % 2;
                if (r < count && n < rows) {
                    out[static_cast<size_t>(first_token + r) * rows + n] = acc[mt][nt][i];
                }
            }
        }
    }
#endif
}

// Each tile of the grouped kernels is three ints: the matrix of `matrices`, its first token and its count;
// token `i` reads int8 row `x_rows[i]` of `x`, or row `i` without a list.
#define INT8_PRODUCTS(name, Levels)                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_##name(const Levels::Block* w, const uint8_t* x, float* out, int rows, int cols, int tokens) {      \
        const int first = blockIdx.y * 128;                                                                      \
        int8_products<Levels, 128>(w, x, nullptr, out, rows, cols, first, min(128, tokens - first));             \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_##name##_32(const Levels::Block* w, const uint8_t* x, float* out, int rows, int cols, int tokens) { \
        const int first = blockIdx.y * 32;                                                                       \
        int8_products<Levels, 32>(w, x, nullptr, out, rows, cols, first, min(32, tokens - first));               \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_grouped_##name(const Levels::Block* const* matrices, const int* tiles, const uint8_t* x,            \
                            const unsigned* x_rows, float* out, int rows, int cols) {                            \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        int8_products<Levels, 32>(matrices[tile[0]], x, x_rows, out, rows, cols, tile[1], tile[2]);              \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 2)                                                         \
        int8_grouped_##name##_128(const Levels::Block* const* matrices, const int* tiles, const uint8_t* x,       \
                                  const unsigned* x_rows, float* out, int rows, int cols) {                      \
        const int* tile = tiles + 3 * blockIdx.y;                                                                \
        int8_products<Levels, 128>(matrices[tile[0]], x, x_rows, out, rows, cols, tile[1], tile[2]);             \
    }

INT8_PRODUCTS(iq2_xxs, Iq2XxsLevels)
INT8_PRODUCTS(iq2_xs, Iq2XsLevels)
INT8_PRODUCTS(iq1_m, Iq1MLevels)
INT8_PRODUCTS(q5_k, Q5KLevels)
INT8_PRODUCTS(q6_k, Q6KLevels)
INT8_PRODUCTS(q8_0, Q8_0Levels)
