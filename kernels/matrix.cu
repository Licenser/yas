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
