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

// Writes `N` tokens' products with this warp's row; `N` is known when compiling, so the sums stay
// in registers and the loop over columns unrolls.
template <int N, typename Row>
__device__ __forceinline__ void some_products(Row value, int row, const float* x, float* out,
                                              int rows, int cols) {
    const int lane = threadIdx.x % 32;
    float sums[N] = {};
    for (int col = lane; col < cols; col += 32) {
        const float w = value(col);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            sums[t] += w * x[static_cast<size_t>(t) * cols + col];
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
template <int N, typename Row>
__device__ __forceinline__ void counted_products(int count, Row value, int row, const float* x,
                                                 float* out, int rows, int cols) {
    if constexpr (N > 1) {
        if (count < N) {
            counted_products<N - 1>(count, value, row, x, out, rows, cols);
            return;
        }
    }
    some_products<N>(value, row, x, out, rows, cols);
}

// Writes each token's product with this warp's row into `out`, a token's outputs after another's;
// `value(col)` decodes the row's value in column `col`.
template <typename Row>
__device__ void products(Row value, int row, const float* x, float* out, int rows, int cols,
                         int tokens) {
    if (tokens == 1) {
        some_products<1>(value, row, x, out, rows, cols);
        return;
    }
    for (int first = 0; first < tokens; first += TOKENS) {
        counted_products<TOKENS>(min(TOKENS, tokens - first), value, row,
                                 x + static_cast<size_t>(first) * cols,
                                 out + static_cast<size_t>(first) * rows, rows, cols);
    }
}

// The row this warp computes.
__device__ __forceinline__ int warp_row() {
    return blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
}

extern "C" __global__ void matrix_f32(const float* w, const float* x, float* out, int rows,
                                      int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const float* values = w + static_cast<size_t>(row) * cols;
    products([=](int col) { return values[col]; }, row, x, out, rows, cols, tokens);
}

extern "C" __global__ void matrix_bf16(const uint16_t* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const uint16_t* values = w + static_cast<size_t>(row) * cols;
    products([=](int col) { return from_bf16(values[col]); }, row, x, out, rows, cols, tokens);
}

// 32 values: a scale, then each value's level.
struct BlockQ8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "a Q8_0 block is 34 bytes");

extern "C" __global__ void matrix_q8_0(const BlockQ8_0* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ8_0* blocks = w + static_cast<size_t>(row) * (cols / 32);
    products(
        [=](int col) {
            const BlockQ8_0& block = blocks[col / 32];
            return __half2float(block.d) * block.qs[col % 32];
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

// Value `v` of a Q5_K block: sub-blocks pair up, the first taking low nibbles, the second high.
__device__ __forceinline__ float q5_k(const BlockQ5_K& block, int v) {
    const int pair = v / 64, high = (v / 32) % 2, l = v % 32;
    const uint8_t low = block.qs[32 * pair + l];
    const int fifth = (block.qh[l] >> (2 * pair + high)) & 1;
    const int level = (high ? low >> 4 : low & 0xF) + 16 * fifth;
    int scale, min;
    scale_min_k4(2 * pair + high, block.scales, scale, min);
    const float d = __half2float(block.d) * scale;
    return d * level - __half2float(block.dmin) * min;
}

extern "C" __global__ void matrix_q5_k(const BlockQ5_K* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ5_K* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products([=](int col) { return q5_k(blocks[col / 256], col % 256); }, row, x, out, rows, cols,
             tokens);
}

// 256 values in 16 sub-blocks of 16: each value's low 4 bits and high 2 bits, and scales.
struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    __half d;
};
static_assert(sizeof(BlockQ6_K) == 210, "a Q6_K block is 210 bytes");

// Value `v` of a Q6_K block: each half's four quarters share bytes of low and high bits.
__device__ __forceinline__ float q6_k(const BlockQ6_K& block, int v) {
    const int half = v / 128, quarter = (v % 128) / 32, l = v % 32;
    const uint8_t low = block.ql[64 * half + 32 * (quarter % 2) + l];
    const int high = (block.qh[32 * half + l] >> (2 * quarter)) & 3;
    const int level = ((quarter < 2 ? low & 0xF : low >> 4) | (high << 4)) - 32;
    const int scale = block.scales[8 * half + l / 16 + 2 * quarter];
    return __half2float(block.d) * scale * level;
}

extern "C" __global__ void matrix_q6_k(const BlockQ6_K* w, const float* x, float* out, int rows,
                                       int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const BlockQ6_K* blocks = w + static_cast<size_t>(row) * (cols / 256);
    products([=](int col) { return q6_k(blocks[col / 256], col % 256); }, row, x, out, rows, cols,
             tokens);
}
