// Products of a matrix with tokens: a warp per row, each lane taking every 32nd column.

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

// Writes each token's product with this warp's row into `out`, a token's outputs after another's;
// `value(col)` decodes the row's value in column `col`.
template <typename Row>
__device__ void products(Row value, int row, const float* x, float* out, int rows, int cols,
                         int tokens) {
    const int lane = threadIdx.x % 32;
    for (int t = 0; t < tokens; ++t) {
        const float* token = x + static_cast<size_t>(t) * cols;
        float sum = 0.0f;
        for (int col = lane; col < cols; col += 32) {
            sum += value(col) * token[col];
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            out[static_cast<size_t>(t) * rows + row] = sum;
        }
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
