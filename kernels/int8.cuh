// Tokens' rows rounded to int8, as the int8 products read them.

#pragma once

#include <cstddef>
#include <cstdint>

#include "reduce.cuh"

// Bytes of a token's row of int8 values: `cols` values, then a scale and a sum for each 32 of them.
__host__ __device__ constexpr size_t int8_row_bytes(int cols) {
    return static_cast<size_t>(cols) + static_cast<size_t>(cols) / 32 * 2 * sizeof(float);
}

// A warp, lane `lane` holding `value`: rounds group `group` of the token's `row` of `cols` values to int8 levels,
// scaled so its largest magnitude is 127, with the group's scale and the sum of the values its levels stand for.
__device__ __forceinline__ void round_group(float value, uint8_t* row, int cols, int group, int lane) {
    float amax = fabsf(value);
    for (int offset = 16; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float scale = amax / 127.0f;
    const int level = amax == 0.0f ? 0 : __float2int_rn(value / scale);
    row[group * 32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(level));
    const float sum = warp_sum(static_cast<float>(level)) * scale;
    if (lane == 0) {
        float* scales = reinterpret_cast<float*>(row + cols);
        scales[group] = scale;
        scales[cols / 32 + group] = sum;
    }
}
