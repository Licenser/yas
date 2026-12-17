// Floats rounded to f16, as the tensor cores read them.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>

// The bits of the f16 nearest `x`.
__device__ __forceinline__ uint16_t f2h(float x) { return __half_as_ushort(__float2half_rn(x)); }

// The bits of the f16 nearest each of two floats, `lo` in the low half.
__device__ __forceinline__ uint32_t pack_halves(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&pair);
}
