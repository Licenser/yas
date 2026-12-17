// Floats rounded to f16, as the tensor cores read them, and values written in either.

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

// Where a kernel writes the values a product reads: f16 where `half`, else floats.
struct Written {
    void* at;
    int half;

    // Writes `value` as value `i`.
    __device__ __forceinline__ void put(size_t i, float value) const {
        if (half) {
            static_cast<__half*>(at)[i] = __float2half_rn(value);
        } else {
            static_cast<float*>(at)[i] = value;
        }
    }

    // Writes `low` and `high` as the even value `i` and the one after it.
    __device__ __forceinline__ void put_pair(size_t i, float low, float high) const {
        if (half) {
            *reinterpret_cast<__half2*>(static_cast<__half*>(at) + i) = __floats2half2_rn(low, high);
        } else {
            *reinterpret_cast<float2*>(static_cast<float*>(at) + i) = make_float2(low, high);
        }
    }
};
