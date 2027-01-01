// CUDA's conversions of E4M3, the 8-bit float of four exponent bits and three mantissa bits, in steps on HIP.

#pragma once

#include "cuda_fp16.h"

enum __nv_fp8_interpretation_t { __NV_E4M3 = 0 };
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;

// The code nearest `x`, ties to even, past 448 that of 448.
HIP_DEVICE __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t, __nv_fp8_interpretation_t) {
    const unsigned sign = __float_as_uint(x) >> 24 & 0x80u;
    const float magnitude = fminf(fabsf(x), 448.0f);
    const unsigned bits = __float_as_uint(magnitude);
    // Below 2^-6 the codes count steps of 2^-9, above it they are an exponent and three bits.
    const unsigned small = static_cast<unsigned>(rintf(magnitude * 512.0f));
    const unsigned normal = ((bits + 0x7FFFFu + (bits >> 20 & 1u)) >> 20) - (120u << 3);
    const unsigned code = magnitude < 1.0f / 64.0f ? small : normal;
    return static_cast<__nv_fp8_storage_t>(sign | (x != x ? 0x7Fu : code));
}

HIP_DEVICE __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(float2 x, __nv_saturation_t most, __nv_fp8_interpretation_t as) {
    return static_cast<__nv_fp8x2_storage_t>(__nv_cvt_float_to_fp8(x.x, most, as) |
                                             __nv_cvt_float_to_fp8(x.y, most, as) << 8);
}

HIP_DEVICE __nv_fp8x2_storage_t __nv_cvt_halfraw2_to_fp8x2(__half2 x, __nv_saturation_t most,
                                                           __nv_fp8_interpretation_t as) {
    return __nv_cvt_float2_to_fp8x2(__half22float2(x), most, as);
}

// The value of a code.
HIP_DEVICE float hip_e4m3(unsigned code) {
    const unsigned magnitude = code & 0x7Fu;
    const float value = magnitude < 8 ? static_cast<float>(magnitude) / 512.0f
                                      : __uint_as_float((magnitude << 20) + (120u << 23));
    return copysignf(magnitude == 0x7Fu ? __uint_as_float(0x7FC00000u) : value, code & 0x80u ? -1.0f : 1.0f);
}

HIP_DEVICE __half2 __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t codes, __nv_fp8_interpretation_t) {
    return __floats2half2_rn(hip_e4m3(codes & 0xFFu), hip_e4m3(codes >> 8));
}
