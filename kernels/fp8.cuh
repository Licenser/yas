// E4M3, the 8-bit float of four exponent bits and three mantissa bits: magnitudes up to 448, in steps of 2^-9 below 2^-6.
// Its conversions in the steps that every architecture has, and in the instructions of compute capability 8.9 on.

#pragma once

#include <concepts>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

constexpr float FP8_MAX = 448.0f;

// 2 to the power of the ceiling of the logarithm of a positive normal `x`, read off its bits.
__device__ __forceinline__ float pow2_ceil(float x) {
    const unsigned bits = __float_as_uint(x);
    const unsigned up = (bits & 0x7fffffu) != 0 ? 1u : 0u;
    return __uint_as_float((((bits >> 23) & 0xffu) + up) << 23);
}

// One over a power of two `x`, read off its bits.
__device__ __forceinline__ float pow2_inverse(float x) { return __uint_as_float((254u << 23) - __float_as_uint(x)); }

// The conversions that an architecture names as its `E4m3`.
template <typename T>
concept E4m3Conversions = requires(float x, float (&eight)[4][2], float scale, float inverse, unsigned code) {
    // `x` as `nearest` takes it to give 448 past 448.
    { T::within(x) } -> std::same_as<float>;
    // The value nearest a float, ties to even.
    { T::nearest(x) } -> std::same_as<float>;
    // Rounds eight floats to `scale` times the values nearest them times `inverse`, within 448.
    T::round_eight(eight, scale, inverse);
    // The code of a value from 0 to 448 that E4M3 holds, and the value of such a code as an f32 and as an f16.
    { T::code(x) } -> std::same_as<unsigned>;
    { T::value(code) } -> std::same_as<float>;
    { T::half(code) } -> std::same_as<__half>;
};

struct E4m3InSteps {
    __device__ __forceinline__ static float within(float x) { return fminf(fmaxf(x, -FP8_MAX), FP8_MAX); }

    // Each case is computed and one picked, so that a warp does not diverge.
    __device__ __forceinline__ static float nearest(float x) {
        const float magnitude = fabsf(x);
        const unsigned bits = __float_as_uint(magnitude);
        const float normal = __uint_as_float((bits + 0x7ffffu + ((bits >> 20) & 1u)) & ~0xfffffu);
        // Below 2^-6 the steps are 2^-9, the spacing of floats from 2^14.
        const float subnormal = (magnitude + 16384.0f) - 16384.0f;
        const float rounded = magnitude >= FP8_MAX ? FP8_MAX : magnitude < 1.0f / 64.0f ? subnormal : normal;
        return copysignf(rounded, x);
    }

    __device__ __forceinline__ static void round_eight(float (&x)[4][2], float scale, float inverse) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float& value = x[k / 2][k % 2];
            value = nearest(within(value * inverse)) * scale;
        }
    }

    __device__ __forceinline__ static unsigned code(float value) {
        return value < 1.0f / 64.0f ? static_cast<unsigned>(512.0f * value)
                                    : (__float_as_uint(value) >> 20) - (120 << 3);
    }

    __device__ __forceinline__ static float value(unsigned code) {
        return code < 8 ? static_cast<float>(code) / 512.0f : __uint_as_float((code << 20) + (120u << 23));
    }

    __device__ __forceinline__ static __half half(unsigned code) {
        // A code after an f16's sign is 2^-8 of its value.
        return __hmul(__ushort_as_half(code << 7), __ushort_as_half(0x5C00));
    }
};

// NVIDIA's header has the instructions from compute capability 8.9 on and steps of its own before it, by which the tests
// run these kernels on other cards.
struct E4m3InHardware {
    // The conversion itself gives 448 past 448.
    __device__ __forceinline__ static float within(float x) { return x; }

    __device__ __forceinline__ static float nearest(float x) {
        return __half2float(__low2half(halves(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3))));
    }

    __device__ __forceinline__ static void round_eight(float (&x)[4][2], float scale, float inverse) {
#pragma unroll
        for (float(&two)[2] : x) {
            const float2 values = __half22float2(halves(codes(make_float2(two[0] * inverse, two[1] * inverse))));
            two[0] = values.x * scale;
            two[1] = values.y * scale;
        }
    }

    __device__ __forceinline__ static unsigned code(float value) {
        return __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
    }

    __device__ __forceinline__ static float value(unsigned code) { return __half2float(half(code)); }

    __device__ __forceinline__ static __half half(unsigned code) {
        return __low2half(halves(static_cast<__nv_fp8x2_storage_t>(code)));
    }

    // The codes of the values nearest two floats, the first's in the low byte.
    __device__ __forceinline__ static __nv_fp8x2_storage_t codes(float2 x) {
        return __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3);
    }

    // The codes of the values nearest two f16, the low half's in the low byte.
    __device__ __forceinline__ static __nv_fp8x2_storage_t codes(__half2 x) {
        return __nv_cvt_halfraw2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3);
    }

    // The values of two codes, that of the low byte first.
    __device__ __forceinline__ static __half2 halves(__nv_fp8x2_storage_t codes) {
        return __half2(__nv_cvt_fp8x2_to_halfraw2(codes, __NV_E4M3));
    }
};

static_assert(E4m3Conversions<E4m3InSteps> && E4m3Conversions<E4m3InHardware>);
