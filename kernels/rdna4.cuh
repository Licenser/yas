// The primitives in the instructions of RDNA 4 that RDNA 3 lacks: conversions of 8-bit floats, and products of them by
// WMMA.

#pragma once

#include "rdna3_tiles.cuh"

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__GFX12__)
#error "RDNA 4's kernels need a target of gfx12"
#endif

// E4M3 by RDNA 4's conversions. Encoding does not keep a value past 448 at 448, so `within` goes before it.
struct E4m3OnRdna4 {
    HIP_DEVICE static float within(float x) { return fminf(fmaxf(x, -FP8_MAX), FP8_MAX); }

    // The codes of the values nearest two floats, the first's in the low byte.
    HIP_DEVICE static __nv_fp8x2_storage_t codes(float2 x) {
#if defined(__GFX12__)
        return static_cast<__nv_fp8x2_storage_t>(__builtin_amdgcn_cvt_pk_fp8_f32(within(x.x), within(x.y), 0, 0));
#else
        return __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3);
#endif
    }
    HIP_DEVICE static __nv_fp8x2_storage_t codes(__half2 x) { return codes(__half22float2(x)); }

    // The values of two codes, that of the low byte first.
    HIP_DEVICE static float2 values(__nv_fp8x2_storage_t codes) {
#if defined(__GFX12__)
        const Floats2 two = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(codes), false);
        return make_float2(two[0], two[1]);
#else
        return make_float2(hip_e4m3(codes & 0xFFu), hip_e4m3(codes >> 8));
#endif
    }
    HIP_DEVICE static __half2 halves(__nv_fp8x2_storage_t codes) {
        const float2 two = values(codes);
        return __floats2half2_rn(two.x, two.y);
    }

    HIP_DEVICE static float nearest(float x) { return values(codes(make_float2(x, 0.0f))).x; }
    HIP_DEVICE static void round_eight(float (&x)[4][2], float scale, float inverse) {
#pragma unroll
        for (float(&two)[2] : x) {
            const float2 rounded = values(codes(make_float2(two[0] * inverse, two[1] * inverse)));
            two[0] = rounded.x * scale;
            two[1] = rounded.y * scale;
        }
    }
    HIP_DEVICE static unsigned code(float value) { return codes(make_float2(value, 0.0f)) & 0xFFu; }
    HIP_DEVICE static float value(unsigned code) { return values(static_cast<__nv_fp8x2_storage_t>(code)).x; }
    HIP_DEVICE static __half half(unsigned code) { return __float2half_rn(value(code)); }
};

struct Rdna4 : Rdna3 {
    using E4m3 = E4m3OnRdna4;
};

static_assert(E4m3Conversions<E4m3OnRdna4> && Architecture<Rdna4>);

// `sums` plus the products of 16 values in E4M3 a row, of which each half of the wave gives its 8.
HIP_DEVICE Floats8 wmma_fp8(Words2 a, Words2 b, const Floats8& sums) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12((Ints2)a, (Ints2)b, sums);
#else
    return sums;
#endif
}

// The same from whole rows.
HIP_DEVICE Floats8 wmma_fp8(Words4 a, Words4 b, const Floats8& sums) { return wmma_fp8(half_of(a), half_of(b), sums); }

// `sums` plus the products of 32 values a row, where a slice of tiles in f16 has 16: each half of the wave gives the 16
// values that `staged_halves` loads for it, 8 at a time.
HIP_DEVICE Floats8 wmma_fp8(Halves16 a, Halves16 b, const Floats8& sums) {
    const Words4 left = half_of((Words8)a), right = half_of((Words8)b);
    return wmma_fp8(left.hi, right.hi, wmma_fp8(left.lo, right.lo, sums));
}

// `sums` plus `products` times the scale of each of their rows and that of their column.
HIP_DEVICE Floats8 plus_scaled(Floats8 sums, const Floats8& products, const Floats8& of_rows, float of_column) {
    const Floats8 scaled = products * of_rows;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        sums[e] = fmaf(scaled[e], of_column, sums[e]);
    }
    return sums;
}

// The power of two that a byte 127 above its exponent stands for, 2^-127 that of 0.
HIP_DEVICE float power_of(uint32_t scale) { return __uint_as_float(max(scale << 23, 0x00400000u)); }
