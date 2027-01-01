// AMD's instructions on an NVIDIA card, for checks of the RDNA kernels' logic: by the layouts that LLVM documents and the
// kernels assume, so a wrong assumption about these does not show here.
#pragma once
#include <cuda_fp16.h>
#include <sm_61_intrinsics.h>
#include <cstdint>
#include <type_traits>
#define HIP_DEVICE __device__ __forceinline__
#undef __noinline__
typedef uint32_t SiWords4 __attribute__((ext_vector_type(4)));
typedef int SiInts2 __attribute__((ext_vector_type(2)));
typedef int SiInts4 __attribute__((ext_vector_type(4)));
typedef int SiInts8 __attribute__((ext_vector_type(8)));
typedef float SiFloats2 __attribute__((ext_vector_type(2)));
typedef float SiFloats8 __attribute__((ext_vector_type(8)));
typedef _Float16 SiHalves8 __attribute__((ext_vector_type(8)));
typedef _Float16 SiHalves16 __attribute__((ext_vector_type(16)));

HIP_DEVICE int si_lane() { return threadIdx.x % 32; }
template <typename T> HIP_DEVICE T si_from(T value, int lane) {
    constexpr int WORDS = sizeof(T) / 4;
    uint32_t words[WORDS];
    __builtin_memcpy(words, &value, sizeof(T));
    for (int i = 0; i < WORDS; ++i) words[i] = __shfl_sync(0xffffffffu, words[i], lane);
    __builtin_memcpy(&value, words, sizeof(T));
    return value;
}
template <bool SIGNED> HIP_DEVICE int si_byte(uint32_t word, int i) {
    return SIGNED ? static_cast<int>(static_cast<int8_t>(word >> 8 * i)) : static_cast<int>(word >> 8 * i & 255u);
}
template <typename T> HIP_DEVICE float si_half(const T& values, int k) {
    __half held[sizeof(T) / 2];
    __builtin_memcpy(static_cast<void*>(held), &values, sizeof(T));
    return __half2float(held[k]);
}
__device__ __attribute__((noinline)) float si_fp8(uint32_t code) {
    const int e = code >> 3 & 15, m = code & 7;
    const float size = e ? ldexpf(1.0f + m / 8.0f, e - 7) : ldexpf(m / 8.0f, -6);
    return code & 128 ? -size : size;
}
#if defined(__GFX12__)
constexpr bool SI_12 = true;
#else
constexpr bool SI_12 = false;
#endif
HIP_DEVICE int si_row(int e) { return SI_12 ? 8 * (si_lane() / 16) + e : 2 * e + si_lane() / 16; }
// RDNA 4's operands: each half of the wave has 8 of the 16 k. The products of both halves are added.
template <typename Sums, typename A, typename B, typename Dot>
HIP_DEVICE Sums si_wmma(const A& a, const B& b, Sums sums, const Dot& dot) {
    for (int e = 0; e < 8; ++e) {
        const int row = si_row(e);
        if constexpr (SI_12) {
            const A a0 = si_from(a, row), a1 = si_from(a, row + 16);
            const B b0 = si_from(b, si_lane() % 16), b1 = si_from(b, si_lane() % 16 + 16);
            sums[e] += dot(a0, b0) + dot(a1, b1);
        } else {
            sums[e] += dot(si_from(a, row), b);
        }
    }
    return sums;
}
template <bool SA, bool SB, typename V> HIP_DEVICE SiInts8 si_wmma_bytes(V a, V b, SiInts8 sums) {
    return si_wmma(a, b, sums, [](const V& x, const V& y) {
        uint32_t p[sizeof(V) / 4], q[sizeof(V) / 4];
        __builtin_memcpy(p, &x, sizeof(V)); __builtin_memcpy(q, &y, sizeof(V));
        int sum = 0;
        for (int i = 0; i < static_cast<int>(sizeof(V)); ++i) sum += si_byte<SA>(p[i / 4], i % 4) * si_byte<SB>(q[i / 4], i % 4);
        return sum;
    });
}
template <typename V> HIP_DEVICE SiFloats8 si_wmma_halves(V a, V b, SiFloats8 sums) {
    return si_wmma(a, b, sums, [](const V& x, const V& y) {
        float sum = 0;
        for (int k = 0; k < static_cast<int>(sizeof(V) / 2); ++k) sum += si_half(x, k) * si_half(y, k);
        return sum;
    });
}
// Its first eight sums, each rounded once: enough for a kernel that is only timed.
template <typename V, typename Sums> HIP_DEVICE Sums si_wmma_in_half(V a, V b, Sums sums) {
    SiFloats8 wide;
    for (int e = 0; e < 8; ++e) wide[e] = sums[e];
    wide = si_wmma_halves<V>(a, b, wide);
    for (int e = 0; e < 8; ++e) sums[e] = wide[e];
    return sums;
}
template <typename V> HIP_DEVICE SiFloats8 si_wmma_fp8(V a, V b, SiFloats8 sums) {
    return si_wmma(a, b, sums, [](const V& x, const V& y) {
        uint32_t p[2], q[2];
        __builtin_memcpy(p, &x, 8); __builtin_memcpy(q, &y, 8);
        float sum = 0;
        for (int i = 0; i < 8; ++i) sum += si_fp8(p[i / 4] >> 8 * (i % 4) & 255u) * si_fp8(q[i / 4] >> 8 * (i % 4) & 255u);
        return sum;
    });
}
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(sa, a, sb, b, sums, clamp) si_wmma_bytes<sa, sb>(a, b, sums)
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(sa, a, sb, b, sums, clamp) si_wmma_bytes<sa, sb, SiInts2>(a, b, sums)
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sums) si_wmma_halves(a, b, sums)
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, sums) si_wmma_halves<SiHalves8>(a, b, sums)
#define __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, sums) si_wmma_fp8<SiInts2>(a, b, sums)
#define __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a, b, sums, clamp) si_wmma_in_half(a, b, sums)
#define __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a, b, sums) si_wmma_in_half<SiHalves8>(a, b, sums)
#define __builtin_amdgcn_readfirstlane(value) __shfl_sync(0xffffffffu, value, 0)
// The code whose value is nearest, that of an even mantissa between two; without a bound at 448.
__device__ __attribute__((noinline)) int si_nearest_fp8(float x) {
    const float size = fabsf(x);
    const int e = size < 0.015625f ? -6 : ilogbf(size);
    const int steps = static_cast<int>(rintf(ldexpf(size, 3 - e)));
    const int code = size < 0.015625f ? steps : ((e + 7) << 3) + steps - 8;
    return code | (signbit(x) ? 128 : 0);
}
#define __builtin_amdgcn_cvt_pk_fp8_f32(x, y, old, high) (si_nearest_fp8(x) | si_nearest_fp8(y) << 8)
#define __builtin_amdgcn_cvt_pk_f32_fp8(codes, high) SiFloats2{si_fp8((codes) & 255u), si_fp8((codes) >> 8 & 255u)}

HIP_DEVICE float hip_e4m3(uint32_t code) { return si_fp8(code); }
template <bool SA, bool SB> HIP_DEVICE int hip_dots(uint32_t a, uint32_t b, int sum) {
    for (int i = 0; i < 4; ++i) sum += si_byte<SA>(a, i) * si_byte<SB>(b, i);
    return sum;
}
HIP_DEVICE uint32_t hip_perm(uint32_t low, uint32_t high, uint32_t each) {
    const uint32_t nibbles = (each & 7u) | (each >> 4 & 0x70u) | (each >> 8 & 0x700u) | (each >> 12 & 0x7000u);
    return __byte_perm(low, high, nibbles);
}
template <typename T> HIP_DEVICE T hip_shared_at(unsigned address) {
    return *(const __attribute__((address_space(3))) T*)address;
}
HIP_DEVICE uint32_t word_of(uint32_t value, int lane) { return __shfl_sync(0xffffffffu, value, lane & 31); }
template <int APART> HIP_DEVICE uint32_t word_across(uint32_t value) { return __shfl_xor_sync(0xffffffffu, value, APART); }
template <typename To, typename From> HIP_DEVICE To hip_cast(const From& from) {
    static_assert(sizeof(To) == sizeof(From));
    To to;
    __builtin_memcpy(static_cast<void*>(&to), static_cast<const void*>(&from), sizeof(To));
    return to;
}
HIP_DEVICE int si_dp4a(int a, int b, int sum) { return hip_dots<true, true>(a, b, sum); }
HIP_DEVICE int si_dp4a(unsigned a, int b, int sum) { return hip_dots<false, true>(a, b, sum); }
HIP_DEVICE int si_dp4a(int a, unsigned b, int sum) { return hip_dots<true, false>(a, b, sum); }
HIP_DEVICE unsigned si_dp4a(unsigned a, unsigned b, unsigned sum) { return hip_dots<false, false>(a, b, sum); }
#define __dp4a si_dp4a
