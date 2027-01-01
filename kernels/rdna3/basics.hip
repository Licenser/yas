// What a card of RDNA 3 or RDNA 4 does by itself: the measuring kernels of every architecture, with one WMMA in the place
// of a product on the tensor cores, two for 32 columns.

#include <type_traits>

#include "../rdna3.cuh"
#include "../basics.cuh"

// The products of a register's word with another's, whose sums stay in the registers that hold them.
struct WaveInt8Sums {
    Ints8 c;
    HIP_DEVICE void begin(int chain) { c = static_cast<int>(threadIdx.x) + chain; }
    HIP_DEVICE uint32_t end() const { return c[0] ^ c[1] ^ c[2] ^ c[3] ^ c[4] ^ c[5] ^ c[6] ^ c[7]; }
};

template <>
struct Int8Products16<Rdna3> : WaveInt8Sums {
    HIP_DEVICE void once(uint32_t a, uint32_t b) { c = wmma(Words4{a, b, a, b}, Words4{b, a, b, a}, c); }
};

template <>
struct Int8Products32<Rdna3> : WaveInt8Sums {
    HIP_DEVICE void once(uint32_t a, uint32_t b) {
        c = wmma(Words4{a, b, a, b}, Words4{b, a, b, a}, c);
        c = wmma(Words4{b, b, a, a}, Words4{a, a, b, b}, c);
    }
};

template <>
struct HalfProducts<Rdna3> {
    Floats8 c;
    HIP_DEVICE void begin(int chain) { c = static_cast<float>(chain); }
    HIP_DEVICE void once(uint32_t a, uint32_t b) {
        const Words8 left = {a, b, a, b, a, b, a, b}, right = {b, a, b, a, b, a, b, a};
        c = wmma((Halves16)left, (Halves16)right, c);
    }
    HIP_DEVICE uint32_t end() const {
        return __float_as_uint(c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7]);
    }
};

// WMMA's form that adds in f16, whose sums RDNA 3 leaves in 8 registers a lane and RDNA 4 in 4.
template <>
struct HalfProductsInHalf<Rdna3> {
    using Sums = std::conditional_t<RDNA_4, Halves8, Halves16>;
    Sums c;
    HIP_DEVICE void begin(int chain) { c = static_cast<_Float16>(chain); }
    HIP_DEVICE void once(uint32_t a, uint32_t b) {
        const Words8 left = {a, b, a, b, a, b, a, b}, right = {b, a, b, a, b, a, b, a};
#if defined(__GFX11__)
        c = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32((Halves16)left, (Halves16)right, c, false);
#elif defined(__GFX12__)
        c = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(half_of((Halves16)left), half_of((Halves16)right), c);
#endif
    }
    HIP_DEVICE uint32_t end() const {
        float all = 0.0f;
#pragma unroll
        for (int i = 0; i < (RDNA_4 ? 8 : 16); ++i) {
            all += static_cast<float>(c[i]);
        }
        return __float_as_uint(all);
    }
};

BASICS(Rdna3)
