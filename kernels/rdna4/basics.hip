// The kernel that counts RDNA 4's products of 8-bit floats, beside those of the basic speeds that it shares with RDNA 3.

#include "../rdna4.cuh"
#include "../basics.cuh"

template <>
struct Fp8Products<Rdna4> {
    Floats8 c;
    HIP_DEVICE void begin(int chain) { c = static_cast<float>(chain); }
    HIP_DEVICE void once(uint32_t a, uint32_t b) {
        c = wmma_fp8(Words2{a, b}, Words2{b, a}, c);
        c = wmma_fp8(Words2{b, a}, Words2{a, b}, c);
    }
    HIP_DEVICE uint32_t end() const {
        return __float_as_uint(c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7]);
    }
};

COMPUTES(multiplies_fp8, Fp8Products<Rdna4>)
