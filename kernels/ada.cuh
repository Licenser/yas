// The primitives in the instructions of compute capability 8.9: Ampere's, the conversions of 8-bit floats, and products of
// them on the tensor cores.

#pragma once

#include "ampere.cuh"

struct Ada : Ampere {
    using E4m3 = E4m3InHardware;

    // Adds to C, as `mma_f16` holds it, 16 x 32 values in E4M3 times 32 x 8: fragments as those of 16 columns in f16, two
    // values to each of the 16 bits. Before 8.9 as two products in f16, which holds every value.
    __device__ __forceinline__ static void mma_fp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
        const auto halves = [](uint32_t codes) {
            const __half2 two = E4m3::halves(static_cast<__nv_fp8x2_storage_t>(codes & 0xffff));
            return *reinterpret_cast<const uint32_t*>(&two);
        };
        // Each product takes 8 columns of both halves of a fragment's.
        const uint32_t first[4] = {halves(a[0]), halves(a[1]), halves(a[0] >> 16), halves(a[1] >> 16)};
        const uint32_t second[4] = {halves(a[2]), halves(a[3]), halves(a[2] >> 16), halves(a[3] >> 16)};
        mma_f16(c, first, halves(b0), halves(b0 >> 16));
        mma_f16(c, second, halves(b1), halves(b1 >> 16));
#endif
    }
};

static_assert(Architecture<Ada>);
