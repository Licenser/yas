// The primitives in the instructions of compute capability 8.9: Ampere's, the conversions of 8-bit floats, and products of
// them on the tensor cores.

#pragma once

#include "ampere.cuh"

struct Ada : Ampere {
    using E4m3 = E4m3InHardware;

    // C += A B in 8-bit floats, the fragments those of `mma_fp8_in_halves`, by which the tests run it before 8.9.
    __device__ __forceinline__ static void mma_fp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
        mma_fp8_in_halves(c, a, b0, b1);
#endif
    }
};

static_assert(Architecture<Ada>);
