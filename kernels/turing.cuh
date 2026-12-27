// The primitives in the instructions of compute capability 7.5: tile loads through registers, and 8 x 8 int8 and
// 16 x 8 x 8 f16 products on the tensor cores.

#pragma once

#include <cstdint>

#include "architecture.cuh"

struct Turing {
    using E4m3 = E4m3InSteps;
    static constexpr int ROWS = 128;
    // A copy lands as it is issued, so the ring holds the tile in use and the next.
    static constexpr int STAGES = 2;
    static constexpr bool CHUNKED_LEVELS = false;
    static constexpr int SHARED_MEMORY = 64 << 10;

    // Copies 16 bytes from global memory to shared, or zeros where `bytes` is 0.
    __device__ __forceinline__ static void copy_16(void* to, const void* from, int bytes) {
        int4 values = make_int4(0, 0, 0, 0);
        if (bytes != 0) {
            values = __ldcg(static_cast<const int4*>(from));
        }
        *static_cast<int4*>(to) = values;
    }

    // Copies 8 bytes from global memory to shared.
    __device__ __forceinline__ static void copy_8(void* to, const void* from) {
        *static_cast<uint2*>(to) = *static_cast<const uint2*>(from);
    }

    // Each copy has landed when it returns; the kernels' `__syncthreads` after a wait shows it to the block.
    __device__ __forceinline__ static void copies_grouped() {}
    template <int PENDING>
    __device__ __forceinline__ static void copies_pending() {}
    __device__ __forceinline__ static void copies_landed() {}

    // Four 8 x 8 tiles of 16-bit values from shared memory, each lane giving the address of one tile's row.
    __device__ __forceinline__ static void ldmatrix_x4(uint32_t (&r)[4], const void* at) {
        const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(at));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(address));
    }

    // ldmatrix_x4 with each tile transposed.
    __device__ __forceinline__ static void ldmatrix_x4_trans(uint32_t (&r)[4], const void* at) {
        const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(at));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(address));
    }

    // D = A B + C: A 8 x 16 levels by row, B 16 x 8 by column; a lane holds A's row g = lane / 4 and B's column g,
    // levels 4t to 4t + 3 for t = lane % 4, and D's row g, columns 2t and 2t + 1.
    __device__ __forceinline__ static void mma_8x8(int& d0, int& d1, uint32_t a, uint32_t b, int c0, int c1) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};"
                     : "=r"(d0), "=r"(d1)
                     : "r"(a), "r"(b), "r"(c0), "r"(c1));
    }

    // C = A B: A 16 x 32 levels by row, B 32 x 8 by column. A's registers hold rows g, g + 8, g, g + 8 at levels
    // 4t and 16 + 4t, B's levels 4t and 16 + 4t, C's rows g and g + 8: four 8 x 16 products in that layout.
    __device__ __forceinline__ static void mma_k32(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
        mma_8x8(c[0], c[1], a[0], b[0], 0, 0);
        mma_8x8(c[0], c[1], a[2], b[1], c[0], c[1]);
        mma_8x8(c[2], c[3], a[1], b[0], 0, 0);
        mma_8x8(c[2], c[3], a[3], b[1], c[2], c[3]);
    }

    // C = A B: A 16 x 16 levels by row, B 16 x 8 by column, as an 8 x 16 product for rows g and one for g + 8.
    __device__ __forceinline__ static void mma_k16(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
        mma_8x8(c[0], c[1], a[0], b[0], 0, 0);
        mma_8x8(c[2], c[3], a[1], b[0], 0, 0);
    }

    // C += A B: A 16 x 16 f16 by row, B 16 x 8 by column, C in f32, as the products of columns 0 to 7 and 8 to 15.
    __device__ __forceinline__ static void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(b0));
        asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[2]), "r"(a[3]), "r"(b1));
    }

    // C += A B as mma_f16, C in f16: rows g and g + 8, two columns a register.
    __device__ __forceinline__ static void mma_f16_in_half(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0,
                                                           uint32_t b1) {
        asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
            : "+r"(c[0]), "+r"(c[1])
            : "r"(a[0]), "r"(a[1]), "r"(b0));
        asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
            : "+r"(c[0]), "+r"(c[1])
            : "r"(a[2]), "r"(a[3]), "r"(b1));
    }

    // A kernel starts once the kernels queued before it are done.
    __device__ __forceinline__ static void start_dependents() {}
    __device__ __forceinline__ static void wait_for_previous() {}

    // Weights come into the L2 with their loads.
    __device__ __forceinline__ static void prefetch(const void*) {}
};

static_assert(Architecture<Turing>);
