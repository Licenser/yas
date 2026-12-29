// The primitives in the instructions of compute capability 8.0 on: asynchronous copies and 16 x 8 tensor-core products.

#pragma once

#include <cstdint>

#include "architecture.cuh"

struct Ampere {
    using E4m3 = E4m3InSteps;
    static constexpr int ROWS = 128;
    static constexpr int STAGES = 3;
    static constexpr bool CHUNKED_LEVELS = true;
    static constexpr int SHARED_MEMORY = 100 << 10;

    // Copies 16 bytes from global memory to shared, or zeros where `bytes` is 0, without waiting.
    __device__ __forceinline__ static void copy_16(void* to, const void* from, int bytes) {
        const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(to));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(from), "r"(bytes));
    }

    // Copies 8 bytes from global memory to shared without waiting.
    __device__ __forceinline__ static void copy_8(void* to, const void* from) {
        const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(to));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(address), "l"(from));
    }

    // Closes this thread's group of copies issued since the last.
    __device__ __forceinline__ static void copies_grouped() { asm volatile("cp.async.commit_group;" ::: "memory"); }

    // Waits until at most `PENDING` of this thread's groups of copies are in flight.
    template <int PENDING>
    __device__ __forceinline__ static void copies_pending() {
        asm volatile("cp.async.wait_group %0;" ::"n"(PENDING) : "memory");
    }

    // Waits for this thread's copies to land.
    __device__ __forceinline__ static void copies_landed() { asm volatile("cp.async.wait_all;" ::: "memory"); }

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

    // C = A B: A 16 x 32 levels by row, B 32 x 8 by column.
    __device__ __forceinline__ static void mma_k32(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%10,%10,%10,%10};"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
    }

    // C = A B: A 16 x 16 levels by row, B 16 x 8 by column.
    __device__ __forceinline__ static void mma_k16(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(0));
    }

    // C += A B: A 16 x 16 f16 by row, B 16 x 8 by column, C in f32.
    __device__ __forceinline__ static void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
            "{%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }

    // C += A B as mma_f16, C in f16: rows g and g + 8, two columns a register.
    __device__ __forceinline__ static void mma_f16_in_half(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0,
                                                           uint32_t b1) {
        asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
            : "+r"(c[0]), "+r"(c[1])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }

    // C += A B, in f32 as mma_f16's: A 16 x 32 values in E4M3 by row, B 32 x 8 by column, two values to each of the 16
    // bits of those of 16 columns in f16. Two products in f16, which holds every value.
    __device__ __forceinline__ static void mma_fp8_in_halves(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                                             uint32_t b1) {
        const auto halves = [](uint32_t codes) {
            const __half2 two = E4m3InHardware::halves(static_cast<__nv_fp8x2_storage_t>(codes & 0xffff));
            return *reinterpret_cast<const uint32_t*>(&two);
        };
        // Each product takes 8 columns of both halves of a fragment's.
        const uint32_t first[4] = {halves(a[0]), halves(a[1]), halves(a[0] >> 16), halves(a[1] >> 16)};
        const uint32_t second[4] = {halves(a[2]), halves(a[3]), halves(a[2] >> 16), halves(a[3] >> 16)};
        mma_f16(c, first, halves(b0), halves(b0 >> 16));
        mma_f16(c, second, halves(b1), halves(b1 >> 16));
    }

    // A kernel starts once the kernels queued before it are done.
    __device__ __forceinline__ static void start_dependents() {}
    __device__ __forceinline__ static void wait_for_previous() {}

    // Weights come into the L2 with their loads.
    __device__ __forceinline__ static void prefetch(const void*) {}
};

static_assert(Architecture<Ampere>);
