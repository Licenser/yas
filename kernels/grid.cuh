// A barrier over a grid whose blocks all run at once, and blocks that bring a kernel's weights into the L2 while the
// grid's other blocks work.

#pragma once

#include <cstddef>
#include <cstdint>

// The sense of the barrier's count `arrived`, read before the block first arrives: its top bit, flipped by each barrier.
__device__ __forceinline__ unsigned barrier_sense(const unsigned* arrived) {
    unsigned now;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(arrived) : "memory");
    return now & 0x80000000u;
}

// Waits until the grid's first `blocks` blocks have all arrived, each block's writes before it seen by all after it.
// Thread `waiter` arrives for its block: block 0 adds 2^31 - (blocks - 1) and the others 1, so the last flips the top bit.
__device__ __forceinline__ void grid_barrier(unsigned* arrived, unsigned& sense, int blocks, int waiter) {
    __syncthreads();
    if (static_cast<int>(threadIdx.x) == waiter) {
        const unsigned add = blockIdx.x == 0 ? 0x80000000u - (blocks - 1) : 1u;
        asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(arrived), "r"(add) : "memory");
        unsigned now;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(arrived) : "memory");
        } while ((now & 0x80000000u) == sense);
        sense ^= 0x80000000u;
    }
    __syncthreads();
}

// 16-byte loads of each matrix a thread of the warming blocks keeps in flight.
constexpr int WARM_LOADS = 14;

// The first word of 16 read-only bytes, loaded so the L2 holds their line.
__device__ __forceinline__ unsigned touch(const uint4* at) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(at));
    return v.x;
}

// Blocks from `first_block` on: load the `a_quads` quads of 16 bytes of `a`, then `b`'s, spread over their threads. Each
// load of `b` waits for the data of the thread's loads of `a` before it, so `a` reaches the L2 first. The data goes to
// `sink` only if it adds up to a chosen word, which keeps the loads in the code.
__device__ __forceinline__ void warm_l2(const uint4* a, size_t a_quads, const uint4* b, size_t b_quads, int first_block,
                                        unsigned* sink) {
    constexpr unsigned CHOSEN = 0x9e3779b9u;
    const size_t loaders = static_cast<size_t>(gridDim.x - first_block) * blockDim.x;
    const size_t first = static_cast<size_t>(blockIdx.x - first_block) * blockDim.x + threadIdx.x;
    unsigned seen = 0;
    for (size_t base = first; base < a_quads || base < b_quads; base += WARM_LOADS * loaders) {
        unsigned got[WARM_LOADS], kept[WARM_LOADS];
#pragma unroll
        for (int k = 0; k < WARM_LOADS; ++k) {
            const size_t i = base + k * loaders;
            got[k] = i < a_quads ? touch(a + i) : 0u;
        }
#pragma unroll
        for (int k = 0; k < WARM_LOADS; ++k) {
            const size_t i = base + k * loaders;
            seen ^= got[k];
            // The test of the data holds the load back until that data arrives.
            kept[k] = i < b_quads && seen != CHOSEN ? touch(b + i) : 0u;
        }
#pragma unroll
        for (int k = 0; k < WARM_LOADS; ++k) {
            seen ^= kept[k];
        }
    }
    if (seen == CHOSEN) {
        *sink = seen;
    }
}
