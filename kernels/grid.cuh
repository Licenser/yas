// A barrier over a grid whose blocks all run at once, and blocks that bring a kernel's weights into the L2 while the
// grid's other blocks work.

#pragma once

#include <cstddef>
#include <cstdint>

// The sense of the barrier's count `arrived`, read before the block first arrives: its top bit, flipped by each barrier.
__device__ __forceinline__ unsigned barrier_sense(const unsigned* arrived) {
    unsigned now;
#ifdef __HIP__
    now = hip_load_relaxed(arrived);
#else
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(arrived) : "memory");
#endif
    return now & 0x80000000u;
}

#ifdef __HIP__
// The word of `arrived` that a block sets when it gives up waiting, as HIP may hold blocks back until others end; a block
// looks at the count MOST_LOOKS times, far over any wait for blocks that run, and at the word every LOOKS of them.
constexpr int GAVE_UP = 3, LOOKS = 1024, MOST_LOOKS = 1 << 20;
#endif

// Waits until the grid's first `blocks` blocks have all arrived, each block's writes before it seen by all after it.
// Thread `waiter` arrives for its block: block 0 adds 2^31 - (blocks - 1) and the others 1, so the last flips the top bit.
__device__ __forceinline__ void grid_barrier(unsigned* arrived, unsigned& sense, int blocks, int waiter) {
    __syncthreads();
    if (static_cast<int>(threadIdx.x) == waiter) {
        const unsigned add = blockIdx.x == 0 ? 0x80000000u - (blocks - 1) : 1u;
#ifdef __HIP__
        hip_add_release(arrived, add);
        for (int looks = 1; (hip_load_acquire(arrived) & 0x80000000u) == sense; ++looks) {
            if (looks % LOOKS == 0 && (looks == MOST_LOOKS || hip_load_acquire(arrived + GAVE_UP) != 0)) {
                hip_add_release(arrived + GAVE_UP, 1);
                break;
            }
        }
#else
        asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(arrived), "r"(add) : "memory");
        unsigned now;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(arrived) : "memory");
        } while ((now & 0x80000000u) == sense);
#endif
        sense ^= 0x80000000u;
    }
    __syncthreads();
}

// Most loads of each matrix a thread of the warming blocks keeps in flight.
constexpr int WARM_LOADS = 14;

// Quads of 16 bytes in a line of the L2.
constexpr int LINE_QUADS = 8;

// The first word of read-only bytes, loaded so the L2 holds their whole line.
__device__ __forceinline__ unsigned touch(const uint4* at) {
    unsigned v;
#ifdef __HIP__
    v = *reinterpret_cast<const volatile unsigned*>(at);
#else
    asm volatile("ld.global.nc.L2::128B.u32 %0, [%1];" : "=r"(v) : "l"(at));
#endif
    return v;
}

// Blocks from `first_block` on: load the `N` regions of `quads[r]` 16-byte quads by lines, in turn, where `LOADS` a thread
// hold each whole in flight at once: fewer blocks would end after the work and hold it up. `sink` keeps the loads.
template <int LOADS, int N>
__device__ __forceinline__ void warm_l2(const uint4* const (&regions)[N], const size_t (&quads)[N], int first_block,
                                        unsigned* sink) {
    constexpr unsigned CHOSEN = 0x9e3779b9u;
    const size_t loaders = static_cast<size_t>(gridDim.x - first_block) * blockDim.x;
    const size_t first = static_cast<size_t>(blockIdx.x - first_block) * blockDim.x + threadIdx.x;
#pragma unroll
    for (int r = 0; r < N; ++r) {
        if (quads[r] > LINE_QUADS * LOADS * loaders) {
            return;
        }
    }
    unsigned seen = 0, got[LOADS] = {};
#pragma unroll
    for (int r = 0; r < N; ++r) {
#pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            const size_t i = LINE_QUADS * (first + k * loaders);
            seen ^= got[k];
            // The test of the data holds the load back until that data arrives.
            got[k] = i < quads[r] && (r == 0 || seen != CHOSEN) ? touch(regions[r] + i) : 0u;
        }
    }
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        seen ^= got[k];
    }
    if (seen == CHOSEN) {
        *sink = seen;
    }
}
