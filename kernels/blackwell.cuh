// The primitives in the instructions of compute capability 12: Ampere's, the conversions of 8-bit floats, products of
// them that scale, a kernel's start while the kernels queued before it still run, requests to the L2, clusters, what
// their blocks send each other, and bulk copies.
//
// The last six derive from Aether's `moe_mxfp8.cu`, `pdl.hpp`, `exl3_kernels.cu`, `sampler_greedy.cuh`,
// `qsa_select_cluster.cuh` and `dec_moe_share.cuh`, which are Basalt's files, under the MIT licences in
// `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#pragma once

#include "ampere.cuh"
#include "sizes.cuh"

// TODO: write the kernels listed in `kernels/ampere/` once for Blackwell too, as `forms!` writes the backend's forms.
// TODO: time Ampere's rows, stages and chunked levels on a Blackwell card.
struct Blackwell : Ampere {
    using E4m3 = E4m3InHardware;
    static constexpr int STAGES = SIZED<Ampere::STAGES, 2>;
    static constexpr bool CHUNKED_LEVELS = SIZED<1, 1, 0> != 0;

    // C += A B in 8-bit floats, the fragments those of `mma_fp8_in_halves`, each row of A and column of B times a power
    // of two, which byte `a_at` or `b_at` of its word codes 127 above the exponent. Of each four lanes g, the first two
    // or the last, by `pair`, hold in `a_scales` the words of rows g and g + 8, and lane `one` in `b_scales` that of
    // column g.
    __device__ __forceinline__ static void mma_mxfp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                                     uint32_t a_scales, int a_at, int pair, uint32_t b_scales, int b_at,
                                                     int one) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(a_scales), "h"(half_word(a_at)),
              "h"(half_word(pair)), "r"(b_scales), "h"(half_word(b_at)), "h"(half_word(one)));
#else
        scaled_in_halves(c, a, b0, b1, a_scales >> (8 * a_at), pair, b_scales >> (8 * b_at), one);
#endif
    }

    // As mma_mxfp8 with B in E2M1, a code in the middle four bits of each byte.
    __device__ __forceinline__ static void mma_mxfp4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                                     uint32_t a_scales, int a_at, int pair, uint32_t b_scales, int b_at,
                                                     int one) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(a_scales), "h"(half_word(a_at)),
              "h"(half_word(pair)), "r"(b_scales), "h"(half_word(b_at)), "h"(half_word(one)));
#else
        const uint32_t a_word = a_scales >> (8 * a_at), b_word = b_scales >> (8 * b_at);
        scaled_in_halves(c, a, e4m3_of_e2m1(b0), e4m3_of_e2m1(b1), a_word, pair, b_word, one);
#endif
    }

    __device__ __forceinline__ static unsigned short half_word(int n) { return static_cast<unsigned short>(n); }

    // The codes in E4M3 of four of E2M1.
    __device__ __forceinline__ static uint32_t e4m3_of_e2m1(uint32_t codes) {
        uint32_t of = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t code = codes >> (8 * i + 2) & 15, magnitude = code & 7;
            // An exponent of 1 is E4M3's 7; the one value below, 1, is a half.
            const uint32_t normal = 0x30 + 4 * magnitude, below = magnitude * 0x30;
            of |= ((code & 8) << 4 | (magnitude < 2 ? below : normal)) << (8 * i);
        }
        return of;
    }

    // mma_mxfp8 before 12.0, for the tests: the sums without the scales, then times those in the low bytes of the words
    // that the lanes hold.
    __device__ __forceinline__ static void scaled_in_halves(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                                            uint32_t b1, uint32_t a_scales, int pair, uint32_t b_scales,
                                                            int one) {
        const auto power = [](uint32_t word) { return __uint_as_float(max((word & 0xff) << 23, 0x00400000u)); };
        const int lane = threadIdx.x % 32, row_lane = lane / 4 * 4 + 2 * pair, column = lane % 4 * 2;
        float sums[4] = {};
        mma_fp8_in_halves(sums, a, b0, b1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float row = power(__shfl_sync(~0u, a_scales, row_lane + h));
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                c[2 * h + i] += sums[2 * h + i] * row * power(__shfl_sync(~0u, b_scales, 4 * (column + i) + one));
            }
        }
    }

    // Lets the kernels launched as dependents of this one start once each of its blocks has asked for it or ended.
    __device__ __forceinline__ static void start_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }

    // Waits until the kernels queued before this one are done and what they wrote can be read. A kernel launched as
    // a dependent reads before it only what no kernel writes, and writes nothing.
    __device__ __forceinline__ static void wait_for_previous() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }

    // Begins a kernel in clusters, which the host launches as a dependent: its own dependents start once each of its
    // blocks is here, and from here on it reads what the kernels before it wrote, and writes.
    __device__ __forceinline__ static void follow() {
        start_dependents();
        wait_for_previous();
    }

    // Asks the L2 for the 128 bytes around `from`.
    __device__ __forceinline__ static void prefetch(const void* from) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(from));
    }

    // Tells the blocks of this one's cluster, all that a launch has along x, that its threads have come here, with what
    // they wrote. All threads of a block call it, then cluster_wait before the next.
    __device__ __forceinline__ static void cluster_arrive() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
    }

    // Waits until all threads of the cluster have come to their cluster_arrive or ended, and what they wrote can be read.
    // Before 9.0 a cluster is one block.
    __device__ __forceinline__ static void cluster_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
        __syncthreads();
#endif
    }

    // Where the cluster's block `block` has what this one has at `at` in shared memory.
    template <typename T>
    __device__ __forceinline__ static T* of_block(T* at, int block) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        uint64_t there;
        asm("mapa.u64 %0, %1, %2;" : "=l"(there) : "l"(reinterpret_cast<uint64_t>(at)), "r"(block));
        return reinterpret_cast<T*>(there);
#else
        return at;
#endif
    }

    // Makes the `count` barriers at `arrived` in shared memory ready to count the bytes of copy_in_bulk, one copy each
    // at a time, or those that expect_sent tells of. All threads call it.
    __device__ __forceinline__ static void ready_copies(uint64_t* arrived, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) {
#pragma unroll 1
            for (int i = 0; i < count; ++i) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(shared_address(arrived + i)) : "memory");
            }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
#endif
        __syncthreads();
    }

    // Copies `bytes` bytes, a multiple of 16 as both addresses are, from global memory to `to` in shared memory while
    // the threads go on, and counts them at `arrived`. All threads call it, past a barrier once done with `to`.
    __device__ __forceinline__ static void copy_in_bulk(uint8_t* to, const uint8_t* from, uint32_t bytes,
                                                        uint64_t* arrived) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) {
            const uint32_t barrier = shared_address(arrived);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier), "r"(bytes)
                         : "memory");
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                             shared_address(to)),
                         "l"(from), "r"(bytes), "r"(barrier)
                         : "memory");
        }
#else
        // Before 9.0, for the tests, each thread copies its share.
#pragma unroll 1
        for (uint32_t i = threadIdx.x; i < bytes / 16; i += blockDim.x) {
            reinterpret_cast<uint4*>(to)[i] = reinterpret_cast<const uint4*>(from)[i];
        }
#endif
    }

    // Has the barrier at `arrived` wait for `bytes` bytes that blocks of the cluster `send` here. One thread calls it
    // once, before the block's first cluster_arrive.
    __device__ __forceinline__ static void expect_sent(uint64_t* arrived, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        const uint32_t barrier = shared_address(arrived);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier), "r"(bytes) : "memory");
#endif
    }

    // Stores `values` where the cluster's block `block` has `to` in shared memory while the thread goes on, and counts
    // their bytes at that block's `arrived`. The block has come to its first cluster_arrive.
    __device__ __forceinline__ static void send(int4* to, int block, int4 values, uint64_t* arrived) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        uint32_t there, barrier;
        asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(there) : "r"(shared_address(to)), "r"(block));
        asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(barrier) : "r"(shared_address(arrived)), "r"(block));
        asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::
                         "r"(there),
                     "r"(values.x), "r"(values.y), "r"(values.z), "r"(values.w), "r"(barrier)
                     : "memory");
#else
        *to = values;
#endif
    }

    // Waits for the bytes of the `nth` copy counted at `arrived`, from 0 on, or as the 0th for all that expect_sent told
    // of. All threads call it for each copy in turn.
    __device__ __forceinline__ static void await_copy(const uint64_t* arrived, int nth) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        uint32_t done;
        do {
            asm volatile(
                "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                : "=r"(done)
                : "r"(shared_address(arrived)), "r"(nth & 1)
                : "memory");
        } while (done == 0);
#else
        __syncthreads();
#endif
    }

    __device__ __forceinline__ static uint32_t shared_address(const void* at) {
        return static_cast<uint32_t>(__cvta_generic_to_shared(at));
    }
};

static_assert(Architecture<Blackwell>);
