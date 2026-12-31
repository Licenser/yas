// The pick of index keys from scores in f16 by a cluster of blocks, for the architectures that have them.
//
// The counts that blocks share out and add up derive from Aether's `qsa_select_cluster.cuh`, which is Basalt's file,
// under the MIT licences in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#pragma once

#include <cstdint>

#include "architecture.cuh"
#include "index.cuh"

// The cluster of `gridDim.x` blocks of 256 threads, at most BLOCKS, that takes token `blockIdx.y`'s keys together in
// pick_near: Alone's functions for them. For its counts a block adds up those of a run of the bins, and is sent them.
template <Architecture Arch>
struct Together {
    // ROUNDS: the counts of pick_near, those of the parts and of each NEAR_BITS of 32 bits.
    static constexpr int BLOCKS = 8, THREADS = 256, ROUNDS = 1 + (32 + NEAR_BITS - 1) / NEAR_BITS;

    struct Shared {
        alignas(16) int counts[NEAR_PARTS];
        int4 totals[BLOCKS], found, taken[BLOCKS];
        // What a round is sent: the counts, the blocks' totals and the bin.
        uint64_t arrived[ROUNDS][3];
        int of_warps[8];
    };
    Shared& shared;
    int round = 0;

    __device__ __forceinline__ static int token() { return blockIdx.y; }
    __device__ __forceinline__ static int blocks() { return gridDim.x; }
    __device__ __forceinline__ static int own() { return blockIdx.x; }

    __device__ __forceinline__ void begin() {
        Arch::ready_copies(shared.arrived[0], 3 * ROUNDS);
        if (threadIdx.x == 0) {
#pragma unroll 1
            for (int r = 0; r < ROUNDS; ++r) {
                const int bins = r == 0 ? NEAR_PARTS : 1 << NEAR_BITS;
                Arch::expect_sent(&shared.arrived[r][0], bins * sizeof(int));
                Arch::expect_sent(&shared.arrived[r][1], blocks() * sizeof(int4));
                Arch::expect_sent(&shared.arrived[r][2], sizeof(int4));
            }
        }
        Arch::cluster_arrive();
    }
    __device__ __forceinline__ void arrive() { Arch::cluster_arrive(); }
    __device__ __forceinline__ void wait() { Arch::cluster_wait(); }

    template <int N>
    __device__ __forceinline__ int2 nth(const int* count, int nth) {
        static_assert(N <= NEAR_PARTS && N % (4 * BLOCKS) == 0, "a run of whole messages for each block");
        constexpr int MOST = N / THREADS;
        const int tid = threadIdx.x, run = N / blocks(), each = (run + THREADS - 1) / THREADS;
        uint64_t* arrived = shared.arrived[round];
        // The others have readied their barriers.
        if (round++ == 0) {
            wait();
        }
#pragma unroll
        for (int i = 4 * tid; i < N; i += 4 * THREADS) {
            int4* const theirs = reinterpret_cast<int4*>(shared.counts + own() * run + i % run);
            Arch::send(theirs, i / run, *reinterpret_cast<const int4*>(count + i), arrived);
        }
        Arch::await_copy(arrived, 0);
        int sums[MOST], sum = 0, all;
#pragma unroll
        for (int i = 0; i < MOST; ++i) {
            const int bin = each * tid + i;
            sums[i] = 0;
            for (int b = 0; i < each && bin < run && b < blocks(); ++b) {
                sums[i] += shared.counts[b * run + bin];
            }
            sum += sums[i];
        }
        int before = before_in_block(sum, shared.of_warps, all);
        if (tid < blocks()) {
            Arch::send(shared.totals + own(), tid, {all, 0, 0, 0}, arrived + 1);
        }
        Arch::await_copy(arrived + 1, 0);
        for (int b = 0; b < own(); ++b) {
            before += shared.totals[b].x;
        }
        // One thread of the cluster holds the bin.
        int4 found = {-1, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < MOST; ++i) {
            if (before < nth && before + sums[i] >= nth) {
                found = {own() * run + each * tid + i, before, 0, 0};
            }
            before += sums[i];
        }
        for (int b = 0; found.x >= 0 && b < blocks(); ++b) {
            Arch::send(&shared.found, b, found, arrived + 2);
        }
        Arch::await_copy(arrived + 2, 0);
        return {shared.found.x, shared.found.y};
    }

    template <int M>
    __device__ __forceinline__ void before(int (&values)[M], int (&all)[M]) {
        static_assert(M <= 3, "in one message");
        int4 own_all = {};
        int* const each = &own_all.x;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            values[m] = before_in_block(values[m], shared.of_warps, each[m]);
        }
        if (threadIdx.x < blocks()) {
            *Arch::of_block(shared.taken + own(), threadIdx.x) = own_all;
        }
        arrive();
        wait();
#pragma unroll
        for (int m = 0; m < M; ++m) {
            all[m] = 0;
            for (int b = 0; b < blocks(); ++b) {
                const int its = (&shared.taken[b].x)[m];
                values[m] += b < own() ? its : 0;
                all[m] += its;
            }
        }
    }
};
