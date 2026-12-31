// The search for the highest of a row of scores by a cluster of blocks, for the architectures that have them.
//
// Derived from Aether's `qsa_select_cluster.cuh`, which is Basalt's file, under the MIT licences in
// `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#pragma once

#include "architecture.cuh"
#include "reduce.cuh"
#include "select.cuh"

// The places `place` gives from the `first`-th on.
template <typename Place>
struct From {
    Place place;
    int first;
    __device__ unsigned operator()(int i) const { return place(first + i); }

    // As Plain's.
    template <int AHEAD>
    __device__ __forceinline__ void ahead(int from, int step, int held, unsigned (&at)[AHEAD]) const {
        place.ahead(first + from, step, held, at);
    }
};

// `highest` by the cluster of `gridDim.x` blocks of HIGHEST_THREADS threads that this one is in, to its places: a block
// holds a run of the values, the first one finds the bytes of the k-th highest from the counts of all, and each writes
// the places of its own. A thread loads AHEAD values at once. The blocks wait for each other once, then each only for
// what is sent to it, at a barrier of its own for each round.
template <Architecture Arch, int AHEAD, typename Place>
__device__ void highest_in_cluster(const float* __restrict__ values, int n, Place place, unsigned* __restrict__ out,
                                   int k) {
    constexpr int BLOCKS = 8, ROUNDS = 4;
    __shared__ int count[HIGHEST_WARPS][256], chosen[3];
    __shared__ __align__(16) int of_blocks[BLOCKS][256];
    __shared__ int4 found[ROUNDS], before[BLOCKS];
    __shared__ uint64_t counted_by_all[ROUNDS], told[ROUNDS], taken_by_all;
    const int thread = threadIdx.x, warp = thread / 32, blocks = gridDim.x, own = blockIdx.x;
    if (n <= k) {
        for (int i = own * HIGHEST_THREADS + thread; i < n; i += blocks * HIGHEST_THREADS) {
            out[i] = place(i);
        }
        return;
    }
    if (k == 0) {
        return;
    }
    Arch::ready_copies(counted_by_all, ROUNDS);
    Arch::ready_copies(told, ROUNDS);
    Arch::ready_copies(&taken_by_all, 1);
    if (thread == 0) {
#pragma unroll
        for (int round = 0; round < ROUNDS; ++round) {
            if (own == 0) {
                Arch::expect_sent(counted_by_all + round, blocks * sizeof(of_blocks[0]));
            }
            Arch::expect_sent(told + round, sizeof(int4));
        }
        Arch::expect_sent(&taken_by_all, blocks * sizeof(int4));
    }
    Arch::cluster_arrive();
    const int per = (n + blocks - 1) / blocks, first = min(n, own * per);
    OrderedValues<AHEAD, From<Place>> held(values, {place, first}, min(per, n - first));
    for (int b = blocks; b < BLOCKS; ++b) {
        of_blocks[b][thread] = 0;
    }
    unsigned kth = 0;
    int need = k, shift = 24, above = 0, equal = 0;
    for (int round = 0;; ++round, shift -= 8) {
#pragma unroll
        for (int w = 0; w < HIGHEST_WARPS; ++w) {
            count[w][thread] = 0;
        }
        __syncthreads();
        held.count_bytes(count[warp], shift, kth);
        __syncthreads();
        int counted = 0;
#pragma unroll
        for (int w = 0; w < HIGHEST_WARPS; ++w) {
            counted += count[w][thread];
        }
        if (round == 0) {
            Arch::cluster_wait();
        }
        // The counts of four threads go in one message.
        const int second = __shfl_down_sync(0xffffffffu, counted, 1), third = __shfl_down_sync(0xffffffffu, counted, 2);
        const int fourth = __shfl_down_sync(0xffffffffu, counted, 3);
        if (thread % 4 == 0) {
            int4* const its = reinterpret_cast<int4*>(of_blocks[own] + thread);
            Arch::send(its, 0, {counted, second, third, fourth}, counted_by_all + round);
        }
        // A block sends its next counts once the first one has told it the bucket, and so has read these.
        if (own == 0) {
            Arch::await_copy(counted_by_all + round, 0);
            if (warp == 0) {
                find_bucket(of_blocks, need, chosen);
            }
            __syncthreads();
            if (thread < blocks) {
                Arch::send(found + round, thread, {chosen[0], chosen[1], chosen[2], 0}, told + round);
            }
        }
        Arch::await_copy(told + round, 0);
        const int4 of_all = found[round];
        const int bucket = of_all.x;
        kth = kth << 8 | static_cast<unsigned>(bucket);
        need = of_all.y;
        above += thread > bucket ? counted : 0;
        equal = thread == bucket ? counted : 0;
        if (of_all.z || shift == 0) {
            break;
        }
    }
    // How many of its values each block takes before those of the next.
    const int own_above = block_sum(above), own_equal = block_sum(equal);
    if (thread < blocks) {
        Arch::send(before + own, thread, {own_above, own_equal, 0, 0}, &taken_by_all);
    }
    Arch::await_copy(&taken_by_all, 0);
    int written = 0, equals_before = 0;
#pragma unroll 1
    for (int b = 0; b < own; ++b) {
        written += before[b].x;
        equals_before += before[b].y;
    }
    held.write(out, k, kth, shift, written + min(equals_before, need), max(need - equals_before, 0));
}
