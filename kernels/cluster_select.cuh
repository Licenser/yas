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
// the places of its own. A thread loads AHEAD values at once. The caller has told the cluster that this block runs.
// TODO: have the counts tell their arrival by `st.async`, as Aether's do, in place of a barrier of the whole cluster.
template <Architecture Arch, int AHEAD, typename Place>
__device__ void highest_in_cluster(const float* __restrict__ values, int n, Place place, unsigned* __restrict__ out,
                                   int k) {
    constexpr int BLOCKS = 8;
    __shared__ int count[HIGHEST_WARPS][256], of_blocks[BLOCKS][256], chosen[3], found[3], before[BLOCKS][2];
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
    const int per = (n + blocks - 1) / blocks, first = min(n, own * per);
    OrderedValues<AHEAD, From<Place>> held(values, {place, first}, min(per, n - first));
    for (int b = blocks; b < BLOCKS; ++b) {
        of_blocks[b][thread] = 0;
    }
    unsigned kth = 0;
    int need = k, shift = 24, above = 0, equal = 0;
    for (;; shift -= 8) {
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
        if (shift == 24) {
            Arch::cluster_wait();
        }
        *Arch::of_block(&of_blocks[own][thread], 0) = counted;
        Arch::cluster_arrive();
        Arch::cluster_wait();
        if (own == 0) {
            if (warp == 0) {
                find_bucket(of_blocks, need, chosen);
            }
            __syncthreads();
            if (thread < 3 * blocks) {
                *Arch::of_block(found + thread % 3, thread / 3) = chosen[thread % 3];
            }
        }
        // The next counts reach the first block once it has come here.
        Arch::cluster_arrive();
        Arch::cluster_wait();
        const int bucket = found[0];
        kth = kth << 8 | static_cast<unsigned>(bucket);
        need = found[1];
        above += thread > bucket ? counted : 0;
        equal = thread == bucket ? counted : 0;
        if (found[2] || shift == 0) {
            break;
        }
    }
    // How many of its values each block takes before those of the next.
    const int own_above = block_sum(above), own_equal = block_sum(equal);
    if (thread < blocks) {
        int* there = Arch::of_block(before[own], thread);
        there[0] = own_above;
        there[1] = own_equal;
    }
    Arch::cluster_arrive();
    Arch::cluster_wait();
    int written = 0, equals_before = 0;
#pragma unroll 1
    for (int b = 0; b < own; ++b) {
        written += before[b][0];
        equals_before += before[b][1];
    }
    held.write(out, k, kth, shift, written + min(equals_before, need), max(need - equals_before, 0));
}
