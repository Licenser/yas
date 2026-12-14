// Picks over scores that any model's indexer runs: which index keys a query sees, and the highest of a row of
// scores.

#pragma once

// How many index keys a query at `position` sees: those of the groups done by its own token.
__device__ __forceinline__ int seen(int position, int ratio, int key_count) {
    return min((position + 1) / ratio, key_count);
}

// A float as an unsigned integer in the same order.
__device__ __forceinline__ unsigned ordered(float value) {
    const unsigned bits = __float_as_uint(value);
    return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

// The places `place(i)` of the `k` highest of `values[place(i)]`, i below `n`, in order of i, into `out`, the
// first equals of the k-th highest before later ones; a block of 256 threads finds the k-th in four passes of
// 8 bits.
template <typename Place>
__device__ void highest(const float* values, int n, Place place, unsigned* out, int k) {
    __shared__ int count[256], equal[256];
    const int thread = threadIdx.x;
    if (n <= k) {
        for (int i = thread; i < n; i += blockDim.x) {
            out[i] = place(i);
        }
        return;
    }
    if (k == 0) {
        return;
    }
    unsigned kth = 0;
    int need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        count[thread] = 0;
        __syncthreads();
        for (int i = thread; i < n; i += blockDim.x) {
            const unsigned u = ordered(values[place(i)]);
            if (shift == 24 || u >> (shift + 8) == kth) {
                atomicAdd(&count[u >> shift & 255u], 1);
            }
        }
        __syncthreads();
        int bucket = 255;
        while (bucket > 0 && count[bucket] < need) {
            need -= count[bucket--];
        }
        kth = kth << 8 | static_cast<unsigned>(bucket);
        __syncthreads();
    }
    const int per = (n + 255) / 256, from = min(n, thread * per), to = min(n, from + per);
    int above = 0, equals = 0;
    for (int i = from; i < to; ++i) {
        const unsigned u = ordered(values[place(i)]);
        above += u > kth;
        equals += u == kth;
    }
    count[thread] = above;
    equal[thread] = equals;
    __syncthreads();
    int at = 0, equals_before = 0;
    for (int other = 0; other < thread; ++other) {
        at += count[other];
        equals_before += equal[other];
    }
    at += min(equals_before, need);
    for (int i = from; i < to; ++i) {
        const unsigned u = ordered(values[place(i)]);
        if (u > kth || (u == kth && equals_before++ < need)) {
            out[at++] = place(i);
        }
    }
}

struct Plain {
    __device__ unsigned operator()(int i) const { return static_cast<unsigned>(i); }
};
