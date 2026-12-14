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
// first equals of the k-th highest before later ones; a block of 256 threads finds the k-th a byte at a time from the
// highest, until every value left in its bucket is taken.
template <typename Place>
__device__ void highest(const float* values, int n, Place place, unsigned* out, int k) {
    constexpr int WARPS = 8;
    __shared__ int count[WARPS][256], found[3], sums[2 * WARPS];
    const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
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
    int need = k, shift = 24;
    for (;; shift -= 8) {
        for (int w = 0; w < WARPS; ++w) {
            count[w][thread] = 0;
        }
        __syncthreads();
        for (int i = thread; i < n; i += blockDim.x) {
            const unsigned u = ordered(values[place(i)]);
            if (shift == 24 || u >> (shift + 8) == kth) {
                atomicAdd(&count[warp][u >> shift & 255u], 1);
            }
        }
        __syncthreads();
        // The first warp finds the bucket of the need-th highest, a lane holding buckets 8 * lane to 8 * lane + 7.
        if (warp == 0) {
            int counts[8], total = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                counts[j] = 0;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                    counts[j] += count[w][8 * lane + j];
                }
                total += counts[j];
            }
            int above = total;
#pragma unroll
            for (int o = 1; o < 32; o *= 2) {
                const int later = __shfl_down_sync(0xffffffffu, above, o);
                above += lane + o < 32 ? later : 0;
            }
            above -= total;
            if (above < need && above + total >= need) {
                int bucket = 8 * lane + 7, left = need - above;
#pragma unroll
                for (int j = 7; j > 0; --j) {
                    if (bucket == 8 * lane + j && counts[j] < left) {
                        left -= counts[j];
                        bucket = 8 * lane + j - 1;
                    }
                }
                int in_bucket = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    in_bucket = bucket == 8 * lane + j ? counts[j] : in_bucket;
                }
                found[0] = bucket;
                found[1] = left;
                found[2] = left == in_bucket;
            }
        }
        __syncthreads();
        kth = kth << 8 | static_cast<unsigned>(found[0]);
        need = found[1];
        if (found[2] || shift == 0) {
            break;
        }
    }
    // Each thread's run of places, after the values above the k-th and its equals of the threads before it.
    const int per = (n + 255) / 256, from = min(n, thread * per), to = min(n, from + per);
    int above = 0, equals = 0;
    for (int i = from; i < to; ++i) {
        const unsigned u = ordered(values[place(i)]) >> shift;
        above += u > kth;
        equals += u == kth;
    }
    int above_before = above, equals_before = equals;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const int earlier_above = __shfl_up_sync(0xffffffffu, above_before, o);
        const int earlier_equals = __shfl_up_sync(0xffffffffu, equals_before, o);
        above_before += lane >= o ? earlier_above : 0;
        equals_before += lane >= o ? earlier_equals : 0;
    }
    if (lane == 31) {
        sums[warp] = above_before;
        sums[WARPS + warp] = equals_before;
    }
    __syncthreads();
    above_before -= above;
    equals_before -= equals;
    for (int w = 0; w < warp; ++w) {
        above_before += sums[w];
        equals_before += sums[WARPS + w];
    }
    int at = above_before + min(equals_before, need);
    for (int i = from; i < to; ++i) {
        const unsigned u = ordered(values[place(i)]) >> shift;
        if (u > kth || (u == kth && equals_before++ < need)) {
            out[at++] = place(i);
        }
    }
}

struct Plain {
    __device__ unsigned operator()(int i) const { return static_cast<unsigned>(i); }
};
