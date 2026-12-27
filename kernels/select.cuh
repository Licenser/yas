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

// Values of a thread of `highest` that load at once.
// TODO: time 16, and 4,096 values held in registers: 3,350 in 9.43 us for 10.68 on an A40, 1,000 tokens' 9% more on an RTX 2080 Ti.
constexpr int HIGHEST_AHEAD = 8;

// The values `values[place(i)]` as `ordered` gives them, for HIGHEST_AHEAD i from `from` on, `step` apart; `in` whether
// each i is below `n`.
template <typename Place>
__device__ __forceinline__ void ordered_ahead(const float* values, Place place, int from, int step, int n,
                                              unsigned (&u)[HIGHEST_AHEAD], bool (&in)[HIGHEST_AHEAD]) {
    unsigned at[HIGHEST_AHEAD];
    float value[HIGHEST_AHEAD];
#pragma unroll
    for (int j = 0; j < HIGHEST_AHEAD; ++j) {
        const int i = from + step * j;
        in[j] = i < n;
        at[j] = place(in[j] ? i : 0);
    }
#pragma unroll
    for (int j = 0; j < HIGHEST_AHEAD; ++j) {
        value[j] = values[at[j]];
    }
#pragma unroll
    for (int j = 0; j < HIGHEST_AHEAD; ++j) {
        u[j] = ordered(value[j]);
    }
}

// The places `place(i)` of the `k` highest of `values[place(i)]`, i below `n`, in order of i, into `out`, the
// first equals of the k-th highest before later ones; a block of 256 threads finds the k-th a byte at a time from the
// highest, until every value left in its bucket is taken.
// TODO: for few blocks, find it 12 bits at a time: 4 us less for 6,656 values on an A40, but 1 us more for 1,793.
template <typename Place>
__device__ void highest(const float* __restrict__ values, int n, Place place, unsigned* __restrict__ out, int k) {
    // WORDS: the runs of 32 values whose places the block writes at a time.
    constexpr int WARPS = 8, THREADS = 32 * WARPS, WORDS = 2 * THREADS;
    __shared__ int count[WARPS][256], found[3], sums[2][WARPS];
    __shared__ unsigned above_bits[WORDS], equal_bits[WORDS];
    const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    if (n <= k) {
        for (int i = thread; i < n; i += THREADS) {
            out[i] = place(i);
        }
        return;
    }
    if (k == 0) {
        return;
    }
    // Up to THREADS * HIGHEST_AHEAD values load once.
    unsigned u[HIGHEST_AHEAD];
    bool in[HIGHEST_AHEAD], loaded = false;
    const auto load = [&](int from) {
        if (!loaded) {
            ordered_ahead(values, place, from, THREADS, n, u, in);
            loaded = n <= THREADS * HIGHEST_AHEAD;
        }
    };
    unsigned kth = 0;
    int need = k, shift = 24;
    for (;; shift -= 8) {
        for (int w = 0; w < WARPS; ++w) {
            count[w][thread] = 0;
        }
        __syncthreads();
        for (int i = thread; i < n; i += THREADS * HIGHEST_AHEAD) {
            load(i);
#pragma unroll
            for (int j = 0; j < HIGHEST_AHEAD; ++j) {
                if (in[j] && (shift == 24 || u[j] >> (shift + 8) == kth)) {
                    atomicAdd(&count[warp][u[j] >> shift & 255u], 1);
                }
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
    // For 32 * WORDS values at a time: a bit each whether above the k-th, and whether its equal, then their places.
    int written = 0;
    for (int first = 0; first < n && written < k; first += 32 * WORDS) {
        const int end = min(n, first + 32 * WORDS);
        for (int i = first + thread - lane; i < end; i += THREADS * HIGHEST_AHEAD) {
            load(i + lane);
#pragma unroll
            for (int j = 0; j < HIGHEST_AHEAD; ++j) {
                const unsigned above = __ballot_sync(0xffffffffu, in[j] && u[j] >> shift > kth);
                const unsigned equal = __ballot_sync(0xffffffffu, in[j] && u[j] >> shift == kth);
                const int word = (i - first) / 32 + WARPS * j;
                if (lane == j && word < WORDS) {
                    above_bits[word] = above;
                    equal_bits[word] = equal;
                }
            }
        }
        __syncthreads();
        // Each thread's share of the values, at most 64, after those the threads before it take.
        const int per = (end - first + THREADS - 1) / THREADS;
        const int from = min(end - first, thread * per), to = min(end - first, from + per);
        const auto shared = [&](int w) {
            const int low = max(from - 32 * w, 0), high = min(to - 32 * w, 32);
            return 0xffffffffu >> (32 - (high - low)) << low;
        };
        int above = 0, equals = 0;
        for (int w = from / 32; 32 * w < to; ++w) {
            above += __popc(above_bits[w] & shared(w));
            equals += __popc(equal_bits[w] & shared(w));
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
            sums[0][warp] = above_before;
            sums[1][warp] = equals_before;
        }
        __syncthreads();
        above_before -= above;
        equals_before -= equals;
        int all_above = 0, all_equals = 0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            above_before += w < warp ? sums[0][w] : 0;
            equals_before += w < warp ? sums[1][w] : 0;
            all_above += sums[0][w];
            all_equals += sums[1][w];
        }
        int at = written + above_before + min(equals_before, need);
        for (int w = from / 32; 32 * w < to; ++w) {
            unsigned taken = above_bits[w] & shared(w);
            for (unsigned equal = equal_bits[w] & shared(w); equal != 0 && equals_before < need; equal &= equal - 1) {
                taken |= equal & -equal;
                ++equals_before;
            }
            for (; taken != 0; taken &= taken - 1) {
                out[at++] = place(first + 32 * w + __ffs(taken) - 1);
            }
        }
        written += all_above + min(all_equals, need);
        need -= min(all_equals, need);
        __syncthreads();
    }
}

struct Plain {
    __device__ unsigned operator()(int i) const { return static_cast<unsigned>(i); }
};
