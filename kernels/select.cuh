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

// The values `values[place(i)]` as `ordered` gives them, for AHEAD i from `from` on, `step` apart, loaded at once;
// gives how many of these i are below `n`: the values past those are none.
template <int AHEAD, typename Place>
__device__ __forceinline__ int ordered_ahead(const float* values, Place place, int from, int step, int n,
                                             unsigned (&u)[AHEAD]) {
    const int held = n > from ? (n - from + step - 1) / step : 0;
    unsigned at[AHEAD];
    float value[AHEAD];
    place.ahead(from, step, held, at);
#pragma unroll
    for (int j = 0; j < AHEAD; ++j) {
        value[j] = 0.0f;
        if (j < held) {
            value[j] = values[at[j]];
        }
    }
#pragma unroll
    for (int j = 0; j < AHEAD; ++j) {
        u[j] = ordered(value[j]);
    }
    return held;
}

// The warps of a block that finds the highest values, and its threads.
constexpr int HIGHEST_WARPS = 8, HIGHEST_THREADS = 32 * HIGHEST_WARPS;

// What a block of HIGHEST_THREADS threads holds of the `n` values `values[place(i)]` as `ordered` gives them, of which a
// thread loads AHEAD at once, at most 64.
template <int AHEAD, typename Place>
struct OrderedValues {
    const float* values;
    Place place;
    int n, held;
    unsigned u[AHEAD];
    bool loaded;
    static_assert(AHEAD <= 64);

    __device__ __forceinline__ OrderedValues(const float* values, Place place, int n)
        : values(values), place(place), n(n), held(0), loaded(false) {}

    // Loads the thread's values from `from` on, once where the block holds all of them.
    __device__ __forceinline__ void load(int from) {
        if (!loaded) {
            held = ordered_ahead(values, place, from, HIGHEST_THREADS, n, u);
            loaded = n <= HIGHEST_THREADS * AHEAD;
        }
    }

    // Adds the values whose bits above the byte at `shift` are `above` to the warp's `count` of that byte.
    __device__ __forceinline__ void count_bytes(int* count, int shift, unsigned above) {
        for (int i = threadIdx.x; i < n; i += HIGHEST_THREADS * AHEAD) {
            load(i);
#pragma unroll
            for (int j = 0; j < AHEAD; ++j) {
                if (j < held && (shift == 24 || u[j] >> (shift + 8) == above)) {
                    atomicAdd(&count[u[j] >> shift & 255u], 1);
                }
            }
        }
    }

    // Writes the places of the values whose bits from `shift` on are above `kth`, and of the first `need` whose are
    // equal, in order, from `out[written]` on until `k` are written.
    __device__ __forceinline__ void write(unsigned* out, int k, unsigned kth, int shift, int written, int need) {
        // WORDS: the runs of 32 values whose places the block writes at a time.
        constexpr int WARPS = HIGHEST_WARPS, THREADS = HIGHEST_THREADS, WORDS = 2 * THREADS;
        __shared__ int sums[2][WARPS];
        __shared__ unsigned above_bits[WORDS], equal_bits[WORDS];
        const int thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
        // For 32 * WORDS values at a time: a bit each whether above the k-th, and whether its equal, then their places.
        for (int first = 0; first < n && written < k; first += 32 * WORDS) {
            const int end = min(n, first + 32 * WORDS);
            for (int i = first + thread - lane; i < end; i += THREADS * AHEAD) {
                load(i + lane);
#pragma unroll
                for (int j = 0; j < AHEAD; ++j) {
                    const unsigned above = __ballot_sync(0xffffffffu, j < held && u[j] >> shift > kth);
                    const unsigned equal = __ballot_sync(0xffffffffu, j < held && u[j] >> shift == kth);
                    const int word = (i - first) / 32 + WARPS * j;
                    if (lane == j % 32 && word < WORDS) {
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
                for (unsigned equal = equal_bits[w] & shared(w); equal != 0 && equals_before < need;
                     equal &= equal - 1) {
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
};

// Of a warp, a lane holding buckets 8 * lane to 8 * lane + 7: finds the bucket of the `need`-th highest among SOURCES
// sources' counts, how many it still needs of that bucket, and whether those are all of its values, into `found`.
template <int SOURCES>
__device__ __forceinline__ void find_bucket(const int (&count)[SOURCES][256], int need, int (&found)[3]) {
    const int lane = threadIdx.x % 32;
    int counts[8], total = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        counts[j] = 0;
#pragma unroll
        for (int source = 0; source < SOURCES; ++source) {
            counts[j] += count[source][8 * lane + j];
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

// The places `place(i)` of the `k` highest of `values[place(i)]`, i below `n`, in order of i, into `out`, the
// first equals of the k-th highest before later ones; a block of 256 threads finds the k-th a byte at a time from the
// highest, until every value left in its bucket is taken. A thread loads AHEAD values at once, at most 64.
// TODO: for few blocks, find it 12 bits at a time: 4 us less for 6,656 values on an A40, but 1 us more for 1,793.
// TODO: past 16,384 values, have a block pick the highest of each chunk and one pick among those: a layer of Mistral 5 Nano takes 50.2 us at 10,001 keys and 69.9 at 20,001, scores included (A40).
template <int AHEAD, typename Place>
__device__ void highest(const float* __restrict__ values, int n, Place place, unsigned* __restrict__ out, int k) {
    __shared__ int count[HIGHEST_WARPS][256], found[3];
    const int thread = threadIdx.x, warp = thread / 32;
    if (n <= k) {
        for (int i = thread; i < n; i += HIGHEST_THREADS) {
            out[i] = place(i);
        }
        return;
    }
    if (k == 0) {
        return;
    }
    OrderedValues<AHEAD, Place> held(values, place, n);
    unsigned kth = 0;
    int need = k, shift = 24;
    for (;; shift -= 8) {
        for (int w = 0; w < HIGHEST_WARPS; ++w) {
            count[w][thread] = 0;
        }
        __syncthreads();
        held.count_bytes(count[warp], shift, kth);
        __syncthreads();
        if (warp == 0) {
            find_bucket(count, need, found);
        }
        __syncthreads();
        kth = kth << 8 | static_cast<unsigned>(found[0]);
        need = found[1];
        if (found[2] || shift == 0) {
            break;
        }
    }
    held.write(out, k, kth, shift, 0, need);
}

// Each value at its own i.
struct Plain {
    __device__ unsigned operator()(int i) const { return static_cast<unsigned>(i); }

    // The places of AHEAD i from `from` on, `step` apart, of which the first `held` are there.
    template <int AHEAD>
    __device__ __forceinline__ void ahead(int from, int step, int, unsigned (&at)[AHEAD]) const {
#pragma unroll
        for (int j = 0; j < AHEAD; ++j) {
            at[j] = from + step * j;
        }
    }
};
