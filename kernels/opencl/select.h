// Picks over scores that any model's indexer runs: which index keys a query sees, and the highest of a row of
// scores.

#pragma once

#include "common.h"

// How many index keys a query at `position` sees: those of the groups done by its own token.
inline int seen(int position, int ratio, int key_count) { return min((position + 1) / ratio, key_count); }

// A float as an unsigned integer in the same order.
inline uint ordered(float value) {
    const uint bits = as_uint(value);
    return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

// Where the i-th of the values `highest` picks from lies: at i, or with `blocks` given, in block `blocks[i /
// block]` of `block` values.
typedef struct {
    __global const uint* blocks;
    int block;
} Place;

inline uint place_of(Place place, int i) {
    return place.blocks == 0 ? (uint)i : place.blocks[i / place.block] * place.block + i % place.block;
}

// The most values a thread of `highest` loads at once.
#define MOST_AHEAD 64

// The values `values[place(i)]` as `ordered` gives them, for `ahead` i from `from` on, `step` apart, loaded at once;
// `held` is how many of these i are below `n`: the values past those are none. Once all `n` fit a load, they load only
// the first time.
inline void ordered_ahead(__global const float* values, Place place, int from, int step, int n, const int ahead,
                          uint* u, int* held, bool* loaded) {
    if (*loaded) {
        return;
    }
    *held = n > from ? (n - from + step - 1) / step : 0;
    uint at[MOST_AHEAD];
    float value[MOST_AHEAD];
    for (int j = 0; j < ahead; ++j) {
        const int i = from + step * j;
        at[j] = place.blocks == 0 ? (uint)i : place_of(place, j < *held ? i : 0);
    }
    for (int j = 0; j < ahead; ++j) {
        value[j] = j < *held ? values[at[j]] : 0.0f;
    }
    for (int j = 0; j < ahead; ++j) {
        u[j] = ordered(value[j]);
    }
    *loaded = n <= step * ahead;
}

// The bits of word `w` of the values from `from` to `to`.
inline uint shared_bits(int from, int to, int w) {
    const int low = max(from - 32 * w, 0), high = min(to - 32 * w, 32);
    return high > low ? 0xffffffffu >> (32 - (high - low)) << low : 0u;
}

// The local memory of `highest`, which the kernel that picks declares.
struct HighestShared {
    int count[8][256], found[3], sums[2][8];
    uint above_bits[512], equal_bits[512];
};

// The places `place(i)` of the `k` highest of `values[place(i)]`, i below `n`, in order of i, into `out`, the
// first equals of the k-th highest before later ones; a block of 256 threads finds the k-th a byte at a time
// from the highest, until every value left in its bucket is taken. A thread loads `ahead` values at once, a constant.
inline void highest(__global const float* restrict values, int n, Place place, __global uint* restrict out, int k,
                    const int ahead, __local struct HighestShared* s) {
    // WORDS: the runs of 32 values whose places the block writes at a time.
    const int WARPS = 8, THREADS = 32 * WARPS, WORDS = 2 * THREADS;
    const int thread = threadIdx_x, lane = thread % 32, warp = thread / 32;
    if (n <= k) {
        for (int i = thread; i < n; i += THREADS) {
            out[i] = place_of(place, i);
        }
        return;
    }
    if (k == 0) {
        return;
    }
    // Up to THREADS * ahead values load once.
    uint u[MOST_AHEAD];
    int held = 0;
    bool loaded = false;
    uint kth = 0;
    int need = k, shift = 24;
    for (;; shift -= 8) {
        for (int w = 0; w < WARPS; ++w) {
            s->count[w][thread] = 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = thread; i < n; i += THREADS * ahead) {
            ordered_ahead(values, place, i, THREADS, n, ahead, u, &held, &loaded);
            for (int j = 0; j < ahead; ++j) {
                if (j < held && (shift == 24 || u[j] >> (shift + 8) == kth)) {
                    atomic_inc(&s->count[warp][u[j] >> shift & 255u]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // The first warp finds the bucket of the need-th highest, a lane holding buckets 8 * lane to 8 * lane + 7.
        if (warp == 0) {
            int counts[8], total = 0;
            for (int j = 0; j < 8; ++j) {
                counts[j] = 0;
                for (int w = 0; w < WARPS; ++w) {
                    counts[j] += s->count[w][8 * lane + j];
                }
                total += counts[j];
            }
            int above = total;
            for (int o = 1; o < 32; o *= 2) {
                const int later = shfl_down_i(above, o);
                above += lane + o < 32 ? later : 0;
            }
            above -= total;
            if (above < need && above + total >= need) {
                int bucket = 8 * lane + 7, left = need - above;
                for (int j = 7; j > 0; --j) {
                    if (bucket == 8 * lane + j && counts[j] < left) {
                        left -= counts[j];
                        bucket = 8 * lane + j - 1;
                    }
                }
                int in_bucket = 0;
                for (int j = 0; j < 8; ++j) {
                    in_bucket = bucket == 8 * lane + j ? counts[j] : in_bucket;
                }
                s->found[0] = bucket;
                s->found[1] = left;
                s->found[2] = left == in_bucket;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        kth = kth << 8 | (uint)s->found[0];
        need = s->found[1];
        if (s->found[2] || shift == 0) {
            break;
        }
    }
    // For 32 * WORDS values at a time: a bit each whether above the k-th, and whether its equal, then their places.
    int written = 0;
    for (int first = 0; first < n && written < k; first += 32 * WORDS) {
        const int end = min(n, first + 32 * WORDS);
        for (int i = first + thread - lane; i < end; i += THREADS * ahead) {
            ordered_ahead(values, place, i + lane, THREADS, n, ahead, u, &held, &loaded);
            for (int j = 0; j < ahead; ++j) {
                const uint above = ballot(j < held && u[j] >> shift > kth);
                const uint equal = ballot(j < held && u[j] >> shift == kth);
                const int word = (i - first) / 32 + WARPS * j;
                if (lane == j % 32 && word < WORDS) {
                    s->above_bits[word] = above;
                    s->equal_bits[word] = equal;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Each thread's share of the values, at most 64, after those the threads before it take.
        const int per = (end - first + THREADS - 1) / THREADS;
        const int from = min(end - first, thread * per), to = min(end - first, from + per);
        int above = 0, equals = 0;
        for (int w = from / 32; 32 * w < to; ++w) {
            above += popcount(s->above_bits[w] & shared_bits(from, to, w));
            equals += popcount(s->equal_bits[w] & shared_bits(from, to, w));
        }
        int above_before = above, equals_before = equals;
        for (int o = 1; o < 32; o *= 2) {
            const int earlier_above = shfl_up_i(above_before, o);
            const int earlier_equals = shfl_up_i(equals_before, o);
            above_before += lane >= o ? earlier_above : 0;
            equals_before += lane >= o ? earlier_equals : 0;
        }
        if (lane == 31) {
            s->sums[0][warp] = above_before;
            s->sums[1][warp] = equals_before;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        above_before -= above;
        equals_before -= equals;
        int all_above = 0, all_equals = 0;
        for (int w = 0; w < WARPS; ++w) {
            above_before += w < warp ? s->sums[0][w] : 0;
            equals_before += w < warp ? s->sums[1][w] : 0;
            all_above += s->sums[0][w];
            all_equals += s->sums[1][w];
        }
        int at = written + above_before + min(equals_before, need);
        for (int w = from / 32; 32 * w < to; ++w) {
            uint taken = s->above_bits[w] & shared_bits(from, to, w);
            for (uint equal = s->equal_bits[w] & shared_bits(from, to, w); equal != 0 && equals_before < need;
                 equal &= equal - 1) {
                taken |= equal & -equal;
                ++equals_before;
            }
            for (; taken != 0; taken &= taken - 1) {
                out[at++] = place_of(place, first + 32 * w + 31 - (int)clz(taken & -taken));
            }
        }
        written += all_above + min(all_equals, need);
        need -= min(all_equals, need);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
