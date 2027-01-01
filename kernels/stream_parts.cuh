// Sums over the columns of tokens' residual streams, by which a hyper-connection weighs the streams: one launch writes
// them and leaves the sums of each part of their columns, the next adds up a token's parts.

#pragma once

#include <cstddef>

#include "reduce.cuh"

// The copies of a token's residual stream.
constexpr int COPIES = 4;

// Most tokens a block of `stream_parts` takes, and the warps of its blocks.
// TODO: time a few tokens in warps of their own: one after another, each further one takes a launch 0.5 us on an A40.
constexpr int STREAM_RUN = 96, STREAM_WARPS = 4;

// Lanes HALF apart give each other the half of their first 2 HALF values that the other keeps, and
// add what they get to the half they keep.
template <int HALF>
__device__ __forceinline__ void swap_halves(float (&v)[32], int lane) {
    const bool upper = (lane & HALF) != 0;
#pragma unroll
    for (int k = 0; k < HALF; ++k) {
#ifdef __HIP__
        // Both are read before the choice, so that `v` stays in registers.
        const float low = v[k], high = v[k + HALF];
        const float send = upper ? low : high, keep = upper ? high : low;
#else
        const float send = upper ? v[k] : v[k + HALF];
        const float keep = upper ? v[k + HALF] : v[k];
#endif
        v[k] = keep + __shfl_xor_sync(0xffffffffu, send, HALF);
    }
}

// The sum over the warp of value `lane` of each lane's 32, in lane `lane`: each step adds the
// partial sums `warp_sum` adds at that step, so every sum has its bits.
__device__ __forceinline__ float warp_sums(float (&v)[32]) {
    const int lane = threadIdx.x % 32;
    swap_halves<16>(v, lane);
    swap_halves<8>(v, lane);
    swap_halves<4>(v, lane);
    swap_halves<2>(v, lane);
    swap_halves<1>(v, lane);
    return v[0];
}

// The product of a column's streams `r` with a row's floats `w` for them.
__device__ __forceinline__ float projected(const float (&w)[COPIES], const float (&r)[COPIES]) {
    float product = 0.0f;
#pragma unroll
    for (int s = 0; s < COPIES; ++s) {
        product += w[s] * r[s];
    }
    return product;
}

// For the `run` tokens from token blockIdx.y * run on, up to `tokens`, a column a thread from column blockIdx.x *
// blockDim.x on: `turn(k, f, r)` writes a token's row of `f` into its column's streams `r`, by its WEIGHTS floats `k` of
// `c`, unless `f` is null, where `c` may be too; then `sum(token, j, k, r, w, partial)` leaves the warp's sums in the 32 floats `partial`, `w`
// being column `j` of the first `rows` of the ROWS rows of COPIES * n floats of `project`, unless that is null. The
// first `sums` of them, added up over the warps, go into the part's place in `parts`. A token's sums are the same bits
// whatever run of tokens its block takes.
template <int WEIGHTS, int ROWS>
__device__ __forceinline__ void stream_parts(const float* __restrict__ f, float* __restrict__ x,
                                             const float* __restrict__ c, const float* __restrict__ project, int rows,
                                             float* __restrict__ parts, int n, int tokens, int run, int sums,
                                             const auto& turn, const auto& sum) {
    // A token's sums by warp, in one of two halves, so that the warps write a token's sums while others still read the
    // token's before.
    __shared__ float partial[2][STREAM_WARPS][32];
    __shared__ float ks[STREAM_RUN][WEIGHTS];
    const int begin = blockIdx.y * run, end = min(tokens, begin + run);
    const int held = c != nullptr ? (end - begin) * WEIGHTS : 0;
    for (int i = threadIdx.x; i < held; i += blockDim.x) {
        ks[i / WEIGHTS][i % WEIGHTS] = c[static_cast<size_t>(begin) * WEIGHTS + i];
    }
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const bool on = j < n;
    // The projection's rows go out first, so their reads overlap the streams'; a column past `n` reads column 0 and
    // weighs it by its zero streams.
    const int at = on ? j : 0;
    float w[ROWS][COPIES] = {};
    if (project != nullptr) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (i < rows) {
#pragma unroll
                for (int s = 0; s < COPIES; ++s) {
                    w[i][s] = project[(static_cast<size_t>(i) * COPIES + s) * n + at];
                }
            }
        }
    }
    // The next token's streams and output load while the block sums this one's.
    float r_next[COPIES] = {}, f_next = 0.0f;
    const auto fetch = [&](int token) {
        if (on) {
            const float* streams = x + static_cast<size_t>(token) * COPIES * n;
#pragma unroll
            for (int s = 0; s < COPIES; ++s) {
                r_next[s] = streams[s * n + j];
            }
            if (f != nullptr) {
                f_next = f[static_cast<size_t>(token) * n + j];
            }
        }
    };
    fetch(begin);
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int token = begin, half = 0; token < end; ++token, half ^= 1) {
        const float* k = ks[token - begin];
        float* streams = x + static_cast<size_t>(token) * COPIES * n;
        float r[COPIES];
#pragma unroll
        for (int s = 0; s < COPIES; ++s) {
            r[s] = r_next[s];
        }
        const float added = f_next;
        if (token + 1 < end) {
            fetch(token + 1);
        }
        if (on && f != nullptr) {
            turn(k, added, r);
#pragma unroll
            for (int s = 0; s < COPIES; ++s) {
                streams[s * n + j] = r[s];
            }
        }
        sum(token, j, k, r, w, partial[half][warp]);
        __syncthreads();
        // Each warp adds up its share of the sums over the warps.
        const int each = (sums + STREAM_WARPS - 1) / STREAM_WARPS, i = warp * each + lane;
        if (lane < each && i < sums) {
            float total = 0.0f;
#pragma unroll
            for (int from = 0; from < STREAM_WARPS; ++from) {
                total += partial[half][from][i];
            }
            parts[(static_cast<size_t>(token) * gridDim.x + blockIdx.x) * sums + i] = total;
        }
    }
}

// Parts a thread of `parts_sum` loads at once.
constexpr int PARTS_AHEAD = 8;

// Sum `i` of the `count` parts of `stride` sums each, in eight neighbouring lanes, each adding every eighth part; the
// threads past the first `wanted` sums add nothing.
__device__ __forceinline__ float parts_sum(const float* parts, int count, int stride, int wanted) {
    const int i = threadIdx.x / 8, eighth = threadIdx.x % 8;
    float total = 0.0f;
    if (i < wanted) {
        // Several parts load at once, then add up in order.
        for (int first = eighth; first < count; first += 8 * PARTS_AHEAD) {
            float ahead[PARTS_AHEAD];
#pragma unroll
            for (int j = 0; j < PARTS_AHEAD; ++j) {
                const int p = first + 8 * j;
                ahead[j] = p < count ? parts[p * stride + i] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < PARTS_AHEAD; ++j) {
                total += ahead[j];
            }
        }
    }
    total += __shfl_xor_sync(0xffffffffu, total, 1);
    total += __shfl_xor_sync(0xffffffffu, total, 2);
    total += __shfl_xor_sync(0xffffffffu, total, 4);
    return total;
}
