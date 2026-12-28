// The kernels of an image encoder: what a product's rows become, the learned places of patches, heads turned by the place
// of their patch, and the attention among all patches on the tensor cores, which each architecture's file instantiates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "architecture.cuh"
#include "halves.cuh"

// The curves that values are put on, by their number: that of GELU, and the one that a hyperbolic tangent comes near.
constexpr int STRAIGHT = 0, GELU = 1, GELU_BY_TANH = 2;

__device__ __forceinline__ float on_curve(float x, int curve) {
    if (curve == GELU) {
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    }
    if (curve == GELU_BY_TANH) {
        // Half of one more than a tangent is one over one more than a power of e.
        return x / (1.0f + expf(-1.5957691216057308f * (x + 0.044715f * x * x * x)));
    }
    return x;
}

// Adds to the `n` values of `rows`, `width` a row, their column's of `bias` and puts them on `curve`; they go to their
// places in `rows`, or unless `onto` is null are added to those there. A thread a value.
extern "C" __global__ void finish_rows(float* __restrict__ rows, const float* __restrict__ bias,
                                       float* __restrict__ onto, unsigned width, int curve, unsigned n) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) {
        return;
    }
    const float value = on_curve(rows[at] + bias[at % width], curve);
    if (onto != nullptr) {
        onto[at] += value;
    } else {
        rows[at] = value;
    }
}

// Adds to the `n` values of `rows`, `width` a row, those of the four rows of `learned` that `places` names for their row,
// each times its weight in `shares`. A thread a value.
extern "C" __global__ void add_places(float* __restrict__ rows, const float* __restrict__ learned,
                                      const uint4* __restrict__ places, const float4* __restrict__ shares,
                                      unsigned width, unsigned n) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) {
        return;
    }
    const unsigned row = at / width, column = at % width;
    const uint4 place = places[row];
    const float4 share = shares[row];
    const auto value = [&](unsigned place) { return learned[static_cast<size_t>(place) * width + column]; };
    rows[at] += share.x * value(place.x) + share.y * value(place.y) + share.z * value(place.z) + share.w * value(place.w);
}

// Neighbouring values of a head that a thread of turn_heads writes.
constexpr int TURNED_AT_ONCE = 2;

// Writes the queries, the keys and the values of `patches` patches from `first` on in f16, `bias` added. They lie in
// `rows` patch by patch, each part's `heads` heads of `width` values one after another, and go to `to` part by part and
// head by head, `all` patches of `stored` values, zeros past the `width`. A query's or key's value and the one half a
// head on turn as a pair, whose cosine and sine `turns` holds for each row and column of patches, a quarter of the width
// for each: by the patch's row in the first half of the pairs and by its column in the other, both of which `places`
// holds. A thread TURNED_AT_ONCE values.
extern "C" __global__ void turn_heads(const float* __restrict__ rows, const float* __restrict__ bias,
                                      const uint2* __restrict__ places, const float2* __restrict__ turns,
                                      __half* __restrict__ to, unsigned first, unsigned patches, unsigned all,
                                      unsigned heads, unsigned width, unsigned stored) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x, steps = stored / TURNED_AT_ONCE;
    const unsigned d = at % steps * TURNED_AT_ONCE, row = at / steps;
    const unsigned head = row % heads, part = row / heads % 3, patch = row / heads / 3;
    if (patch >= patches) {
        return;
    }
    float values[TURNED_AT_ONCE] = {};
    if (d < width) {
        const unsigned column = (part * heads + head) * width, half = width / 2, quarter = width / 4;
        const float* own = rows + static_cast<size_t>(patch) * 3 * heads * width + column;
        const auto value = [&](unsigned d) { return own[d] + bias[column + d]; };
        const uint2 place = places[first + patch];
#pragma unroll
        for (int k = 0; k < TURNED_AT_ONCE; ++k) {
            values[k] = value(d + k);
            if (part < 2) {
                const bool begins = d < half;
                const unsigned pair = d + k - (begins ? 0 : half);
                const float2 turn = pair < quarter ? turns[place.x * quarter + pair]
                                                   : turns[place.y * quarter + pair - quarter];
                values[k] = begins ? values[k] * turn.x - value(d + k + half) * turn.y
                                   : values[k] * turn.x + value(pair) * turn.y;
            }
        }
    }
    const size_t lines = (static_cast<size_t>(part) * heads + head) * all + first + patch;
    *reinterpret_cast<uint32_t*>(to + lines * stored + d) = pack_halves(values[0], values[1]);
}

// The warps of a block of attend_patches and its queries, 16 a warp.
constexpr int PATCH_WARPS = 4, PATCH_QUERIES = 16 * PATCH_WARPS;

// Block (PATCH_QUERIES patches, head) of PATCH_WARPS warps: the attention of the `patches` patches from `first` on among
// all `all`, on the tensor cores, f16 in and sums in f32. Their queries, keys and values lie in `prepared` as turn_heads
// writes them, D values each, and each head's `width` outputs go to its place in the patch's row of `out`. A tile of T
// keys is scored while its values are copied, and the next keys while those are summed.
template <Architecture Arch, int D, int T>
__device__ __forceinline__ void attend_patches_block(const __half* prepared, float* out, int first, int patches,
                                                     int all, int heads, int width) {
    // Chunks of 8 values of a row, and the values from one row in shared memory to the next, which put the 16 rows that a
    // warp loads at once in all of its banks alike.
    constexpr int CHUNKS = D / 8, STRIDE = CHUNKS % 8 == 0 ? D + 16 : D, THREADS = 32 * PATCH_WARPS;
    static_assert(D % 16 == 0 && STRIDE / 8 % 4 == 2 && T % 16 == 0 && T * CHUNKS % THREADS == 0);
    __shared__ __align__(16) uint16_t ks[T * STRIDE];
    __shared__ __align__(16) uint16_t vs[T * STRIDE];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const auto rows_of = [&](int part) {
        return prepared + (static_cast<size_t>(part) * heads + blockIdx.y) * all * D;
    };
    const __half *queries = rows_of(0), *keys = rows_of(1), *values = rows_of(2);
    // The lane's two rows of the products are this patch and the eighth after it.
    const int own = first + PATCH_QUERIES * blockIdx.x + 16 * warp + g, end = first + patches;
    uint32_t q[D / 16][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = own + 8 * (i & 1);
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            const __half* at = queries + static_cast<size_t>(row) * D + 16 * kk + 8 * (i >> 1) + 2 * tq;
            q[kk][i] = row < end ? *reinterpret_cast<const uint32_t*>(at) : 0u;
        }
    }
    // Starts to copy the tile of rows from `begin` of `from`, zeros past the last.
    const auto load = [&](uint16_t* to, const __half* from, int begin) {
#pragma unroll
        for (int k = 0; k < T * CHUNKS / THREADS; ++k) {
            const int i = tid + k * THREADS, r = i / CHUNKS, c = i % CHUNKS;
            const bool in = begin + r < all;
            const __half* at = from + static_cast<size_t>(in ? begin + r : 0) * D + 8 * c;
            Arch::copy_16(to + r * STRIDE + 8 * c, at, in ? 16 : 0);
        }
        Arch::copies_grouped();
    };
    const float factor = rsqrtf(static_cast<float>(width)) * 1.4426950408889634f;
    float o[D / 8][4] = {}, most[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    load(ks, keys, 0);
#pragma unroll 1
    for (int begin = 0; begin < all; begin += T) {
        load(vs, values, begin);
        Arch::template copies_pending<1>();
        __syncthreads();
        float s[T / 8][4] = {};
#pragma unroll
        for (int n = 0; n < T / 8; n += 2) {
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                // Two tiles of 8 columns for each 8 keys.
                uint32_t b[4];
                const int row = 8 * (n + (lane >> 4)) + (lane & 7), chunk = 2 * kk + ((lane >> 3) & 1);
                Arch::ldmatrix_x4(b, ks + row * STRIDE + 8 * chunk);
                Arch::mma_f16(s[n], q[kk], b[0], b[1]);
                Arch::mma_f16(s[n + 1], q[kk], b[2], b[3]);
            }
        }
        __syncthreads();
        if (begin + T < all) {
            load(ks, keys, begin + T);
        } else {
            Arch::copies_grouped();
        }
        float top[2] = {most[0], most[1]};
#pragma unroll
        for (int n = 0; n < T / 8; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool in = begin + 8 * n + 2 * tq + (e & 1) < all;
                s[n][e] = in ? s[n][e] * factor : -INFINITY;
                top[e >> 1] = fmaxf(top[e >> 1], s[n][e]);
            }
        }
        float fade[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 1));
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 2));
            fade[i] = exp2f(most[i] - top[i]);
            most[i] = top[i];
        }
        // The keys' shares of each query as operands of the products.
        uint32_t p[T / 16][4];
        float added[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < T / 8; ++n) {
            float e[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                e[k] = exp2f(s[n][k] - most[k >> 1]);
                added[k >> 1] += e[k];
            }
            p[n / 2][2 * (n % 2)] = pack_halves(e[0], e[1]);
            p[n / 2][2 * (n % 2) + 1] = pack_halves(e[2], e[3]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sum[i] = sum[i] * fade[i] + added[i];
        }
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[j][e] *= fade[e >> 1];
            }
        }
        Arch::template copies_pending<1>();
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < T / 16; ++kk) {
#pragma unroll
            for (int j = 0; j < D / 8; j += 2) {
                uint32_t v[4];
                const int row = 16 * kk + (lane & 15), chunk = j + (lane >> 4);
                Arch::ldmatrix_x4_trans(v, vs + row * STRIDE + 8 * chunk);
                Arch::mma_f16(o[j], p[kk], v[0], v[1]);
                Arch::mma_f16(o[j + 1], p[kk], v[2], v[3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
        const int row = own + 8 * i;
        if (row >= end) {
            continue;
        }
        const float inverse = 1.0f / sum[i];
        float* head = out + (static_cast<size_t>(row - first) * heads + blockIdx.y) * width;
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            const int d = 8 * j + 2 * tq;
            if (d < width) {
                *reinterpret_cast<float2*>(head + d) = make_float2(o[j][2 * i] * inverse, o[j][2 * i + 1] * inverse);
            }
        }
    }
}

// Kernel `NAME` of attend_patches_block for heads of up to D values.
#define ATTEND_PATCHES_OF(ARCH, NAME, D, T)                                                                            \
    extern "C" __global__ void __launch_bounds__(32 * PATCH_WARPS)                                                     \
        NAME(const __half* __restrict__ prepared, float* __restrict__ out, int first, int patches, int all, int heads, \
             int width) {                                                                                              \
        attend_patches_block<ARCH, D, T>(prepared, out, first, patches, all, heads, width);                            \
    }

// The attention among patches, by the width of the heads; tiles of the widest are of fewer keys, so that several blocks
// find shared memory beside each other.
#define ATTEND_PATCHES(ARCH)                              \
    ATTEND_PATCHES_OF(ARCH, attend_patches_64, 64, 64)    \
    ATTEND_PATCHES_OF(ARCH, attend_patches_80, 80, 64)    \
    ATTEND_PATCHES_OF(ARCH, attend_patches_128, 128, 32)
