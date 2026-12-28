// The kernels of an image encoder: what a product's rows become, the learned places of patches, heads turned by the place
// of their patch, and the attention among all patches.

#include "common.h"

// The curves that values are put on, by their number: that of GELU, and the one that a hyperbolic tangent comes near.
#define STRAIGHT 0
#define GELU 1
#define GELU_BY_TANH 2

inline float on_curve(float x, int curve) {
    if (curve == GELU) {
        return 0.5f * x * (1.0f + erf(x * 0.7071067811865475f));
    }
    if (curve == GELU_BY_TANH) {
        // Half of one more than a tangent is one over one more than a power of e.
        return x / (1.0f + exp(-1.5957691216057308f * (x + 0.044715f * x * x * x)));
    }
    return x;
}

// Adds to the `n` values of `rows`, `width` a row, their column's of `bias` and puts them on `curve`; they go to their
// places in `rows`, or unless `onto` is null are added to those there. A thread a value.
KERNEL void finish_rows(__global float* restrict rows, __global const float* restrict bias,
                        __global float* restrict onto, uint width, int curve, uint n) {
    const uint at = (uint)(blockIdx_x * blockDim_x + threadIdx_x);
    if (at >= n) {
        return;
    }
    const float value = on_curve(rows[at] + bias[at % width], curve);
    if (onto != 0) {
        onto[at] += value;
    } else {
        rows[at] = value;
    }
}

// Adds to the `n` values of `rows`, `width` a row, those of the four rows of `learned` that `places` names for their row,
// each times its weight in `shares`. A thread a value.
KERNEL void add_places(__global float* restrict rows, __global const float* restrict learned,
                       __global const uint4* restrict places, __global const float4* restrict shares, uint width,
                       uint n) {
    const uint at = (uint)(blockIdx_x * blockDim_x + threadIdx_x);
    if (at >= n) {
        return;
    }
    const uint column = at % width;
    const uint4 place = places[at / width];
    const float4 values = (float4)(learned[(size_t)place.x * width + column], learned[(size_t)place.y * width + column],
                                   learned[(size_t)place.z * width + column], learned[(size_t)place.w * width + column]);
    rows[at] += dot(shares[at / width], values);
}

// Neighbouring values of a head that a thread of turn_heads writes.
#define TURNED_AT_ONCE 2

// Writes the queries, the keys and the values of `patches` patches from `first` on in f16, `bias` added. They lie in
// `rows` patch by patch, each part's `heads` heads of `width` values one after another, and go to `to` part by part and
// head by head, `all` patches of `stored` values, zeros past the `width`. A query's or key's value and the one half a
// head on turn as a pair, whose cosine and sine `turns` holds for each row and column of patches, a quarter of the width
// for each: by the patch's row in the first half of the pairs and by its column in the other, both of which `places`
// holds. A thread TURNED_AT_ONCE values.
KERNEL void turn_heads(__global const float* restrict rows, __global const float* restrict bias,
                       __global const uint2* restrict places, __global const float2* restrict turns,
                       __global ushort* restrict to, uint first, uint patches, uint all, uint heads, uint width,
                       uint stored) {
    const uint at = (uint)(blockIdx_x * blockDim_x + threadIdx_x), steps = stored / TURNED_AT_ONCE;
    const uint d = at % steps * TURNED_AT_ONCE, row = at / steps;
    const uint head = row % heads, part = row / heads % 3, patch = row / heads / 3;
    if (patch >= patches) {
        return;
    }
    float values[TURNED_AT_ONCE] = {0.0f, 0.0f};
    if (d < width) {
        const uint column = (part * heads + head) * width, half_ = width / 2, quarter = width / 4;
        __global const float* own = rows + (size_t)patch * 3 * heads * width + column;
        const uint2 place = places[first + patch];
        #pragma unroll
        for (int k = 0; k < TURNED_AT_ONCE; ++k) {
            values[k] = own[d + k] + bias[column + d + k];
            if (part < 2) {
                const bool begins = d < half_;
                const uint pair = d + k - (begins ? 0 : half_), other = begins ? pair + half_ : pair;
                const float2 turn = pair < quarter ? turns[place.x * quarter + pair]
                                                   : turns[place.y * quarter + pair - quarter];
                const float beside = own[other] + bias[column + other];
                values[k] = values[k] * turn.x + (begins ? -beside : beside) * turn.y;
            }
        }
    }
    const size_t lines = ((size_t)part * heads + head) * all + first + patch;
    *(__global uint*)(to + lines * stored + d) = f2h(values[0]) | (uint)f2h(values[1]) << 16;
}

// The queries of a block of attend_patches, and the keys of a tile.
#define PATCH_QUERIES 64
#define PATCH_KEYS 32

// Defines `name`, block (PATCH_QUERIES patches, head) of 128 threads: the attention of the `patches` patches from `first`
// on among all `all`, in f32 from f16. Their queries, keys and values lie in `prepared` as turn_heads writes them, D
// values each, and each head's `width` outputs go to its place in the patch's row of `out`. Two neighbouring threads
// take a query, each half its values.
// TODO: score and sum the tiles on Xe2's matrix engine, timed on an Arc card.
#define ATTEND_PATCHES(name, D)                                                                                      \
    KERNEL_HOLDING void name(__global const ushort* restrict prepared, __global float* restrict out, int first,      \
                             int patches, int all, int heads, int width) {                                           \
        /* Aligned for the wide loads that the compilers make of a row's words. */                                   \
        __local ushort ks[PATCH_KEYS][D] __attribute__((aligned(16)));                                               \
        __local ushort vs[PATCH_KEYS][D] __attribute__((aligned(16)));                                               \
        const int tid = threadIdx_x, side = tid % 2;                                                                 \
        const size_t head = (size_t)blockIdx_y, part = (size_t)all * D;                                              \
        __global const ushort* const queries = prepared + head * part;                                               \
        __global const uint* const keys = (__global const uint*)(queries + heads * part);                            \
        __global const uint* const values = (__global const uint*)(queries + 2 * heads * part);                      \
        const int own = PATCH_QUERIES * blockIdx_x + tid / 2;                                                        \
        const bool asks = own < patches;                                                                             \
        uint q[D / 4];                                                                                               \
        __global const uint* from =                                                                                  \
            (__global const uint*)(queries + (size_t)(first + (asks ? own : 0)) * D + side * (D / 2));               \
        _Pragma("unroll") for (int i = 0; i < D / 4; ++i) {                                                          \
            q[i] = from[i];                                                                                          \
        }                                                                                                            \
        const float factor = rsqrt((float)width) * 1.4426950408889634f;                                              \
        float o[D / 2], most = -INFINITY, sum = 0.0f;                                                                \
        _Pragma("unroll") for (int i = 0; i < D / 2; ++i) {                                                          \
            o[i] = 0.0f;                                                                                             \
        }                                                                                                            \
        for (int begin = 0; begin < all; begin += PATCH_KEYS) {                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                            \
            for (int i = tid; i < PATCH_KEYS * D / 2; i += 2 * PATCH_QUERIES) {                                      \
                const int k = i / (D / 2), c = i % (D / 2);                                                          \
                const bool in = begin + k < all;                                                                     \
                const size_t at = (size_t)(in ? begin + k : 0) * (D / 2) + c;                                        \
                ((__local uint*)ks[k])[c] = in ? keys[at] : 0u;                                                      \
                ((__local uint*)vs[k])[c] = in ? values[at] : 0u;                                                    \
            }                                                                                                        \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                            \
            float s[PATCH_KEYS], top = most;                                                                         \
            for (int k = 0; k < PATCH_KEYS; ++k) {                                                                   \
                __local const uint* key = (__local const uint*)ks[k] + side * (D / 4);                               \
                float partial = 0.0f;                                                                                \
                _Pragma("unroll") for (int i = 0; i < D / 4; ++i) {                                                  \
                    partial = fma(from_f16((ushort)q[i]), from_f16((ushort)key[i]), partial);                        \
                    partial = fma(from_f16((ushort)(q[i] >> 16)), from_f16((ushort)(key[i] >> 16)), partial);        \
                }                                                                                                    \
                s[k] = begin + k < all ? (partial + shfl_xor_f(partial, 1)) * factor : -INFINITY;                    \
                top = fmax(top, s[k]);                                                                               \
            }                                                                                                        \
            const float fade = exp2(most - top);                                                                     \
            most = top;                                                                                              \
            float added = 0.0f;                                                                                      \
            _Pragma("unroll") for (int i = 0; i < D / 2; ++i) {                                                      \
                o[i] *= fade;                                                                                        \
            }                                                                                                        \
            for (int k = 0; k < PATCH_KEYS; ++k) {                                                                   \
                const float e = exp2(s[k] - top);                                                                    \
                added += e;                                                                                          \
                const float share = from_f16(f2h(e));                                                                \
                __local const ushort* value = vs[k] + side * (D / 2);                                                \
                _Pragma("unroll") for (int i = 0; i < D / 2; ++i) {                                                  \
                    o[i] = fma(share, from_f16(value[i]), o[i]);                                                     \
                }                                                                                                    \
            }                                                                                                        \
            sum = sum * fade + added;                                                                                \
        }                                                                                                            \
        if (!asks) {                                                                                                 \
            return;                                                                                                  \
        }                                                                                                            \
        __global float* to = out + ((size_t)own * heads + head) * width + side * (D / 2);                            \
        for (int i = 0; i < D / 2 && side * (D / 2) + i < width; ++i) {                                              \
            to[i] = o[i] / sum;                                                                                      \
        }                                                                                                            \
    }

ATTEND_PATCHES(attend_patches_64, 64)
ATTEND_PATCHES(attend_patches_80, 80)
ATTEND_PATCHES(attend_patches_128, 128)
