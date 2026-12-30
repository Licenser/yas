// Multi-head latent attention: all heads of a token attend over keys they share, each a latent, which is its value too,
// and a part turned by the key's position.

#include "common.h"
#include "halves.h"
#include "parts.h"

// The dims of a latent, and of a key with its turned part; the keys a block holds at once, and its heads.
#define LATENT 512
#define LATENT_KEY (LATENT + 64)
#define TILE 8
#define HEADS 8

// How many rows of its own block token `t` attends over beside those listed, how many of `keys`, as LatentKeys in
// latent.cuh tells, and how many of its own run.
inline int first_beside_of(int t, int bits, int start, int together) {
    return together >= 0 ? together : (start + t) >> bits << bits;
}
inline int beside_of(int t, int bits, int start, int together) {
    return bits > 0 ? start + t - first_beside_of(t, bits, start, together) + 1 : 0;
}
inline int listed_of(int t, __global const ushort* keys, __global const uint* lists, __global const int* counts,
                     int stride, int bits, int start, int together) {
    const int seen = start + t + 1, beside = beside_of(t, bits, start, together);
    if (keys == 0 || lists == 0) {
        return keys == 0 ? 0 : seen;
    }
    const int blocks = counts != 0 ? counts[t] : min((seen - beside) >> bits, stride);
    return (blocks << bits) + beside;
}
inline int reached_of(int t, int start, int reach) { return min(reach, start + t + 1); }

// Block (token, eight heads, part), a warp a head: attend_latent of latent.cuh, a lane with the dims 32 apart from its
// own.
// TODO: score and sum on Xe2's matrix engine, as CUDA's kernels do on the tensor cores.
KERNEL void attend_latent(Written out, __global const float* latents, int head_stride, int token_stride,
                          __global const float* turned, __global const ushort* keys, __global const uint* lists,
                          __global const int* counts, int stride, int bits, int start, int together,
                          __global const ushort* own, int ring, int behind, int reach, int heads, __global const float* sinks, float scale,
                          __global float* parts, int part, int most_parts) {
    __local float4 tile[TILE * LATENT_KEY / 4];
    __local const float* tiled = (__local const float*)tile;
    const int blocks = heads / HEADS, t = blockIdx_x / blocks, lane = LANE;
    const int head = blockIdx_x % blocks * HEADS + threadIdx_x / 32;
    const int listed = listed_of(t, keys, lists, counts, stride, bits, start, together);
    const int reached = reached_of(t, start, reach), in_blocks = listed - beside_of(t, bits, start, together);
    const int first_own = first_beside_of(t, bits, start, together);
    const size_t list = together >= 0 ? 0 : (size_t)t * stride;
    const int begin = parts != 0 ? blockIdx_y * part : 0;
    const int end = parts != 0 ? min(listed + reached, begin + part) : listed + reached;
    if (begin >= end) {
        return;
    }
    __global const float* latent = latents + ((size_t)head * head_stride + (size_t)t * token_stride) * LATENT;
    __global const float* rest = turned + ((size_t)t * heads + head) * (LATENT_KEY - LATENT);
    float q[LATENT_KEY / 32], acc[LATENT / 32];
    #pragma unroll
    for (int i = 0; i < LATENT_KEY / 32; ++i) {
        q[i] = scale * (i < LATENT / 32 ? latent[lane + 32 * i] : rest[lane + 32 * i - LATENT]);
    }
    #pragma unroll
    for (int i = 0; i < LATENT / 32; ++i) {
        acc[i] = 0.0f;
    }
    // The sink starts the softmax of a head whose keys no other block has: its weight is one at its own score.
    const bool sink = sinks != 0 && parts == 0;
    float most = sink ? sinks[head] : -INFINITY, total = sink ? 1.0f : 0.0f;
    for (int first = begin; first < end; first += TILE) {
        const int here = min(TILE, end - first);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = threadIdx_x; i < here * LATENT_KEY / 4; i += blockDim_x) {
            const int k = first + i / (LATENT_KEY / 4);
            __global const ushort* key;
            if (k < listed) {
                size_t row = k;
                if (lists != 0) {
                    row = k < in_blocks ? ((size_t)lists[list + (k >> bits)] << bits) + (k & ((1 << bits) - 1))
                                        : (size_t)(first_own + k - in_blocks);
                }
                key = keys + row * LATENT_KEY;
            } else {
                const int before = reached - 1 - (k - listed);
                key = own + (size_t)(behind && before <= t ? ring + t - before : (start + t - before) % ring) * LATENT_KEY;
            }
            tile[i] = vload_half4(i % (LATENT_KEY / 4), (__global const half*)key);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float scores[TILE], top = most;
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float partial = 0.0f;
            #pragma unroll
            for (int i = 0; i < LATENT_KEY / 32; ++i) {
                partial += q[i] * tiled[k * LATENT_KEY + lane + 32 * i];
            }
            scores[k] = warp_sum(partial);
            top = k < here ? fmax(top, scores[k]) : top;
        }
        const float shrink = exp(most - top);
        total *= shrink;
        #pragma unroll
        for (int i = 0; i < LATENT / 32; ++i) {
            acc[i] *= shrink;
        }
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            if (k < here) {
                const float weight = exp(scores[k] - top);
                total += weight;
                #pragma unroll
                for (int i = 0; i < LATENT / 32; ++i) {
                    acc[i] += weight * tiled[k * LATENT_KEY + lane + 32 * i];
                }
            }
        }
        most = top;
    }
    const size_t at = (size_t)t * heads + head;
    if (parts == 0) {
        #pragma unroll
        for (int i = 0; i < LATENT / 32; ++i) {
            put(out, at * LATENT + lane + 32 * i, acc[i] / total);
        }
        return;
    }
    __global float* slot = parts + (at * most_parts + blockIdx_y) * part_floats(LATENT);
    if (lane == 0) {
        slot[0] = most;
        slot[1] = total;
    }
    #pragma unroll
    for (int i = 0; i < LATENT / 32; ++i) {
        slot[2 + lane + 32 * i] = acc[i];
    }
}

// Block (token, eight heads, 32 dims), a warp a head: the softmax of the head's sink and its parts in order, into its row
// of `out` and, given `rows`, into its plain int8 row there.
KERNEL void merge_latent(Written out, __global const float* parts, int part, int most_parts,
                         __global const ushort* keys, __global const uint* lists, __global const int* counts, int stride,
                         int bits, int start, int together, int reach, int heads, __global const float* sinks,
                         __global uchar* rows) {
    const int t = blockIdx_x, head = blockIdx_y * 8 + threadIdx_x / 32, d = 32 * blockIdx_z + LANE;
    if (head >= heads) {
        return;
    }
    const int seen = listed_of(t, keys, lists, counts, stride, bits, start, together) + reached_of(t, start, reach);
    const size_t at = (size_t)t * heads + head;
    __global const float* slots = parts + at * most_parts * part_floats(LATENT);
    const float value = merged(slots, (seen + part - 1) / part, LATENT, d, sinks != 0 ? sinks[head] : -INFINITY);
    put(out, at * LATENT + d, value);
    if (rows != 0) {
        round_group(value, rows + at * int8_row_bytes(LATENT), LATENT, d / 32, LANE);
    }
}

// gate_heads of latent.cuh: the heads' rows of `width` values in `rows`, each value times the sigmoid of its own in
// `gates`, a token's heads one after another in `out`. A thread a value.
KERNEL void gate_heads(__global const float* rows, int head_stride, int token_stride, __global const float* gates,
                       __global float* out, int tokens, int heads, int width) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x, row = i / width;
    if (row >= (size_t)tokens * heads) {
        return;
    }
    const size_t from = row % heads * head_stride + row / heads * token_stride;
    out[i] = rows[from * width + i % width] * sigmoid(gates[i]);
}
