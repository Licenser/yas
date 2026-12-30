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

// How many rows of `keys` token `t` attends over, as LatentKeys in latent.cuh tells, and how many of its own run.
inline int listed_of(int t, __global const uint* lists, __global const int* counts, int stride, int start) {
    const int seen = start + t + 1;
    return counts != 0 ? counts[t] : lists != 0 ? min(seen, stride) : seen;
}
inline int reached_of(int t, int start, int reach) { return min(reach, start + t + 1); }

// Block (token, eight heads, part), a warp a head: attend_latent of latent.cuh, a lane with the dims 32 apart from its
// own.
// TODO: score and sum on Xe2's matrix engine, as CUDA's kernels do on the tensor cores.
KERNEL void attend_latent(Written out, __global const float* latents, int head_stride, int token_stride,
                          __global const float* turned, __global const ushort* keys, __global const uint* lists,
                          __global const int* counts, int stride, int start, __global const ushort* own, int ring,
                          int reach, int heads, float scale, __global float* parts, int part, int most_parts) {
    __local float4 tile[TILE * LATENT_KEY / 4];
    __local const float* tiled = (__local const float*)tile;
    const int blocks = heads / HEADS, t = blockIdx_x / blocks, lane = LANE;
    const int head = blockIdx_x % blocks * HEADS + threadIdx_x / 32;
    const int listed = listed_of(t, lists, counts, stride, start), reached = reached_of(t, start, reach);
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
    float most = -INFINITY, total = 0.0f;
    for (int first = begin; first < end; first += TILE) {
        const int here = min(TILE, end - first);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = threadIdx_x; i < here * LATENT_KEY / 4; i += blockDim_x) {
            const int k = first + i / (LATENT_KEY / 4);
            __global const ushort* key;
            if (k < listed) {
                key = keys + (lists != 0 ? lists[(size_t)t * stride + k] : (size_t)k) * LATENT_KEY;
            } else {
                const int before = reached - 1 - (k - listed);
                key = own + (size_t)(before <= t ? ring + t - before : (start + t - before) % ring) * LATENT_KEY;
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

// Block (token, eight heads, 32 dims), a warp a head: the softmax of the head's parts in order, into its row of `out`
// and, given `rows`, into its plain int8 row there.
KERNEL void merge_latent(Written out, __global const float* parts, int part, int most_parts,
                         __global const uint* lists, __global const int* counts, int stride, int start, int reach,
                         int heads, __global uchar* rows) {
    const int t = blockIdx_x, head = blockIdx_y * 8 + threadIdx_x / 32, d = 32 * blockIdx_z + LANE;
    if (head >= heads) {
        return;
    }
    const int seen = listed_of(t, lists, counts, stride, start) + reached_of(t, start, reach);
    const size_t at = (size_t)t * heads + head;
    __global const float* slots = parts + at * most_parts * part_floats(LATENT);
    const float value = merged(slots, (seen + part - 1) / part, LATENT, d, -INFINITY);
    put(out, at * LATENT + d, value);
    if (rows != 0) {
        round_group(value, rows + at * int8_row_bytes(LATENT), LATENT, d / 32, LANE);
    }
}
