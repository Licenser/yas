// The routes of many tokens from logits of f16 products: those that may be among the picked are worked out anew in
// f32, so that the picks and weights are the bits of route after the product in f32.

#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "route.cuh"

// Columns whose products a chain of a sum adds, as in tiled_products; the most chains of a row; and the experts whose
// chains a block holds at once.
constexpr int CHAIN = 32, MOST_CHAINS = 256, EXACT_AT_ONCE = 16;
// Neighbouring experts of which only the best counts towards the least a pick must reach.
constexpr int LEAGUE = 8;

// The number that ranks an expert of `logit`.
__device__ __forceinline__ float ranked_by(float logit, float bias, int score_by) {
    return (score_by == SCORE_SIGMOID_LOGIT ? logit : score_of(logit, score_by)) + bias;
}

// How far a bf16 row's logit in f16 may lie from that in f32, per norm of row and token: the token rounds by 2^-11 of a
// value and an addition by 2^-23 of the values so far; the last factor covers these errors' products and the norms' own.
__device__ __forceinline__ float apart_by(int cols) {
    return (0x1p-11f + (cols + cols / CHAIN + 64) * 0x1p-23f) * 0x1.01p0f;
}

// Block (token) of a thread an expert, or a chain where those are more: the ids and weights that route gives from the
// products in f32 of the token of `x` with the rows `w`, from those in f16, `near`, and the rows' `norms`.
extern "C" __global__ void route_near_bf16(const float* near, const float* x, const uint16_t* w, const float* norms,
                                           const float* bias, unsigned* ids, float* weights, int experts, int cols,
                                           int used, int normalize, float scale, int score_by) {
    __shared__ __align__(16) float sums[EXACT_AT_ONCE][MOST_CHAINS];
    __shared__ __align__(16) float values[1024];
    __shared__ uint16_t listed[1024];
    __shared__ int before[33];
    __shared__ float picked[32];
    __shared__ unsigned picked_id[32];
    __shared__ float least;
    const size_t token = blockIdx.x;
    const int e = threadIdx.x, lane = e % 32, warp = e / 32, threads = blockDim.x, chains = cols / CHAIN;
    // A thread's stretch of the token's row, whose products with an expert's it adds in order.
    const int chain = e % chains, group = e / chains, groups = threads / chains;
    const float4* own = reinterpret_cast<const float4*>(x + token * cols + chain * CHAIN);
    const float logit = e < experts ? near[token * experts + e] : -INFINITY;
    const float by_norm = e < experts ? norms[e] : 0.0f, added = e < experts ? bias[e] : 0.0f;
    float squares = 0.0f;
    if (group == 0) {
#pragma unroll 4
        for (int k = 0; k < CHAIN / 4; ++k) {
            const float4 v = own[k];
            squares += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    const float norm = sqrtf(block_sum(squares));
    // The least and the most the expert may rank by; any where its logit in f16 is no number.
    float low = -INFINITY, high = -INFINITY;
    if (e < experts) {
        // Values below f16's normal ones are off by 2^-25 each, so the sums by 2^-18 of the other side's norm.
        const float off = apart_by(cols) * norm * by_norm + 0x1p-18f * (norm + by_norm);
        low = ranked_by(logit - off, added, score_by);
        high = ranked_by(logit + off, added, score_by);
        const float slack = 0x1p-19f * (fmaxf(fabsf(low - added), fabsf(high - added)) + fabsf(added)) + 0x1p-120f;
        const bool known = fabsf(logit) + off < INFINITY;
        low = known ? low - slack : -INFINITY;
        high = known ? high + slack : INFINITY;
    }
    // As many leagues' best reach the `used`-th of them, so no expert below it is picked.
    float best = low;
#pragma unroll
    for (int offset = LEAGUE / 2; offset > 0; offset /= 2) {
        best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, offset));
    }
    const int leagues = threads / LEAGUE;
    if (e % LEAGUE == 0) {
        values[e / LEAGUE] = best;
    }
    if (e == 0) {
        least = -INFINITY;
        before[0] = 0;
    }
    __syncthreads();
    if (e < leagues) {
        const float mine = values[e];
        int place = 0;
#pragma unroll 4
        for (int i = 0; i < leagues; i += 4) {
            const float4 v = *reinterpret_cast<const float4*>(&values[i]);
            place += (v.x > mine) | ((v.x == mine) & (i < e));
            place += (v.y > mine) | ((v.y == mine) & (i + 1 < e));
            place += (v.z > mine) | ((v.z == mine) & (i + 2 < e));
            place += (v.w > mine) | ((v.w == mine) & (i + 3 < e));
        }
        if (place == used - 1) {
            least = mine;
        }
    }
    __syncthreads();
    // The experts that may be among the picked, a warp's after those of the warps before it.
    const bool may = e < experts && high >= least;
    const unsigned votes = __ballot_sync(0xffffffffu, may);
    if (lane == 0) {
        before[warp + 1] = __popc(votes);
    }
    __syncthreads();
    int place = __popc(votes & ((1u << lane) - 1)), count = 0;
#pragma unroll 8
    for (int i = 0; i <= threads / 32; ++i) {
        const int n = before[i];
        count += n;
        place += i <= warp ? n : 0;
    }
    if (may) {
        listed[place] = e;
    }
    if (e < 32) {
        picked[e] = 0.0f;
        picked_id[e] = 0x7fffffffu;
    }
    __syncthreads();
    for (int first = 0; first < count; first += EXACT_AT_ONCE) {
        const int end = min(count, first + EXACT_AT_ONCE);
        for (int c = first + group; group < groups && c < end; c += groups) {
            const size_t at = static_cast<size_t>(listed[c]) * cols + chain * CHAIN;
            const uint4* row = reinterpret_cast<const uint4*>(w + at);
            uint4 q[CHAIN / 8];
#pragma unroll
            for (int k = 0; k < CHAIN / 8; ++k) {
                q[k] = row[k];
            }
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < CHAIN / 8; ++k) {
                const uint32_t pairs[4] = {q[k].x, q[k].y, q[k].z, q[k].w};
                const float4 u = own[2 * k], v = own[2 * k + 1];
                const float a[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // A bf16 is the upper half of its float.
                    sum = fmaf(a[2 * j], __uint_as_float(pairs[j] << 16), sum);
                    sum = fmaf(a[2 * j + 1], __uint_as_float(pairs[j] & 0xFFFF0000u), sum);
                }
            }
            sums[c - first][chain] = sum;
        }
        __syncthreads();
        if (e < end - first) {
            float all = 0.0f;
#pragma unroll 4
            for (int k = 0; k < chains; k += 4) {
                const float4 four = *reinterpret_cast<const float4*>(&sums[e][k]);
                all += four.x;
                all += four.y;
                all += four.z;
                all += four.w;
            }
            values[first + e] = all;
        }
        __syncthreads();
    }
    float* ranked = reinterpret_cast<float*>(sums);
    const int id = e < count ? listed[e] : 0;
    const float exact = e < count ? values[e] : 0.0f;
    const float mine = e < count ? ranked_by(exact, bias[id], score_by) : -INFINITY;
    if (e < count) {
        ranked[e] = mine;
    }
    __syncthreads();
    if (mine > -INFINITY) {
        int rank = 0;
#pragma unroll 4
        for (int j = 0; j < count; ++j) {
            const float other = ranked[j];
            rank += (other > mine) | ((other == mine) & (j < e));
        }
        if (rank < used) {
            picked[rank] = score_of(exact, score_by);
            picked_id[rank] = id;
        }
    }
    __syncthreads();
    write_picks(picked, picked_id, ids + token * used, weights + token * used, used, normalize, scale);
}

// Block (row): the norm of the row of `cols` f16 values.
extern "C" __global__ void row_norms(const __half* w, float* norms, int cols) {
    const __half* row = w + static_cast<size_t>(blockIdx.x) * cols;
    const float squares = norm_squares_of<float>(cols, [&](int j) { return __half2float(row[j]); });
    if (threadIdx.x == 0) {
        norms[blockIdx.x] = sqrtf(squares);
    }
}
