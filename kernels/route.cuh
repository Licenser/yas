// A token's pick of experts from its router's logits, for the route kernel and kernels that route within their work.

#pragma once

#include "reduce.cuh"

// The route kernel's pick for one token, on threads 0 to `threads - 1`, an expert each, `sync()` their barrier.
template <typename Logit, typename Sync>
__device__ __forceinline__ void route_token(Logit logit, const float* bias, unsigned* ids, float* weights,
                                            int experts, int used, int normalize, float scale, int softmax,
                                            unsigned threads, Sync sync) {
    __shared__ __align__(16) float shared[1024];
    __shared__ float most_of[32];
    __shared__ float picked[32];
    __shared__ unsigned picked_id[32];
    const int e = threadIdx.x, lane = e % 32, warps = threads / 32;
    const float own_logit = e < experts ? logit(e) : -INFINITY;
    const float own_bias = e < experts ? bias[e] : 0.0f;
    if (e < 32) {
        picked[e] = 0.0f;
        picked_id[e] = 0x7fffffffu;
    }
    float score = 0.0f;
    if (softmax) {
        const float warp_most = warp_max(own_logit);
        if (lane == 0) {
            most_of[e / 32] = warp_most;
        }
        sync();
        float most = -INFINITY;
        for (int w = 0; w < warps; ++w) {
            most = fmaxf(most, most_of[w]);
        }
        const float share = e < experts ? expf(own_logit - most) : 0.0f;
        shared[e] = share;
        sync();
        if (e < 32) {
            float sum = 0.0f;
            for (int k = 0; k < warps; ++k) {
                sum += shared[e + 32 * k];
            }
            sum = warp_sum(sum);
            if (e == 0) {
                most_of[0] = sum;
            }
        }
        sync();
        score = share / most_of[0];
    } else {
        score = sqrtf(own_logit > 20.0f ? own_logit : log1pf(expf(own_logit)));
    }
    const float mine = e < experts ? score + own_bias : -INFINITY;
    shared[e] = mine;
    sync();
    // Experts of the warps before win ties, those of the warps after lose them; padding is -INFINITY.
    const float4* fours = reinterpret_cast<const float4*>(shared);
    const int start = e / 32 * 32, stop = start + 32;
    int rank = 0;
#pragma unroll 4
    for (int j = 0; j < start; j += 4) {
        const float4 other = fours[j / 4];
        rank += (other.x >= mine) + (other.y >= mine) + (other.z >= mine) + (other.w >= mine);
    }
    for (int j = start; j < stop; ++j) {
        const float other = shared[j];
        rank += other > mine || (other == mine && j < e);
    }
#pragma unroll 4
    for (int j = stop; j < static_cast<int>(threads); j += 4) {
        const float4 other = fours[j / 4];
        rank += (other.x > mine) + (other.y > mine) + (other.z > mine) + (other.w > mine);
    }
    if (rank < used && mine > -INFINITY) {
        picked[rank] = score;
        picked_id[rank] = e;
    }
    sync();
    if (e < used) {
        float total = 0.0f;
        for (int pick = 0; pick < used; ++pick) {
            total += picked[pick];
        }
        const float divisor = normalize && used > 1 ? total + 1e-20f : 1.0f;
        ids[e] = picked_id[e];
        weights[e] = picked[e] / divisor * scale;
    }
}
