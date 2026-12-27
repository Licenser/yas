// A token's pick of experts from its router's logits, for the route kernel and kernels that route within their work.

#pragma once

#include "reduce.cuh"

// What a router scores an expert by: sqrt(softplus(logit)), its share of the softmax of the logits, or the sigmoid of
// its logit, the bias added to the sigmoid or to the logit.
enum Score { SCORE_SQRT_SOFTPLUS, SCORE_SOFTMAX, SCORE_SIGMOID, SCORE_SIGMOID_LOGIT };

// What an expert of `logit` scores by each Score but the softmax.
__device__ __forceinline__ float score_of(float logit, int score_by) {
    if (score_by == SCORE_SIGMOID || score_by == SCORE_SIGMOID_LOGIT) {
        return sigmoid(logit);
    }
    return sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
}

// Writes a token's `used` picks, on threads 0 to `used - 1`: their ids, and their scores as its weights.
__device__ __forceinline__ void write_picks(const float* picked, const unsigned* picked_id, unsigned* ids, float* weights,
                                            int used, int normalize, float scale) {
    const int e = threadIdx.x;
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

// The route kernel's pick for one token among up to MOST experts, on threads 0 to `threads - 1`, an expert each,
// `sync()` their barrier.
template <int MOST = 1024, typename Logit, typename Sync>
__device__ __forceinline__ void route_token(Logit logit, const float* bias, unsigned* ids, float* weights,
                                            int experts, int used, int normalize, float scale, int score_by,
                                            unsigned threads, Sync sync) {
    __shared__ __align__(16) float shared[MOST];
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
    if (score_by == SCORE_SOFTMAX) {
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
        score = score_of(own_logit, score_by);
    }
    const float ranked = score_by == SCORE_SIGMOID_LOGIT ? own_logit : score;
    const float mine = e < experts ? ranked + own_bias : -INFINITY;
    // An expert's place among its warp's: the lanes that beat it, a tie to the lower lane.
    int own = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float other = __shfl_sync(0xffffffffu, mine, i);
        own += (other > mine) | ((other == mine) & (i < lane));
    }
    // Only a warp's first `used` can be among the token's; each is a candidate, its value and expert.
    __shared__ float2 candidates[MOST];
    const int warp = e / 32, count = warps * used;
    if (own < used) {
        candidates[warp * used + own] = make_float2(mine, __int_as_float(e));
    }
    sync();
    // A candidate's place among the candidates, counted in `parts` slices, a thread a slice; for a picked one it is its
    // place among all experts, as every expert that beats it is a candidate.
    int* places = reinterpret_cast<int*>(shared);
    const int parts = static_cast<int>(threads) / count, slice = (count + parts - 1) / parts;
    if (e < parts * count) {
        const int c = e % count, from = e / count * slice, to = min(from + slice, count);
        const float2 me = candidates[c];
        int place = 0;
#pragma unroll 8
        for (int j = from; j < to; ++j) {
            const float2 other = candidates[j];
            place += (other.x > me.x) | ((other.x == me.x) & (__float_as_int(other.y) < __float_as_int(me.y)));
        }
        places[e] = place;
    }
    sync();
    if (own < used) {
        const int c = warp * used + own;
        int rank = 0;
        for (int part = 0; part < parts; ++part) {
            rank += places[part * count + c];
        }
        if (rank < used && mine > -INFINITY) {
            picked[rank] = score;
            picked_id[rank] = e;
        }
    }
    sync();
    write_picks(picked, picked_id, ids, weights, used, normalize, scale);
}
