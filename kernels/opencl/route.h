// A token's pick of experts from its router's logits, for the route kernel and kernels that route
// within their work.

#pragma once

#include "common.h"

// What a router scores an expert by: sqrt(softplus(logit)), its share of the softmax of the logits,
// or the sigmoid of its logit, the bias added to the sigmoid or to the logit.
enum Score { SCORE_SQRT_SOFTPLUS, SCORE_SOFTMAX, SCORE_SIGMOID, SCORE_SIGMOID_LOGIT };

// The local memory of a pick, which the kernel that picks declares.
struct RouteShared {
    float shared[1024];
    float most_of[32];
    float picked[32];
    uint picked_id[32];
    float2 candidates[1024];
};

// The route kernel's pick for one token of its `logits`, on threads 0 to `threads - 1`, an expert
// each; every thread of the block takes part, for the barriers.
inline void route_token(__global const float* logits, __global const float* bias, __global uint* ids,
                        __global float* weights, int experts, int used, int normalize, float scale,
                        int score_by, int threads, __local struct RouteShared* s) {
    const int e = threadIdx_x, lane = e % 32, warps = threads / 32;
    // Finite even where a read gave up and left NaN, so that the picks are experts.
    const float own_logit = e < experts ? fmin(fmax(ldcg_f(logits + e), -FLT_MAX), FLT_MAX) : -INFINITY;
    const float own_bias = e < experts ? bias[e] : 0.0f;
    if (e < 32) {
        s->picked[e] = 0.0f;
        s->picked_id[e] = 0x7fffffffu;
    }
    float score = 0.0f;
    if (score_by == SCORE_SOFTMAX) {
        const float warp_most = warp_max(own_logit);
        if (lane == 0) {
            s->most_of[e / 32] = warp_most;
        }
        syncthreads();
        float most = -INFINITY;
        for (int w = 0; w < warps; ++w) {
            most = fmax(most, s->most_of[w]);
        }
        const float share = e < experts ? exp(own_logit - most) : 0.0f;
        s->shared[e] = share;
        syncthreads();
        if (e < 32) {
            float sum = 0.0f;
            for (int k = 0; k < warps; ++k) {
                sum += s->shared[e + 32 * k];
            }
            sum = warp_sum(sum);
            if (e == 0) {
                s->most_of[0] = sum;
            }
        }
        syncthreads();
        score = share / s->most_of[0];
    } else if (score_by == SCORE_SIGMOID || score_by == SCORE_SIGMOID_LOGIT) {
        score = sigmoid(own_logit);
    } else {
        score = sqrt(own_logit > 20.0f ? own_logit : log1p(exp(own_logit)));
    }
    const float ranked = score_by == SCORE_SIGMOID_LOGIT ? own_logit : score;
    const float mine = e < experts ? ranked + own_bias : -INFINITY;
    // An expert's place among its warp's: the lanes that beat it, a tie to the lower lane.
    int own = 0;
    for (int i = 0; i < 32; ++i) {
        const float other = shfl_f(mine, i);
        own += (other > mine) | ((other == mine) & (i < lane));
    }
    // Only a warp's first `used` can be among the token's; each is a candidate, its value and expert.
    const int warp = e / 32, count = warps * used;
    if (own < used) {
        s->candidates[warp * used + own] = (float2)(mine, as_float(e));
    }
    syncthreads();
    // A candidate's place among the candidates, counted in `parts` slices, a thread a slice; for a
    // picked one it is its place among all experts, as every expert that beats it is a candidate.
    __local int* places = (__local int*)s->shared;
    const int parts = threads / count, slice = (count + parts - 1) / parts;
    if (e < parts * count) {
        const int c = e % count, from = e / count * slice, to = min(from + slice, count);
        const float2 me = s->candidates[c];
        int place = 0;
        for (int j = from; j < to; ++j) {
            const float2 other = s->candidates[j];
            place += (other.x > me.x) | ((other.x == me.x) & (as_int(other.y) < as_int(me.y)));
        }
        places[e] = place;
    }
    syncthreads();
    if (own < used) {
        const int c = warp * used + own;
        int rank = 0;
        for (int part = 0; part < parts; ++part) {
            rank += places[part * count + c];
        }
        if (rank < used && mine > -INFINITY) {
            s->picked[rank] = score;
            s->picked_id[rank] = e;
        }
    }
    syncthreads();
    if (e < used) {
        float total = 0.0f;
        for (int pick = 0; pick < used; ++pick) {
            total += s->picked[pick];
        }
        const float divisor = normalize && used > 1 ? total + 1e-20f : 1.0f;
        ids[e] = s->picked_id[e];
        weights[e] = s->picked[e] / divisor * scale;
    }
}
