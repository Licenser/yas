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

// A token's score of the expert of each thread of `warps` warps, by its `logit`; `there` says where there is one. `shared` has
// room for a float a thread, `most_of` for one a warp, `sync()` is their barrier.
template <typename Sync>
__device__ __forceinline__ float token_score(float logit, bool there, int score_by, int warps, float* shared,
                                             float* most_of, Sync sync) {
    const int e = threadIdx.x, lane = e % 32;
    float score = 0.0f;
    if (score_by == SCORE_SOFTMAX) {
        const float warp_most = warp_max(logit);
        if (lane == 0) {
            most_of[e / 32] = warp_most;
        }
        sync();
        float most = -INFINITY;
        for (int w = 0; w < warps; ++w) {
            most = fmaxf(most, most_of[w]);
        }
        const float share = there ? expf(logit - most) : 0.0f;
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
        score = score_of(logit, score_by);
    }
    return score;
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
    const float score = token_score(own_logit, e < experts, score_by, warps, shared, most_of, sync);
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

// The highest of a token's picks that a bonus leaves as routed.
constexpr int KEPT_PICKS = 2;

// The experts of a layer that a card runs, a bit each.
struct OnCards {
    unsigned bits[32];
};

// An expert as a bonus ranks it: by its lifted value, then by the value it had, then by its index.
struct Lifted {
    float lifted, value;
    int expert;

    __device__ __forceinline__ bool beats(const Lifted& other) const {
        return (lifted > other.lifted) |
               ((lifted == other.lifted) & ((value > other.value) | ((value == other.value) & (expert < other.expert))));
    }
};

// route_token's pick under a bonus: the KEPT_PICKS highest as routed, then the highest once `share` of the range of the
// token's values lifts the experts `on` cards.
template <typename Logit, typename Sync>
__device__ __forceinline__ void route_steered_token(Logit logit, const float* bias, unsigned* ids, float* weights,
                                                    int experts, int used, int normalize, float scale, int score_by,
                                                    float share, const OnCards& on, unsigned threads, Sync sync) {
    __shared__ float shared[1024];
    __shared__ float most_of[32], least_of[32];
    __shared__ float picked[32];
    __shared__ unsigned picked_id[32];
    const int e = threadIdx.x, lane = e % 32, warp = e / 32, warps = threads / 32;
    const bool there = e < experts;
    const float own_logit = there ? logit(e) : -INFINITY;
    if (e < 32) {
        picked[e] = 0.0f;
        picked_id[e] = 0x7fffffffu;
    }
    const float score = token_score(own_logit, there, score_by, warps, shared, most_of, sync);
    const float value = there ? (score_by == SCORE_SIGMOID_LOGIT ? own_logit : score) + bias[e] : -INFINITY;
    sync();
    // The ends of the values, and each warp's highest, of which the token's are some.
    __shared__ float2 highest[32 * KEPT_PICKS];
    const float warp_most = warp_max(value), warp_least = -warp_max(there ? -value : -INFINITY);
    if (lane == 0) {
        most_of[warp] = warp_most;
        least_of[warp] = warp_least;
    }
    int own = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float other = __shfl_sync(0xffffffffu, value, i);
        own += (other > value) | ((other == value) & (i < lane));
    }
    if (own < KEPT_PICKS) {
        highest[warp * KEPT_PICKS + own] = make_float2(value, __int_as_float(e));
    }
    sync();
    float most = -INFINITY, least = INFINITY;
    for (int w = 0; w < warps; ++w) {
        most = fmaxf(most, most_of[w]);
        least = fminf(least, least_of[w]);
    }
    int higher = own;
    if (own < KEPT_PICKS) {
        for (int j = 0; j < warps * KEPT_PICKS; ++j) {
            const float2 other = highest[j];
            const bool elsewhere = j / KEPT_PICKS != warp;
            higher += elsewhere & ((other.x > value) | ((other.x == value) & (__float_as_int(other.y) < e)));
        }
    }
    const bool lifts = there && (on.bits[warp] >> lane & 1u);
    const float lift = __fmul_rn(share, __fsub_rn(most, least));
    const Lifted me = {higher < KEPT_PICKS ? INFINITY : lifts ? __fadd_rn(value, lift) : value, value, e};
    // An expert's place among its warp's, of which only the first `used` can be among the token's.
    int place = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const Lifted other = {__shfl_sync(0xffffffffu, me.lifted, i), __shfl_sync(0xffffffffu, value, i),
                              warp * 32 + i};
        place += other.beats(me);
    }
    __shared__ Lifted candidates[1024];
    const int count = warps * used;
    if (place < used) {
        candidates[warp * used + place] = me;
    }
    sync();
    // A candidate's place among all of them, counted as route_token does.
    int* places = reinterpret_cast<int*>(shared);
    const int parts = static_cast<int>(threads) / count, slice = (count + parts - 1) / parts;
    if (e < parts * count) {
        const int c = e % count, from = e / count * slice, to = min(from + slice, count);
        const Lifted it = candidates[c];
        int before = 0;
        for (int j = from; j < to; ++j) {
            before += candidates[j].beats(it);
        }
        places[e] = before;
    }
    sync();
    if (place < used) {
        const int c = warp * used + place;
        int rank = 0;
        for (int part = 0; part < parts; ++part) {
            rank += places[part * count + c];
        }
        if (rank < used && value > -INFINITY) {
            picked[rank] = score;
            picked_id[rank] = e;
        }
    }
    sync();
    write_picks(picked, picked_id, ids, weights, used, normalize, scale);
}
