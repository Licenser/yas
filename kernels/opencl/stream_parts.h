// Sums over the columns of tokens' residual streams, by which a hyper-connection weighs the streams.

#pragma once

#include "common.h"

// The copies of a token's residual stream.
#define COPIES 4

// Most tokens a block that sums parts of columns takes, and the warps of its blocks.
#define STREAM_RUN 96
#define STREAM_WARPS 4

// Lanes `half` apart give each other the half of their first 2 `half` values that the other keeps, and add what
// they get to the half they keep.
inline void swap_halves(float* v, int lane, int half_) {
    const bool upper = (lane & half_) != 0;
    for (int k = 0; k < half_; ++k) {
        const float send = upper ? v[k] : v[k + half_];
        const float keep = upper ? v[k + half_] : v[k];
        v[k] = keep + shfl_xor_f(send, half_);
    }
}

// The sum over the warp of value `lane` of each lane's 32, in lane `lane`: each step adds the partial sums
// `warp_sum` adds at that step, so every sum has its bits.
inline float warp_sums(float* v) {
    const int lane = LANE;
    swap_halves(v, lane, 16);
    swap_halves(v, lane, 8);
    swap_halves(v, lane, 4);
    swap_halves(v, lane, 2);
    swap_halves(v, lane, 1);
    return v[0];
}

// Parts a thread of `parts_sum` loads at once.
#define PARTS_AHEAD 8

// Sum `i` of the `count` parts of `stride` sums each, in eight neighbouring lanes, each adding every eighth part;
// the threads past the first `wanted` sums add nothing.
inline float parts_sum(__global const float* parts, int count, int stride, int wanted) {
    const int i = threadIdx_x / 8, eighth = threadIdx_x % 8;
    float total = 0.0f;
    if (i < wanted) {
        // Several parts load at once, then add up in order.
        for (int first = eighth; first < count; first += 8 * PARTS_AHEAD) {
            float ahead[PARTS_AHEAD];
            for (int j = 0; j < PARTS_AHEAD; ++j) {
                const int p = first + 8 * j;
                ahead[j] = p < count ? parts[p * stride + i] : 0.0f;
            }
            for (int j = 0; j < PARTS_AHEAD; ++j) {
                total += ahead[j];
            }
        }
    }
    total += shfl_xor_f(total, 1);
    total += shfl_xor_f(total, 2);
    total += shfl_xor_f(total, 4);
    return total;
}
