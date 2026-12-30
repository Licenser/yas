// The parts that attention leaves where it splits the keys of a token, and their merge.

#pragma once

#include "common.h"

// Floats a part leaves for a head: its running maximum, its total weight at that maximum, and its weighted sum of
// `head_dim` values.
inline size_t part_floats(int head_dim) { return (size_t)head_dim + 2; }

// A warp, whose lanes take values of a head: value `d` of the softmax over the head's `used` parts in `slots`, in order,
// and its `sink`, which gives no value.
// TODO: load several parts at once, as CUDA's kernel does, and time it on an Arc card.
inline float merged(__global const float* slots, int used, int head_dim, int d, float sink) {
    // The largest maximum first, so that every part's weight is known before its sums are read.
    float top = sink;
    for (int p = LANE; p < used; p += 32) {
        top = fmax(top, slots[p * part_floats(head_dim)]);
    }
    top = warp_max(top);
    // The sink starts the softmax: its weight is one at its own score.
    float total = exp(sink - top), acc = 0.0f;
    for (int p = 0; p < used; ++p) {
        __global const float* slot = slots + p * part_floats(head_dim);
        const float take = exp(slot[0] - top);
        total += slot[1] * take;
        acc += slot[2 + d] * take;
    }
    return acc / total;
}
