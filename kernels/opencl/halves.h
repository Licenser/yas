// Where a kernel writes the values a product reads: f16 or floats.

#pragma once

#include "common.h"

// Where a kernel writes the values a product reads: f16 where `is_half`, else floats.
typedef struct {
    ulong at;
    int is_half;
} Written;

// Writes `value` as value `i`.
inline void put(Written w, size_t i, float value) {
    if (w.is_half) {
        ((__global ushort*)w.at)[i] = f2h(value);
    } else {
        ((__global float*)w.at)[i] = value;
    }
}

// Writes `low` and `high` as the even value `i` and the one after it.
inline void put_pair(Written w, size_t i, float low, float high) {
    if (w.is_half) {
        *(__global uint*)((__global ushort*)w.at + i) = f2h(low) | (uint)f2h(high) << 16;
    } else {
        *(__global float2*)((__global float*)w.at + i) = (float2)(low, high);
    }
}
