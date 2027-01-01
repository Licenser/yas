// The products of attention heads that each have a matrix of floats of their own, all heads in one launch: a warp a row,
// each lane taking every 32nd column.

#include "common.h"

// Tokens a warp multiplies its row with at once.
#define HEAD_TOKENS 4

inline float value_f32(float value) { return value; }
inline float value_f16(ushort value) { return from_f16(value); }
inline float value_bf16(ushort value) { return from_bf16(value); }

// TODO: load several steps of a row before their sums, as `kernels/heads.cuh` does, timed on OpenCL.
// Defines `heads_name`: the products of head `blockIdx.y`, by its matrix among `matrices`, with its inputs of `tokens`
// tokens, whose heads lie one after another, `cols` floats each in `x` and `rows` in `out`.
#define HEADS_KERNEL(name, T)                                                                                      \
    KERNEL void heads_##name(__global const ulong* matrices, __global const float* x, __global float* out,         \
                             int rows, int cols, int tokens) {                                                     \
        const int row = blockIdx_x * (blockDim_x / 32) + WARP, lane = LANE;                                        \
        if (row >= rows) {                                                                                         \
            return;                                                                                                \
        }                                                                                                          \
        const size_t heads = gridDim_y, head = blockIdx_y;                                                         \
        __global const T* w = (__global const T*)matrices[head] + (size_t)row * cols;                              \
        for (int first = 0; first < tokens; first += HEAD_TOKENS) {                                                \
            const int count = min(HEAD_TOKENS, tokens - first);                                                    \
            float sums[HEAD_TOKENS];                                                                               \
            for (int t = 0; t < HEAD_TOKENS; ++t) {                                                                \
                sums[t] = 0.0f;                                                                                    \
            }                                                                                                      \
            for (int col = lane; col < cols; col += 32) {                                                          \
                const float value = value_##name(w[col]);                                                          \
                for (int t = 0; t < HEAD_TOKENS; ++t) {                                                            \
                    if (t < count) {                                                                               \
                        sums[t] += value * x[((first + t) * heads + head) * cols + col];                           \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            for (int t = 0; t < HEAD_TOKENS; ++t) {                                                                \
                if (t < count) {                                                                                   \
                    const float sum = warp_sum(sums[t]);                                                           \
                    if (lane == 0) {                                                                               \
                        out[((first + t) * heads + head) * rows + row] = sum;                                      \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

HEADS_KERNEL(f32, float)
HEADS_KERNEL(f16, ushort)
HEADS_KERNEL(bf16, ushort)
