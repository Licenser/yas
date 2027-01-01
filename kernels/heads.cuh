// The products of attention heads that each have a matrix of floats of their own, all heads in one launch: a warp a row,
// each lane taking every 32nd column.
// TODO: MXFP8 and HC8 matrices, whose decoding lies in `matrix.cuh`: no model has such heads yet.

#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

#include "levels.cuh"
#include "reduce.cuh"
#include "warp_rows.cuh"

// Tokens a warp multiplies its row with at once, each count with code of its own.
constexpr int HEAD_TOKENS = 4;
// Steps of 32 columns a lane loads before it sums them.
// TODO: have yas time 2 and 8 on each card.
constexpr int HEAD_STEPS = 4;

__device__ __forceinline__ float head_value(float value) { return value; }
__device__ __forceinline__ float head_value(__half value) { return __half2float(value); }
__device__ __forceinline__ float head_value(uint16_t value) { return from_bf16(value); }

// Adds the products of this lane's `STEPS` values of the row `w` from column `col` with each token's inputs there, a
// token's `x_next` floats after the one before.
template <int N, int STEPS, typename Value>
__device__ __forceinline__ void add_head_steps(float (&sums)[N], const Value* w, const float* x, size_t x_next,
                                               int col) {
    float values[STEPS], in[N][STEPS];
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        values[s] = head_value(w[col + 32 * s]);
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            in[t][s] = x[t * x_next + col + 32 * s];
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            sums[t] += values[s] * in[t][s];
        }
    }
}

// Writes the products of the row `w` with `N` tokens, a token's `out_next` floats after the one before.
template <int N, typename Value>
__device__ __forceinline__ void head_row(const Value* w, const float* x, float* out, int cols, size_t x_next,
                                         size_t out_next) {
    const int lane = threadIdx.x % 32;
    float sums[N] = {};
    int col = lane;
    for (; col + 32 * (HEAD_STEPS - 1) < cols; col += 32 * HEAD_STEPS) {
        add_head_steps<N, HEAD_STEPS>(sums, w, x, x_next, col);
    }
    for (; col < cols; col += 32) {
        add_head_steps<N, 1>(sums, w, x, x_next, col);
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const float sum = warp_sum(sums[t]);
        if (lane == 0) {
            out[t * out_next] = sum;
        }
    }
}

// Writes the products of head `blockIdx.y`, by its matrix among `matrices`, with its inputs of `tokens` tokens: a token's
// heads lie one after another, `cols` floats each in `x` and `rows` in `out`.
template <typename Value>
__device__ __forceinline__ void head_products(const Value* const* matrices, const float* x, float* out, int rows,
                                              int cols, int tokens) {
    const int row = warp_row();
    if (row >= rows) {
        return;
    }
    const size_t heads = gridDim.y, head = blockIdx.y;
    const Value* w = matrices[head];
    __builtin_assume(__isGlobal(w));
    w += static_cast<size_t>(row) * cols;
    const size_t x_next = heads * cols, out_next = heads * rows;
    x += head * cols;
    out += head * rows + row;
#pragma unroll 1
    for (int first = 0; first < tokens; first += HEAD_TOKENS) {
        const float* from = x + first * x_next;
        float* to = out + first * out_next;
        switch (min(tokens - first, HEAD_TOKENS)) {
            case 1:
                head_row<1>(w, from, to, cols, x_next, out_next);
                break;
            case 2:
                head_row<2>(w, from, to, cols, x_next, out_next);
                break;
            case 3:
                head_row<3>(w, from, to, cols, x_next, out_next);
                break;
            default:
                head_row<HEAD_TOKENS>(w, from, to, cols, x_next, out_next);
        }
    }
}

#define HEADS_KERNEL(name, Value)                                                                                \
    extern "C" __global__ void FOUR_BLOCKS heads_##name(const Value* const* matrices, const float* x, float* out, \
                                                        int rows, int cols, int tokens) {                        \
        head_products(matrices, x, out, rows, cols, tokens);                                                     \
    }

HEADS_KERNEL(f32, float)
HEADS_KERNEL(f16, __half)
HEADS_KERNEL(bf16, uint16_t)
