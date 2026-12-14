// Kernels over rows of floats that any model runs: norms, gathers and sums of rows, and the routing and
// activation of experts.

#pragma once

#include <cstddef>
#include <cstdint>

#include "int8.cuh"
#include "reduce.cuh"

// Scales row blockIdx.x of `x`, `n` floats, to a root mean square of one, then by `weight`, in place,
// rounding as the host does: its squares summed in double, no product fused with a sum.
extern "C" __global__ void norm_rows(float* x, const float* weight, int n, float eps) {
    float* row = x + static_cast<size_t>(blockIdx.x) * n;
    double squares = 0.0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        squares += static_cast<double>(row[j]) * static_cast<double>(row[j]);
    }
    const float mean = static_cast<float>(block_sum(squares) / n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        row[j] = __fmul_rn(weight[j], __fmul_rn(row[j], scale));
    }
}

// Copies the `count` rows of `from` that `rows` names, `width` floats each, into `to` in the
// list's order. A thread a float.
extern "C" __global__ void gather_rows(const float* from, const unsigned* rows, float* to, int count, int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(count) * width) {
        to[i] = from[static_cast<size_t>(rows[i / width]) * width + i % width];
    }
}

// Adds each of the `count` rows of `from` to the row of `to` that `rows` names; no two name the
// same row. A thread a float.
extern "C" __global__ void scatter_add_rows(const float* from, const unsigned* rows, float* to, int count,
                                            int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(count) * width) {
        float* at = to + static_cast<size_t>(rows[i / width]) * width + i % width;
        *at = __fadd_rn(*at, from[i]);
    }
}

// Block (token), a thread an expert, `experts` at most blockDim.x: writes the token's `used` experts of the highest
// score + bias, the lower index first on ties, highest first, each weighed by its score, normalized to sum to one when
// `normalize` and more than one is used, times `scale`. A score is the expert's share of the softmax of the logits
// when `softmax`, else sqrt(softplus(logit)). An expert's place is the count of experts that beat it.
extern "C" __global__ void route(const float* logits, const float* bias, unsigned* ids, float* weights, int experts,
                                 int used, int normalize, float scale, int softmax) {
    __shared__ __align__(16) float shared[1024];
    __shared__ float most_of[32];
    __shared__ float picked[32];
    __shared__ unsigned picked_id[32];
    const int e = threadIdx.x, lane = e % 32, warps = blockDim.x / 32;
    const size_t token = blockIdx.x;
    const float logit = e < experts ? logits[token * experts + e] : -INFINITY;
    const float own_bias = e < experts ? bias[e] : 0.0f;
    if (e < 32) {
        picked[e] = 0.0f;
        picked_id[e] = 0x7fffffffu;
    }
    float score = 0.0f;
    if (softmax) {
        const float warp_most = warp_max(logit);
        if (lane == 0) {
            most_of[e / 32] = warp_most;
        }
        __syncthreads();
        float most = -INFINITY;
        for (int w = 0; w < warps; ++w) {
            most = fmaxf(most, most_of[w]);
        }
        const float share = e < experts ? expf(logit - most) : 0.0f;
        shared[e] = share;
        __syncthreads();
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
        __syncthreads();
        score = share / most_of[0];
    } else {
        score = sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
    }
    const float mine = e < experts ? score + own_bias : -INFINITY;
    shared[e] = mine;
    __syncthreads();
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
    for (int j = stop; j < static_cast<int>(blockDim.x); j += 4) {
        const float4 other = fours[j / 4];
        rank += (other.x > mine) + (other.y > mine) + (other.z > mine) + (other.w > mine);
    }
    if (rank < used && mine > -INFINITY) {
        picked[rank] = score;
        picked_id[rank] = e;
    }
    __syncthreads();
    if (e < used) {
        float total = 0.0f;
        for (int pick = 0; pick < used; ++pick) {
            total += picked[pick];
        }
        const float divisor = normalize && used > 1 ? total + 1e-20f : 1.0f;
        ids[token * used + e] = picked_id[e];
        weights[token * used + e] = picked[e] / divisor * scale;
    }
}

// Adds to each of `tokens` rows of `to` its `picks` rows of `from` in order; an index past `count` ends them.
extern "C" __global__ void add_picks(const float* from, const unsigned* picks, float* to, int per_token, int count,
                                     int width, int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(tokens) * width) {
        const size_t token = i / width, column = i % width;
        float sum = to[i];
        for (int k = 0; k < per_token; ++k) {
            const unsigned row = picks[token * per_token + k];
            if (row >= static_cast<unsigned>(count)) {
                break;
            }
            sum = __fadd_rn(sum, from[static_cast<size_t>(row) * width + column]);
        }
        to[i] = sum;
    }
}

// Turns each of the `n` gate values into its row's weight times silu(gate) * up, the two clamped
// to `limit` when it is positive. Rows are `hidden` wide; unless `rows` is null, each row's int8 row
// goes there, `hidden` a multiple of 32. A thread a value.
extern "C" __global__ void activate(float* gate, const float* up, const float* weights, int hidden, size_t n,
                                    float limit, uint8_t* rows) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i], u = up[i];
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float silu = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
        const float value = __fmul_rn(weights[i / hidden], __fmul_rn(silu, u));
        gate[i] = value;
        if (rows != nullptr) {
            const int col = static_cast<int>(i % hidden);
            round_group(value, rows + i / hidden * int8_row_bytes(hidden), hidden, col / 32, threadIdx.x % 32);
        }
    }
}

// Adds `from` to `to`, `n` floats, in place.
extern "C" __global__ void add(float* to, const float* from, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        to[i] = __fadd_rn(to[i], from[i]);
    }
}
