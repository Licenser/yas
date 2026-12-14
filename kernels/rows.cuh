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

// Routes each of `tokens` tokens, a warp each: the `used` experts of `experts` (at most 32 * 16) with the highest
// score + bias, the lower index first on ties, highest first, each weighed by its score, normalized to sum to one
// when `normalize` and more than one is used, times `scale`. A score is the expert's share of the softmax of the
// logits when `softmax`, else sqrt(softplus(logit)).
extern "C" __global__ void route(const float* logits, const float* bias, unsigned* ids, float* weights, int experts,
                                 int used, int normalize, float scale, int tokens, int softmax) {
    const int token = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (token >= tokens) {
        return;
    }
    constexpr int EACH = 16;
    float scores[EACH], biased[EACH];
    float most = -INFINITY;
    if (softmax) {
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            const int e = lane + 32 * k;
            most = e < experts ? fmaxf(most, logits[static_cast<size_t>(token) * experts + e]) : most;
        }
        most = warp_max(most);
    }
    float sum = 0.0f;
    if (softmax) {
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            const int e = lane + 32 * k;
            sum += e < experts ? expf(logits[static_cast<size_t>(token) * experts + e] - most) : 0.0f;
        }
        sum = warp_sum(sum);
    }
#pragma unroll
    for (int k = 0; k < EACH; ++k) {
        const int e = lane + 32 * k;
        if (e < experts) {
            const float logit = logits[static_cast<size_t>(token) * experts + e];
            scores[k] = softmax ? expf(logit - most) / sum : sqrtf(logit > 20.0f ? logit : log1pf(expf(logit)));
            biased[k] = scores[k] + bias[e];
        } else {
            scores[k] = 0.0f;
            biased[k] = -INFINITY;
        }
    }
    float total = 0.0f, chosen_score = 0.0f;
    int chosen = -1;
    for (int pick = 0; pick < used; ++pick) {
        float best = -INFINITY;
        int at = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            if (biased[k] > best) {
                best = biased[k];
                at = lane + 32 * k;
            }
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            const float other = __shfl_xor_sync(0xffffffffu, best, offset);
            const int other_at = __shfl_xor_sync(0xffffffffu, at, offset);
            if (other > best || (other == best && other_at < at)) {
                best = other;
                at = other_at;
            }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < EACH; ++k) {
            if (lane + 32 * k == at) {
                mine = scores[k];
                biased[k] = -INFINITY;
            }
        }
        const float winner = warp_sum(mine);
        if (lane == pick) {
            chosen = at;
            chosen_score = winner;
        }
        total += winner;
    }
    const float divisor = normalize && used > 1 ? total + 1e-20f : 1.0f;
    if (lane < used) {
        ids[static_cast<size_t>(token) * used + lane] = static_cast<unsigned>(chosen);
        weights[static_cast<size_t>(token) * used + lane] = chosen_score / divisor * scale;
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
