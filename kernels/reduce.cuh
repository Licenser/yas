// Sums, maxima and gates over a warp or a block, which every model's kernels use.

#pragma once

// Values of its row a thread of a norm loads before it sums their squares, and the warps of a norm's blocks, by which
// its sum rounds.
constexpr int NORM_LOADS = 8, NORM_WARPS = 8;

// The sum of `value` over the warp's lanes, in every lane.
template <typename T>
__device__ __forceinline__ T warp_sum(T value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// A sum of values above zero as the float nearest it and the rest: each addition misses at most 2^-46 of it.
struct FloatPair {
    float nearest, rest;
};

__device__ __forceinline__ FloatPair operator+(FloatPair a, FloatPair b) {
    const float sum = a.nearest + b.nearest, of_b = sum - a.nearest;
    const float missed = (a.nearest - (sum - of_b)) + (b.nearest - of_b);
    const float rest = missed + a.rest + b.rest, nearest = sum + rest;
    return {nearest, rest - (nearest - sum)};
}

// The sum of `value` over each LANES lanes of the warp, in all of them.
template <int LANES>
__device__ __forceinline__ FloatPair lanes_sum(FloatPair value) {
    for (int offset = LANES / 2; offset > 0; offset /= 2) {
        value = value + FloatPair{__shfl_xor_sync(0xffffffffu, value.nearest, offset),
                                  __shfl_xor_sync(0xffffffffu, value.rest, offset)};
    }
    return value;
}

// The largest `value` over the warp's lanes, in every lane.
__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ unsigned long long warp_max(unsigned long long value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = max(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

// The sum of `value` over a block of whole warps, in every thread.
template <typename T>
__device__ T block_sum(T value) {
    __shared__ T partial[32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    value = warp_sum(value);
    if (lane == 0) {
        partial[warp] = value;
    }
    __syncthreads();
    value = warp_sum(lane < static_cast<int>(blockDim.x / 32) ? partial[lane] : T(0));
    // The next sum may overwrite `partial` only once every thread has read it.
    __syncthreads();
    return value;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// What weighs a block's output in the write into one of `copies` streams, by the stream's `injection`.
__device__ __forceinline__ float write_weight(float injection, int copies) {
    return 2.0f * sigmoid(injection / copies);
}

// `sum` and the square of `value`, which a double and a pair hold exactly.
__device__ __forceinline__ float add_square(float sum, float value) { return fmaf(value, value, sum); }
__device__ __forceinline__ double add_square(double sum, float value) {
    return fma(static_cast<double>(value), static_cast<double>(value), sum);
}
__device__ __forceinline__ FloatPair add_square(FloatPair sum, float value) {
    const float square = __fmul_rn(value, value);
    return sum + FloatPair{square, __fmaf_rn(value, value, -square)};
}

// The NORM_LOADS of the `n` floats that `value` gives by their place which a thread sums from `at` on, zeros past the last.
__device__ __forceinline__ void load_ahead(int at, int n, const auto& value, float (&ahead)[NORM_LOADS]) {
#pragma unroll
    for (int k = 0; k < NORM_LOADS; ++k) {
        const int j = at + k * blockDim.x;
        ahead[k] = j < n ? value(j) : 0.0f;
    }
}

// The thread's sum, as T, of the squares of its share of the `n` floats that `value` gives by their place, each once, in
// order. Unless `tested`, zeros in the place of values past the last join the sum, which leave it.
template <typename T>
__device__ __forceinline__ T own_squares_of(int n, const auto& value, bool tested = true) {
    T squares{};
    for (int at = threadIdx.x; at < n; at += NORM_LOADS * blockDim.x) {
        float ahead[NORM_LOADS];
        load_ahead(at, n, value, ahead);
#pragma unroll
        for (int k = 0; k < NORM_LOADS; ++k) {
            if (!tested || at + k * static_cast<int>(blockDim.x) < n) {
                squares = add_square(squares, ahead[k]);
            }
        }
    }
    return squares;
}

// own_squares_of, a warp's loads of a round all started before the first is waited for.
template <typename T>
__device__ __forceinline__ T own_squares_together(int n, const auto& value, bool tested = true) {
    T squares{};
    // Every thread goes through as many rounds, so that a warp's lanes wait for each other in each.
    for (int round = 0; round < n; round += NORM_LOADS * blockDim.x) {
        const int at = round + threadIdx.x;
        float ahead[NORM_LOADS];
        load_ahead(at, n, value, ahead);
        __syncwarp();
#pragma unroll
        for (int k = 0; k < NORM_LOADS; ++k) {
            if (tested && at + k * static_cast<int>(blockDim.x) >= n) {
                break;
            }
            squares = add_square(squares, ahead[k]);
        }
    }
    return squares;
}

// block_sum of a block of NORM_WARPS warps, with its bits, as the last sum of the block: no thread waits for the others
// to have read theirs.
__device__ __forceinline__ float last_sum(float value) {
    __shared__ float partial[NORM_WARPS];
    const int lane = threadIdx.x % 32;
    value = warp_sum(value);
    if (lane == 0) {
        partial[threadIdx.x / 32] = value;
    }
    __syncthreads();
    value = partial[lane % NORM_WARPS];
#pragma unroll
    for (int offset = NORM_WARPS / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// The sum of the squares of the `n` floats that `value` gives by their place, as T, the block's threads each summing
// their own in order.
template <typename T>
__device__ __forceinline__ T norm_squares_of(int n, const auto& value) {
    return block_sum(own_squares_of<T>(n, value));
}

// norm_squares_of the `n` floats of `row`.
template <typename T>
__device__ __forceinline__ T norm_squares(const float* row, int n) {
    return norm_squares_of<T>(n, [&](int j) { return row[j]; });
}

// One over the root of `eps` and the mean of a row's `n` squares, the bits of the threads' sums `in_double`: those are
// slow, so one warp of the block's WARPS takes the mean from their `own` pairs where all it may be round to one float.
template <int WARPS = NORM_WARPS>
__device__ __forceinline__ float host_factor(FloatPair own, int n, float eps, const auto& in_double) {
    __shared__ FloatPair partial[WARPS];
    __shared__ float factor;
    own = lanes_sum<32>(own);
    if (threadIdx.x % 32 == 0) {
        partial[threadIdx.x / 32] = own;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const FloatPair sum = lanes_sum<WARPS>(partial[threadIdx.x % WARPS]);
        if (threadIdx.x == 0) {
            const float count = n, mean = sum.nearest / count;
            // What a quotient leaves of its dividend is a float.
            const float left = __fmaf_rn(-mean, count, sum.nearest) + sum.rest;
            // A value goes through its thread's additions and at most nine more; the rest covers the roundings below.
            const float error = sum.nearest * ((n / (32 * NORM_WARPS) + 16) * 0x1p-46f);
            const float least = mean + (left - error) / count, most = mean + (left + error) / count;
            // Between these, floats hold the squares and what they miss.
            const bool sure = least == most && sum.nearest > 0x1p-80f && sum.nearest < 0x1p100f;
            factor = sure ? 1.0f / sqrtf(least + eps) : -1.0f;
        }
    }
    __syncthreads();
    return factor >= 0.0f ? factor : 1.0f / sqrtf(static_cast<float>(block_sum(in_double()) / n) + eps);
}
