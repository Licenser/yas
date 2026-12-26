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

// The sum of the squares of the `n` floats that `value` gives by their place, each once, the block's threads each summing
// their own in order as T.
template <typename T>
__device__ __forceinline__ T norm_squares_of(int n, const auto& value) {
    T squares = 0;
    for (int at = threadIdx.x; at < n; at += NORM_LOADS * blockDim.x) {
        float ahead[NORM_LOADS];
#pragma unroll
        for (int k = 0; k < NORM_LOADS; ++k) {
            const int j = at + k * blockDim.x;
            ahead[k] = j < n ? value(j) : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < NORM_LOADS; ++k) {
            if (at + k * static_cast<int>(blockDim.x) < n) {
                const T own = ahead[k];
                squares = fma(own, own, squares);
            }
        }
    }
    return block_sum(squares);
}

// norm_squares_of the `n` floats of `row`.
template <typename T>
__device__ __forceinline__ T norm_squares(const float* row, int n) {
    return norm_squares_of<T>(n, [&](int j) { return row[j]; });
}
