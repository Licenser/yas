// Tokens' rows rounded to int8, as the int8 products read them.

#pragma once

#include <cstddef>
#include <cstdint>

#include "reduce.cuh"

// Bytes of a token's row of int8 values: `cols` values, then a scale and a sum for each 32 of them.
__host__ __device__ constexpr size_t int8_row_bytes(int cols) {
    return static_cast<size_t>(cols) + static_cast<size_t>(cols) / 32 * 2 * sizeof(float);
}

// A warp, lane `lane` holding `value`: rounds group `group` of the token's `row` of `cols` values to int8 levels,
// scaled so its largest magnitude is 127, with the group's scale and the sum of the values its levels stand for, into
// COPIES of the row that lie `apart` bytes from each other.
template <int COPIES = 1>
__device__ __forceinline__ void round_group(float value, uint8_t* row, int cols, int group, int lane,
                                            size_t apart = 0) {
    float amax = fabsf(value);
    for (int offset = 16; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float scale = amax / 127.0f;
    const int level = amax == 0.0f ? 0 : __float2int_rn(value / scale);
    row[group * 32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(level));
    const float sum = warp_sum(static_cast<float>(level)) * scale;
#pragma unroll
    for (int r = 0; r < COPIES; ++r) {
        uint8_t* copy = row + r * apart;
        if (r > 0) {
            copy[group * 32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(level));
        }
        if (lane == 0) {
            float* scales = reinterpret_cast<float*>(copy + cols);
            scales[group] = scale;
            scales[cols / 32 + group] = sum;
        }
    }
}

// Divides by `by` with the operations of `/` for quotients and divisors far from the ends of a float's range, so to
// its bits there, with the reciprocal worked out once.
struct Divisor {
    float by, inverse;
    __device__ __forceinline__ explicit Divisor(float by) : by(by) {
        float near;
#ifdef __HIP__
        near = hip_reciprocal(by);
#else
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(near) : "f"(by));
#endif
        inverse = __fmaf_rn(near, __fmaf_rn(near, -by, 1.0f), near);
    }
    __device__ __forceinline__ float divide(float value) const {
        const float quotient = __fmul_rn(value, inverse);
        return __fmaf_rn(inverse, __fmaf_rn(quotient, -by, value), quotient);
    }
};

// The roundings, as the host names them.
constexpr unsigned PLAIN = 0, ROTATED = 1;

// Values next to each other that a thread rounds at once.
constexpr int NEIGHBOURS = 4;

// A warp, lane `lane` holding `values` from value `at` of the token's `row` of `cols` on: rounds its four groups to int8
// as round_group does one; values past the row's are left out.
__device__ __forceinline__ void round_groups(const float (&values)[NEIGHBOURS], uint8_t* row, int cols, int at,
                                             int lane) {
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < NEIGHBOURS; ++k) {
        amax = fmaxf(amax, fabsf(values[k]));
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float scale = amax / 127.0f;
    int sum = 0;
    uint32_t levels = 0;
#pragma unroll
    for (int k = 0; k < NEIGHBOURS; ++k) {
        const int level = amax == 0.0f ? 0 : __float2int_rn(values[k] / scale);
        sum += level;
        levels |= (static_cast<uint32_t>(level) & 0xFFu) << (8 * k);
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (at >= cols) {
        return;
    }
    *reinterpret_cast<uint32_t*>(row + at) = levels;
    if (lane % 8 == 0) {
        float* scales = reinterpret_cast<float*>(row + cols);
        scales[at / 32] = scale;
        scales[cols / 32 + at / 32] = static_cast<float>(sum) * scale;
    }
}

// The thread's values of the row of `cols` at `x` from value `at` on, zeros past its end.
__device__ __forceinline__ void load_neighbours(const float* x, int cols, int at, float (&values)[NEIGHBOURS]) {
    const float4 loaded = at < cols ? *reinterpret_cast<const float4*>(x + at) : float4{};
    values[0] = loaded.x;
    values[1] = loaded.y;
    values[2] = loaded.z;
    values[3] = loaded.w;
}

// Makes the ups in `values` the row's `weight` times silu(gate) * up, the two clamped to `limit` when it is positive.
__device__ __forceinline__ void gate_neighbours(const float (&gates)[NEIGHBOURS], float (&values)[NEIGHBOURS],
                                                float weight, float limit) {
#pragma unroll
    for (int k = 0; k < NEIGHBOURS; ++k) {
        float g = gates[k], u = values[k];
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float silu = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
        values[k] = __fmul_rn(weight, __fmul_rn(silu, u));
    }
}

// From here on `tanhf` takes an exponential, below it a polynomial alone.
constexpr float TANH_SPLIT = 0.6f;

// Makes each value x of `values` the row's `weight` times the square of `limit * tanh(x / limit)` where it is positive,
// else zero.
template <int N>
__device__ __forceinline__ void square_values(float (&values)[N], float weight, const Divisor& limit) {
    bool large = false;
#pragma unroll
    for (int k = 0; k < N; ++k) {
        values[k] = limit.divide(fmaxf(values[k], 0.0f));
        large |= !(fabsf(values[k]) < TANH_SPLIT);
    }
    // The branch leaves the exponentials out of the warps that hold small values alone.
    if (large) {
#pragma unroll
        for (int k = 0; k < N; ++k) {
            // Where the quotient overflowed `tanh` is one; it is odd, so the signs keep the two calls apart.
            values[k] = -tanhf(-(values[k] < 16.0f ? values[k] : 16.0f));
        }
    } else {
#pragma unroll
        for (int k = 0; k < N; ++k) {
            values[k] = fabsf(values[k]) >= TANH_SPLIT ? 0.0f : tanhf(values[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const float kept = __fmul_rn(limit.by, values[k]);
        values[k] = __fmul_rn(weight, __fmul_rn(kept, kept));
    }
}

// One over the root of 128, which scales the sums of a rotation.
constexpr float TURNED_SCALE = 0.08838834764831845f;

// A warp's run of 128 values rotated by the normalised Walsh-Hadamard matrix, lane `lane` holding its `values`.
__device__ __forceinline__ void rotate_run(float (&values)[NEIGHBOURS], int lane) {
    const float a = values[0] + values[1], b = values[0] - values[1];
    const float c = values[2] + values[3], d = values[2] - values[3];
    values[0] = a + c;
    values[1] = b + d;
    values[2] = a - c;
    values[3] = b - d;
#pragma unroll
    for (int half = 1; half < 32; half *= 2) {
#pragma unroll
        for (int k = 0; k < NEIGHBOURS; ++k) {
            const float other = __shfl_xor_sync(0xffffffffu, values[k], half);
            values[k] = (lane & half) != 0 ? other - values[k] : values[k] + other;
        }
    }
#pragma unroll
    for (int k = 0; k < NEIGHBOURS; ++k) {
        values[k] *= TURNED_SCALE;
    }
}

// Values next to each other that a thread takes where a block holds whole runs of a row.
constexpr int SIXTEEN = 16;

// Eight lanes holding a run of 128 `values`, lane `eighth` its sixteen: rotates them as rotate_run does.
__device__ __forceinline__ void rotate_sixteen(float (&values)[SIXTEEN], int eighth) {
#pragma unroll
    for (int half = 1; half < SIXTEEN; half *= 2) {
#pragma unroll
        for (int k = 0; k < SIXTEEN; ++k) {
            if ((k & half) == 0) {
                const float a = values[k], b = values[k + half];
                values[k] = a + b;
                values[k + half] = a - b;
            }
        }
    }
#pragma unroll
    for (int half = 1; half < 8; half *= 2) {
        const float sign = (eighth & half) != 0 ? -1.0f : 1.0f;
#pragma unroll
        for (int k = 0; k < SIXTEEN; ++k) {
            values[k] = __fmaf_rn(values[k], sign, __shfl_xor_sync(0xffffffffu, values[k], half));
        }
    }
#pragma unroll
    for (int k = 0; k < SIXTEEN; ++k) {
        values[k] *= TURNED_SCALE;
    }
}

// Two lanes holding a group of 32 `values`, each its sixteen: rounds them to int8 as round_group does, from value `at`
// of the token's `row` of `cols` on, and writes them where `written`.
__device__ __forceinline__ void round_sixteen(const float (&values)[SIXTEEN], uint8_t* row, int cols, int at,
                                              bool written) {
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < SIXTEEN; ++k) {
        amax = fmaxf(amax, fabsf(values[k]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float scale;
    int levels[SIXTEEN];
    if (amax == 0.0f || (amax > 0x1p-60f && amax < 0x1p60f)) {
        scale = Divisor(127.0f).divide(amax);
        Divisor by(scale);
        by.inverse = amax == 0.0f ? 0.0f : by.inverse;
#pragma unroll
        for (int k = 0; k < SIXTEEN; ++k) {
            // Added to 1.5 * 2^23, a level is what the sum's bits hold past that number's.
            levels[k] = static_cast<int>(__float_as_uint(__fadd_rn(by.divide(values[k]), 0x1.8p23f)) - 0x4B400000u);
        }
    } else {
        scale = amax / 127.0f;
#pragma unroll
        for (int k = 0; k < SIXTEEN; ++k) {
            levels[k] = __float2int_rn(values[k] / scale);
        }
    }
    int sum = 0;
    uint32_t words[SIXTEEN / 4] = {};
#pragma unroll
    for (int k = 0; k < SIXTEEN; ++k) {
        sum += levels[k];
        words[k / 4] |= (static_cast<uint32_t>(levels[k]) & 0xFFu) << (8 * (k % 4));
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if (!written) {
        return;
    }
    *reinterpret_cast<uint4*>(row + at) = make_uint4(words[0], words[1], words[2], words[3]);
    if (at % 32 == 0) {
        float* scales = reinterpret_cast<float*>(row + cols);
        scales[at / 32] = scale;
        scales[cols / 32 + at / 32] = static_cast<float>(sum) * scale;
    }
}
