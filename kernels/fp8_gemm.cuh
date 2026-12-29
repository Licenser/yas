// Products in 8-bit floats on the tensor cores: of matrices and tokens whose rows are each a power of two times values of
// E4M3, the least that keeps the largest within 448.

#pragma once

#include "half_gemm.cuh"
#include "levels.cuh"
#include "reduce.cuh"

// Values of its row a thread rounds at once.
constexpr int FP8_RUN = 8;

// The largest `value` over a block of whole warps, in every thread.
__device__ __forceinline__ float block_max(float value) {
    __shared__ float most[32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    value = warp_max(value);
    if (lane == 0) {
        most[warp] = value;
    }
    __syncthreads();
    return warp_max(lane < static_cast<int>(blockDim.x / 32) ? most[lane] : 0.0f);
}

// A row of f16.
struct HalfRow {
    const __half* values;
    __device__ __forceinline__ void run(int at, float (&v)[FP8_RUN]) const {
        const uint4 run = *reinterpret_cast<const uint4*>(values + at);
        const __half2* pairs = reinterpret_cast<const __half2*>(&run);
#pragma unroll
        for (int i = 0; i < FP8_RUN; ++i) {
            v[i] = __half2float(i % 2 == 0 ? __low2half(pairs[i / 2]) : __high2half(pairs[i / 2]));
        }
    }
};

// A row of MXFP8, whose values are those of E4M3 already.
template <Architecture Arch>
struct Mxfp8Row {
    const BlockMxfp8* blocks;
    __device__ __forceinline__ void run(int at, float (&v)[FP8_RUN]) const {
        const BlockMxfp8& block = blocks[at / 128];
        // A scale is 127 above its power of two, 2^-127 that of 0.
        const float scale = __uint_as_float(max(static_cast<uint32_t>(block.scales[at % 128 / 32]) << 23, 0x00400000u));
        const uint32_t* codes = reinterpret_cast<const uint32_t*>(block.codes + at % 128);
#pragma unroll
        for (int i = 0; i < FP8_RUN; i += 2) {
            const uint32_t two = codes[i / 4] >> (8 * (i % 4)) & 0xffff;
            const float2 values = __half22float2(Arch::E4m3::halves(static_cast<__nv_fp8x2_storage_t>(two)));
            v[i] = values.x * scale;
            v[i + 1] = values.y * scale;
        }
    }
};

// Writes a thread's values `v` times `inverse` to `to` as the codes nearest them.
template <Architecture Arch>
__device__ __forceinline__ void put_fp8_run(uint8_t* to, const float (&v)[FP8_RUN], float inverse) {
    uint32_t two[FP8_RUN / 2];
#pragma unroll
    for (int i = 0; i < FP8_RUN / 2; ++i) {
        two[i] = Arch::E4m3::codes(make_float2(v[2 * i] * inverse, v[2 * i + 1] * inverse));
    }
    *reinterpret_cast<uint2*>(to) = make_uint2(two[0] | two[1] << 16, two[2] | two[3] << 16);
}

// Block (row) of 256 threads: the `cols` values of `row`, a multiple of 8, as those of E4M3 nearest them into row
// `blockIdx.x` of `codes`, and the power of two they are times into `scales`.
template <Architecture Arch, typename Row>
__device__ __forceinline__ void row_to_fp8(uint8_t* codes, float* scales, const Row& row, int cols) {
    float v[FP8_RUN], most = 0x1p-110f;
    for (int at = threadIdx.x * FP8_RUN; at < cols; at += blockDim.x * FP8_RUN) {
        row.run(at, v);
#pragma unroll
        for (int i = 0; i < FP8_RUN; ++i) {
            most = fmaxf(most, fabsf(v[i]));
        }
    }
    const float scale = pow2_ceil(block_max(most) / FP8_MAX), inverse = pow2_inverse(scale);
    uint8_t* to = codes + static_cast<size_t>(blockIdx.x) * cols;
    for (int at = threadIdx.x * FP8_RUN; at < cols; at += blockDim.x * FP8_RUN) {
        row.run(at, v);
        put_fp8_run<Arch>(to + at, v, inverse);
    }
    if (threadIdx.x == 0) {
        scales[blockIdx.x] = scale;
    }
}

// The products of a fragment of 32 columns in E4M3, two in the place of an f16.
template <typename Arch>
struct Fp8Columns : BareColumns {
    __device__ __forceinline__ void add(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int, int,
                                        int) const {
        Arch::mma_fp8(c, a, b0, b1);
    }
};

// What the values of each row are times.
struct RowScales {
    const float* scales;
    __device__ __forceinline__ float operator()(int row) const { return scales[row]; }
};

#define FP8_GEMM(Arch)                                                                                           \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        half_to_fp8(uint8_t* codes, float* scales, const __half* from, int cols) {                               \
        row_to_fp8<Arch>(codes, scales, HalfRow{from + static_cast<size_t>(blockIdx.x) * cols}, cols);           \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        mxfp8_to_fp8(uint8_t* codes, float* scales, const BlockMxfp8* from, int cols) {                          \
        const Mxfp8Row<Arch> row{from + static_cast<size_t>(blockIdx.x) * (cols / 128)};                         \
        row_to_fp8<Arch>(codes, scales, row, cols);                                                              \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(128, 2)                                                         \
        fp8_gemm(const uint8_t* w, const float* w_scales, const uint8_t* x, const float* x_scales, HalfOuts of,  \
                 int all, int cols, int tokens) {                                                                \
        half_gemm_block<Arch, Fp8Columns<Arch>>(reinterpret_cast<const __half*>(w),                              \
                                                reinterpret_cast<const __half*>(x), of, all, cols / 2, tokens,   \
                                                RowScales{w_scales}, RowScales{x_scales});                       \
    }
