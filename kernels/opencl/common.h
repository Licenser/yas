// What every OpenCL kernel source starts with: the names of a block's threads as the CUDA kernels give
// them, warps of 32 lanes on each device, and the arithmetic the CUDA kernels name by intrinsics.
//
// The kernels keep the CUDA kernels' contract: the same arguments and the same grid of blocks of
// threads, a block being a work-group and a warp 32 lanes of it. On Xe2 a warp is a subgroup of 32;
// on NVIDIA's OpenCL, which has no subgroups, it is the hardware's warp, reached through PTX.

#pragma once

// The kernel attribute `WARPS_32` and the functions of `dialect.h`, which the device's own
// compiler reads, as only it knows the device.
#define KERNEL __kernel WARPS_32
// A kernel whose work-groups are `threads` work-items, as the host reads it back.
#define KERNEL_OF(threads) __kernel WARPS_32 __attribute__((reqd_work_group_size(threads, 1, 1)))
// A kernel whose threads hold many values, with shuffles only within 16 lanes: Xe2 runs it in
// subgroups of 16, which give a thread twice the registers.
#if XE2
#define KERNEL_HOLDING __kernel SUBGROUPS_16
#else
#define KERNEL_HOLDING KERNEL
#endif

#define threadIdx_x ((int)get_local_id(0))
#define threadIdx_y ((int)get_local_id(1))
#define blockIdx_x ((int)get_group_id(0))
#define blockIdx_y ((int)get_group_id(1))
#define blockIdx_z ((int)get_group_id(2))
#define blockDim_x ((int)get_local_size(0))
#define blockDim_y ((int)get_local_size(1))
#define gridDim_x ((int)get_num_groups(0))
#define gridDim_y ((int)get_num_groups(1))
#define gridDim_z ((int)get_num_groups(2))

#define syncthreads() barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)

// A thread's lane in its warp, and its warp in its block.
#define LANE (threadIdx_x % 32)
#define WARP (threadIdx_x / 32)

// The sum of `value` over the warp's lanes, in every lane.
inline float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += shfl_xor_f(value, offset);
    }
    return value;
}

inline int warp_sum_i(int value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += shfl_xor_i(value, offset);
    }
    return value;
}

// The largest `value` over the warp's lanes, in every lane.
inline float warp_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = fmax(value, shfl_xor_f(value, offset));
    }
    return value;
}

inline ulong warp_max_ul(ulong value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        const uint2 halves = as_uint2(value);
        value = max(value, as_ulong((uint2)(shfl_xor_u(halves.x, offset), shfl_xor_u(halves.y, offset))));
    }
    return value;
}

// The sum of `value` over a block of whole warps, in every thread; `partial` holds 32 floats of
// local memory, which the next sum may take again.
inline float block_sum(float value, __local float* partial) {
    value = warp_sum(value);
    if (LANE == 0) {
        partial[WARP] = value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    value = warp_sum(LANE < blockDim_x / 32 ? partial[LANE] : 0.0f);
    barrier(CLK_LOCAL_MEM_FENCE);
    return value;
}

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Products, sums and quotients rounded once each, kept apart from any other operation, as the CUDA
// kernels' `__fmul_rn`, `__fadd_rn` and `__fdiv_rn` are; division is correctly rounded by the build.
inline float fmul_rn(float a, float b) {
#pragma OPENCL FP_CONTRACT OFF
    return a * b;
}
inline float4 fmul4_rn(float4 a, float4 b) {
#pragma OPENCL FP_CONTRACT OFF
    return a * b;
}
inline float fadd_rn(float a, float b) {
#pragma OPENCL FP_CONTRACT OFF
    return a + b;
}
inline float4 fadd4_rn(float4 a, float4 b) {
#pragma OPENCL FP_CONTRACT OFF
    return a + b;
}
inline float fsub_rn(float a, float b) {
#pragma OPENCL FP_CONTRACT OFF
    return a - b;
}
inline float fdiv_rn(float a, float b) {
#pragma OPENCL FP_CONTRACT OFF
    return a / b;
}

// The integer nearest `x`, ties to even, as `__float2int_rn`.
inline int float2int_rn(float x) { return convert_int_rte(x); }

// The f32 of an IEEE half given as its bits, and of a bfloat16, the top half of an f32.
inline float from_f16(ushort bits) { return vload_half(0, (const __private half*)&bits); }
inline float from_bf16(ushort bits) { return as_float((uint)bits << 16); }

// The bits of the f16 nearest `x`.
inline ushort f2h(float x) {
    ushort bits;
    vstore_half_rte(x, 0, (__private half*)&bits);
    return bits;
}

// Bytes of a token's row of int8 values: `cols` values, then a scale and a sum for each 32 of them.
#define INT8_ROW_BYTES(cols) ((cols) + (cols) / 32 * 2 * 4)
inline size_t int8_row_bytes(int cols) { return INT8_ROW_BYTES((size_t)cols); }

// Values of its row a thread of a norm loads before it sums their squares, and the warps of a norm's block.
#define NORM_LOADS 8
#define NORM_WARPS 8

// block_sum of a block of NORM_WARPS warps, with its bits, as the last sum of the block: no work-item waits for the
// others to have read `partial`.
inline float last_sum(float value, __local float* partial) {
    value = warp_sum(value);
    if (LANE == 0) {
        partial[WARP] = value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    value = partial[LANE % NORM_WARPS];
    for (int offset = NORM_WARPS / 2; offset > 0; offset /= 2) {
        value += shfl_xor_f(value, offset);
    }
    return value;
}

// Loads of what other work-groups of the same launch wrote, past any cache of the work-group's own.
inline float ldcg_f(__global const float* at) { return *(volatile __global const float*)at; }
inline float4 ldcg_f4(__global const float4* at) { return *(volatile __global const float4*)at; }
inline int4 ldcg_i4(__global const int4* at) { return *(volatile __global const int4*)at; }

// Defines `name`: a warp, lane `lane` holding `value`, rounds group `group` of the token's `row` of `cols` values,
// in the address space `SPACE`, to int8 levels, scaled so its largest magnitude is 127, with the group's scale and
// the sum of the values its levels stand for.
#define ROUND_GROUP(name, SPACE)                                                                                   \
    inline void name(float value, SPACE uchar* row, int cols, int group, int lane) {                               \
        float amax = fabs(value);                                                                                  \
        for (int offset = 16; offset > 0; offset /= 2) {                                                           \
            amax = fmax(amax, shfl_xor_f(amax, offset));                                                           \
        }                                                                                                          \
        const float scale = amax / 127.0f;                                                                         \
        const int level = amax == 0.0f ? 0 : float2int_rn(value / scale);                                          \
        row[group * 32 + lane] = (uchar)(char)level;                                                               \
        const float sum = warp_sum((float)level) * scale;                                                          \
        if (lane == 0) {                                                                                           \
            SPACE float* scales = (SPACE float*)(row + cols);                                                      \
            scales[group] = scale;                                                                                 \
            scales[cols / 32 + group] = sum;                                                                       \
        }                                                                                                          \
    }

ROUND_GROUP(round_group, __global)
ROUND_GROUP(round_group_local, __local)

// The roundings, as the host names them.
#define PLAIN 0
#define ROTATED 1

// Values next to each other that a thread rounds at once.
#define NEIGHBOURS 4

// A warp, lane `lane` holding `values` from value `at` of the token's `row` of `cols` on: rounds its four groups to int8
// as round_group does one; values past the row's are left out.
inline void round_groups(float4 values, __global uchar* row, int cols, int at, int lane) {
    const float4 sizes = fabs(values);
    float amax = fmax(fmax(sizes.x, sizes.y), fmax(sizes.z, sizes.w));
    for (int offset = 4; offset > 0; offset /= 2) {
        amax = fmax(amax, shfl_xor_f(amax, offset));
    }
    const float scale = amax / 127.0f;
    const int4 levels = amax == 0.0f ? (int4)(0) : convert_int4_rte(values / scale);
    int sum = levels.x + levels.y + levels.z + levels.w;
    for (int offset = 4; offset > 0; offset /= 2) {
        sum += shfl_xor_i(sum, offset);
    }
    if (at >= cols) {
        return;
    }
    vstore4(as_uchar4(convert_char4(levels)), 0, row + at);
    if (lane % 8 == 0) {
        __global float* scales = (__global float*)(row + cols);
        scales[at / 32] = scale;
        scales[cols / 32 + at / 32] = (float)sum * scale;
    }
}

// The thread's values of the row of `cols` at `x` from value `at` on, zeros past its end.
inline float4 load_neighbours(__global const float* x, int cols, int at) {
    return at < cols ? vload4(0, x + at) : (float4)(0.0f);
}

// The row's `weight` times silu(gate) * up of a thread's `gates` and `ups`, the two clamped to `limit` when it is
// positive.
inline float4 gate_neighbours(float4 gates, float4 ups, float weight, float limit) {
    float g[NEIGHBOURS], u[NEIGHBOURS];
    vstore4(gates, 0, g);
    vstore4(ups, 0, u);
    for (int k = 0; k < NEIGHBOURS; ++k) {
        if (limit > 0.0f) {
            g[k] = fmin(g[k], limit);
            u[k] = fmin(fmax(u[k], -limit), limit);
        }
        const float silu = fdiv_rn(g[k], fadd_rn(1.0f, exp(-g[k])));
        u[k] = fmul_rn(weight, fmul_rn(silu, u[k]));
    }
    return vload4(0, u);
}

// One over the root of 128, which scales the sums of a rotation.
#define TURNED_SCALE 0.08838834764831845f

// A warp's run of 128 values rotated by the normalised Walsh-Hadamard matrix, lane `lane` holding its `values`.
inline float4 rotate_run(float4 values, int lane) {
    values = (float4)(values.x + values.y, values.x - values.y, values.z + values.w, values.z - values.w);
    values = (float4)(values.xy + values.zw, values.xy - values.zw);
    for (int half_run = 1; half_run < 32; half_run *= 2) {
        const float4 other = (float4)(shfl_xor_f(values.x, half_run), shfl_xor_f(values.y, half_run),
                                      shfl_xor_f(values.z, half_run), shfl_xor_f(values.w, half_run));
        values = (lane & half_run) != 0 ? other - values : values + other;
    }
    return values * TURNED_SCALE;
}
