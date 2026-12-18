// What only the device's own compiler knows: which device it builds for. Each OpenCL source a
// device builds starts with this file as it is; the build script preprocesses the rest.
//
// A warp is 32 lanes on every device: on Intel a subgroup of 32, on NVIDIA's OpenCL, which has no
// subgroups, the hardware's warp, reached through PTX.

#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable
#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif

// The device's dialect: Intel's subgroups, or NVIDIA's PTX.
#if defined(cl_intel_subgroups)
#define INTEL_WARPS 1
#elif defined(cl_nv_pragma_unroll) || defined(cl_nv_device_attribute_query)
#define PTX_WARPS 1
#else
#error "the kernels need warps of 32 lanes: Intel's subgroups or NVIDIA's"
#endif

// The attribute of a kernel whose warps are 32 lanes: on Intel a subgroup of 32 each.
#ifdef INTEL_WARPS
#define WARPS_32 __attribute__((intel_reqd_sub_group_size(32)))
#else
#define WARPS_32
#endif

// The bits of `value` of the lane `lane ^ mask` of the warp.
inline uint shfl_xor_u(uint value, int mask) {
#ifdef INTEL_WARPS
    return intel_sub_group_shuffle_xor(value, (uint)mask);
#else
    uint r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(value), "r"(mask));
    return r;
#endif
}

// The bits of `value` of the lane `lane` of the warp.
inline uint shfl_u(uint value, int lane) {
#ifdef INTEL_WARPS
    return intel_sub_group_shuffle(value, (uint)lane);
#else
    uint r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(value), "r"(lane));
    return r;
#endif
}

// The bits of `value` of the lane `delta` below, a lane's own below `delta`.
inline uint shfl_up_u(uint value, int delta) {
#ifdef INTEL_WARPS
    const uint got = intel_sub_group_shuffle_up(value, value, (uint)delta);
    return (int)(get_local_id(0) % 32) < delta ? value : got;
#else
    uint r;
    asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;" : "=r"(r) : "r"(value), "r"(delta));
    return r;
#endif
}

// The bits of `value` of the lane `delta` above, a lane's own past the last.
inline uint shfl_down_u(uint value, int delta) {
#ifdef INTEL_WARPS
    const uint got = intel_sub_group_shuffle_down(value, value, (uint)delta);
    return (int)(get_local_id(0) % 32) + delta > 31 ? value : got;
#else
    uint r;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(value), "r"(delta));
    return r;
#endif
}

inline float shfl_xor_f(float value, int mask) { return as_float(shfl_xor_u(as_uint(value), mask)); }
inline int shfl_xor_i(int value, int mask) { return as_int(shfl_xor_u(as_uint(value), mask)); }
inline float shfl_f(float value, int lane) { return as_float(shfl_u(as_uint(value), lane)); }
inline int shfl_i(int value, int lane) { return as_int(shfl_u(as_uint(value), lane)); }
inline int shfl_up_i(int value, int delta) { return as_int(shfl_up_u(as_uint(value), delta)); }
inline int shfl_down_i(int value, int delta) { return as_int(shfl_down_u(as_uint(value), delta)); }
inline float shfl_up_f(float value, int delta) { return as_float(shfl_up_u(as_uint(value), delta)); }
inline float shfl_down_f(float value, int delta) { return as_float(shfl_down_u(as_uint(value), delta)); }

// The bits of `predicate` over the warp, lane `l`'s at bit `l`.
inline uint ballot(int predicate) {
#ifdef INTEL_WARPS
    uint bits = predicate ? 1u << (int)(get_local_id(0) % 32) : 0u;
    for (int offset = 16; offset > 0; offset /= 2) {
        bits |= shfl_xor_u(bits, offset);
    }
    return bits;
#else
    uint r;
    asm volatile("{ .reg .pred p; setp.ne.s32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }"
                 : "=r"(r)
                 : "r"(predicate));
    return r;
#endif
}

// Orders the warp's accesses to local memory before those after.
inline void syncwarp(void) {
#ifdef INTEL_WARPS
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#else
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
#endif
}

// A sum wider than a float's: a double where the device has them, else a float and its error.
#ifdef cl_khr_fp64
typedef double wide;
#define WIDE_ZERO 0.0
inline wide wide_add(wide sum, float value) { return sum + (double)value * (double)value; }
inline float wide_float(wide sum, int n) { return (float)(sum / n); }
inline wide wide_shfl_xor(wide value, int mask) {
    const uint2 bits = as_uint2(value);
    return as_double((uint2)(shfl_xor_u(bits.x, mask), shfl_xor_u(bits.y, mask)));
}
inline wide wide_plus(wide a, wide b) { return a + b; }
#else
typedef float2 wide;
#define WIDE_ZERO ((float2)(0.0f, 0.0f))
// The sum of two floats as the float nearest it and what that misses.
inline float2 two_sum(float a, float b) {
    const float s = a + b, v = s - a;
    return (float2)(s, (a - (s - v)) + (b - v));
}
inline wide wide_plus(wide a, wide b) {
    const float2 s = two_sum(a.x, b.x);
    const float lo = s.y + a.y + b.y;
    return two_sum(s.x, lo);
}
inline wide wide_add(wide sum, float value) {
    const float square = value * value;
    return wide_plus(sum, (float2)(square, fma(value, value, -square)));
}
inline float wide_float(wide sum, int n) { return (sum.x + sum.y) / n; }
inline wide wide_shfl_xor(wide value, int mask) {
    return (float2)(shfl_xor_f(value.x, mask), shfl_xor_f(value.y, mask));
}
#endif

// The sum of `value` over a block of whole warps, in every thread, as `block_sum`.
inline wide block_sum_wide(wide value, __local wide* partial) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = wide_plus(value, wide_shfl_xor(value, offset));
    }
    if ((int)(get_local_id(0) % 32) == 0) {
        partial[get_local_id(0) / 32] = value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int lane = (int)(get_local_id(0) % 32);
    value = lane < (int)get_local_size(0) / 32 ? partial[lane] : WIDE_ZERO;
    for (int offset = 16; offset > 0; offset /= 2) {
        value = wide_plus(value, wide_shfl_xor(value, offset));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return value;
}

// `c` plus the dot product of the four signed bytes of `a` and of `b`, as `__dp4a`.
inline int dp4a(int a, int b, int c) {
#if defined(PTX_WARPS)
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#elif defined(cl_khr_integer_dot_product) || defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
    return dot_acc_sat_4x8packed_ss_int((uint)a, (uint)b, c);
#else
    const char4 x = as_char4(a), y = as_char4(b);
    return c + x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
#endif
}

// The bytes of `x` and `y`, eight in all, picked as `selector`'s four nibbles say, as `__byte_perm`.
inline uint byte_perm(uint x, uint y, uint selector) {
#ifdef PTX_WARPS
    uint r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(selector & 0x7777u));
    return r;
#else
    const ulong bytes = ((ulong)y << 32) | x;
    uint r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint pick = (selector >> (4 * i)) & 7u;
        r |= (uint)((bytes >> (8 * pick)) & 0xFFu) << (8 * i);
    }
    return r;
#endif
}

// Orders this thread's accesses to global memory before it before those after it, for every work-group.
inline void device_fence(void) {
#if defined(PTX_WARPS)
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#elif __OPENCL_C_VERSION__ >= 200
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_device);
#else
    mem_fence(CLK_GLOBAL_MEM_FENCE);
#endif
}

// A barrier of the work-group whose global accesses before it are ordered for the whole device; on PTX the
// device-wide order comes from the fence of the thread that then arrives for the work-group.
inline void device_barrier(void) {
#if !defined(PTX_WARPS) && __OPENCL_C_VERSION__ >= 200
    work_group_barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE, memory_scope_device);
#else
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
#endif
}

// The word at `at` as the device last saw it, its writers' accesses before it seen by this thread's after it.
inline uint acquire_word(__global uint* at) {
#if defined(PTX_WARPS)
    uint now;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(at) : "memory");
    return now;
#elif __OPENCL_C_VERSION__ >= 200
    return atomic_load_explicit((volatile __global atomic_uint*)at, memory_order_acquire, memory_scope_device);
#else
    return atomic_or(at, 0u);
#endif
}

// Adds `value` to the float at `at`, as `atomicAdd`.
inline void atomic_add_float(volatile __global float* at, float value) {
#if defined(__opencl_c_ext_fp32_global_atomic_add)
    atomic_fetch_add_explicit((volatile __global atomic_float*)at, value, memory_order_relaxed);
#else
    uint old = as_uint(*at), seen;
    do {
        seen = old;
        old = atomic_cmpxchg((volatile __global uint*)at, seen, as_uint(as_float(seen) + value));
    } while (old != seen);
#endif
}
