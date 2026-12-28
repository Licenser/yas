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

// Subgroups of 16, which Xe2's matrix engine takes: on Intel the hardware's, on NVIDIA half a warp, whose
// products of matrices the lanes compute by shuffles, so that kernels of them run here as on Xe2.
#ifdef INTEL_WARPS
#define SUBGROUPS_16 __attribute__((intel_reqd_sub_group_size(16)))
#else
#define SUBGROUPS_16
#endif

// The work-item's lane in its subgroup of 16.
inline int lane_16(void) { return (int)(get_local_id(0) % 16); }

// The bits of `value` of lane `lane` of the subgroup of 16.
inline uint shuffle_16(uint value, int lane) {
#ifdef INTEL_WARPS
    return intel_sub_group_shuffle(value, (uint)lane);
#else
    uint r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x101f, 0xffffffff;" : "=r"(r) : "r"(value), "r"(lane));
    return r;
#endif
}

inline float shuffle_16_f(float value, int lane) { return as_float(shuffle_16(as_uint(value), lane)); }
inline ulong shuffle_16_ul(ulong value, int lane) {
    const uint2 halves = as_uint2(value);
    return as_ulong((uint2)(shuffle_16(halves.x, lane), shuffle_16(halves.y, lane)));
}

#if defined(cl_intel_subgroup_matrix_multiply_accumulate)
// `acc` plus the products of the 8 rows of 32 int8 levels of `a` with the 16 columns of `b`: lane `l` holds
// levels `2 l` and `2 l + 1` of each row of `a`, and column `l` of `b` and of the result, four levels an int.
inline int8 dpas_i8(short8 a, int8 b, int8 acc) { return intel_sub_group_i8_i8_matrix_mad_k32(a, b, acc); }
#elif defined(PTX_WARPS)
// Called, not inlined, so that the compiler builds its shuffles once and not at each of a tile's calls.
__attribute__((noinline)) int8 dpas_i8(short8 a, int8 b, int8 acc) {
    // Lane `l`'s levels of rows `2 i` and `2 i + 1`, a half each of `pairs[i]`.
    const uint4 held = as_uint4(a);
    const uint pairs[4] = {held.x, held.y, held.z, held.w};
    const int column[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
    int sums[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
    for (int l = 0; l < 16; ++l) {
        // Levels `2 l` and `2 l + 1` of the lane's column: half of its int `l / 2`.
        const int pair = column[l / 2] >> (16 * (l % 2));
        const int low = (char)(pair & 0xFF), high = (char)((pair >> 8) & 0xFF);
        for (int i = 0; i < 4; ++i) {
            const uint got = shuffle_16(pairs[i], l);
            for (int half_ = 0; half_ < 2; ++half_) {
                const uint levels = got >> (16 * half_);
                sums[2 * i + half_] += (char)(levels & 0xFF) * low + (char)((levels >> 8) & 0xFF) * high;
            }
        }
    }
    return (int8)(sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6], sums[7]);
}
#endif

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

// One over the root of `eps` and the mean of a row's `n` squares, `own` a work-item's sum of them: a warp works it out
// for its work-group, whose warps are a power of two.
// TODO: time CUDA's sums in pairs of floats on Xe2, whose doubles are slower than its floats: 2.8 us for 4.2 on an A40.
inline float host_factor(wide own, int n, float eps, __local wide* partial, __local float* factor) {
    const int warp = (int)get_local_id(0) / 32, lane = (int)get_local_id(0) % 32, warps = (int)get_local_size(0) / 32;
    for (int offset = 16; offset > 0; offset /= 2) {
        own = wide_plus(own, wide_shfl_xor(own, offset));
    }
    if (lane == 0) {
        partial[warp] = own;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (warp == 0) {
        wide sum = partial[lane % warps];
        for (int offset = warps / 2; offset > 0; offset /= 2) {
            sum = wide_plus(sum, wide_shfl_xor(sum, offset));
        }
        if (lane == 0) {
            *factor = 1.0f / sqrt(wide_float(sum, n) + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return *factor;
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
