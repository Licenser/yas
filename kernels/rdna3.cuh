// The primitives in the instructions of RDNA 3 and RDNA 4: tile loads through registers, and 16 x 16 x 16 int8 and f16
// products by WMMA. A wave has 32 lanes, as a warp does.

#pragma once

#include <cstddef>
#include <cstdint>

#include "architecture.cuh"

typedef uint32_t Words2 __attribute__((ext_vector_type(2)));
typedef uint32_t Words4 __attribute__((ext_vector_type(4)));
typedef uint32_t Words8 __attribute__((ext_vector_type(8)));
typedef int Ints2 __attribute__((ext_vector_type(2)));
typedef int Ints4 __attribute__((ext_vector_type(4)));
typedef int Ints8 __attribute__((ext_vector_type(8)));
typedef float Floats2 __attribute__((ext_vector_type(2)));
typedef float Floats4 __attribute__((ext_vector_type(4)));
typedef float Floats8 __attribute__((ext_vector_type(8)));
typedef _Float16 Halves8 __attribute__((ext_vector_type(8)));
typedef _Float16 Halves16 __attribute__((ext_vector_type(16)));

#if defined(__GFX12__)
constexpr bool RDNA_4 = true;
#else
constexpr bool RDNA_4 = false;
#endif

// A load of a lane's own from the card's memory.
template <typename T>
HIP_DEVICE T load(const void* at) {
    return *(const __attribute__((address_space(1))) T*)at;
}

// A load that all lanes share, into scalar registers: `at` is the same in each.
template <typename T>
HIP_DEVICE T load_shared(const void* at) {
#ifdef __HIP_DEVICE_COMPILE__
    return *(const __attribute__((address_space(4))) T*)at;
#else
    return *static_cast<const T*>(at);
#endif
}

// A load from the block's shared memory, and a store there.
template <typename T>
HIP_DEVICE T load_staged(const void* at) {
#ifdef __HIP_DEVICE_COMPILE__
    return *(const __attribute__((address_space(3))) T*)at;
#else
    return *static_cast<const T*>(at);
#endif
}

template <typename T>
HIP_DEVICE void stage(void* at, const T& value) {
#ifdef __HIP_DEVICE_COMPILE__
    *(__attribute__((address_space(3))) T*)at = value;
#else
    *static_cast<T*>(at) = value;
#endif
}

// `value` as one the compiler knows nothing of: addresses made of it are computed where they are used, in the place of a
// register each from before the loop on.
HIP_DEVICE int anew(int value) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+v"(value));
#endif
    return value;
}

// Makes `result` here, before anything that follows is loaded, so that the operands of few products take registers at once.
template <typename Result>
HIP_DEVICE void settle(Result& result) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+v"(result)::"memory");
#endif
}

// `value`, which all lanes hold alike, told to the compiler as such.
HIP_DEVICE int uniform(int value) {
#ifdef __HIP_DEVICE_COMPILE__
    return static_cast<int>(__builtin_amdgcn_readfirstlane(value));
#else
    return value;
#endif
}

// A matrix instruction multiplies 16 rows by 16 columns over 16 values of k. Lane `l` gives row `l % 16` of A and column
// `l % 16` of B, all 16 k in order; on RDNA 4, whose lanes take 8 each, `half_of` leaves it those of its half.
//
// The products come back in 8 registers a lane, for column `l % 16` and the rows that this names of register `e`.
__host__ __device__ __forceinline__ constexpr int owned_row(int e, int lane) {
    return RDNA_4 ? 8 * (lane / 16) + e : 2 * e + lane / 16;
}

// The register and the half of the wave that have row `row` of the products.
__host__ __device__ __forceinline__ constexpr int register_of(int row) { return RDNA_4 ? row % 8 : row / 2; }
__host__ __device__ __forceinline__ constexpr int half_with(int row) { return RDNA_4 ? row / 8 : row % 2; }

template <typename T>
HIP_DEVICE auto half_of(T side) {
    return threadIdx.x % 32 < 16 ? side.lo : side.hi;
}

// `sums` plus the products of int8 levels `a` with those of `b`, signed or not as `A_SIGNED` and `B_SIGNED` say.
template <bool A_SIGNED = true, bool B_SIGNED = true>
HIP_DEVICE Ints8 wmma(Words4 a, Words4 b, Ints8 sums) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(A_SIGNED, (Ints4)a, B_SIGNED, (Ints4)b, sums, false);
#elif defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A_SIGNED, (Ints2)half_of(a), B_SIGNED, (Ints2)half_of(b),
                                                           sums, false);
#else
    return sums;
#endif
}

// `sums` plus the products of f16 values, added in f32.
HIP_DEVICE Floats8 wmma(Halves16 a, Halves16 b, Floats8 sums) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sums);
#elif defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(half_of(a), half_of(b), sums);
#else
    return sums;
#endif
}

struct Rdna3 {
    using E4m3 = E4m3InSteps;
    // The products come from WMMA, whose lanes hold whole rows and columns: what an engine has a form of its own for.
    static constexpr bool WHOLE_ROWS = true;
    static constexpr int ROWS = 128;
    // A copy lands as it is issued, so the ring holds the tile in use and the next.
    static constexpr int STAGES = 2;
    static constexpr bool CHUNKED_LEVELS = false;
    // What a work-group processor has for the blocks beside each other; one block takes at most half.
    static constexpr int SHARED_MEMORY = 128 << 10;

    // Copies 16 bytes from global memory to shared, or zeros where `bytes` is 0.
    HIP_DEVICE static void copy_16(void* to, const void* from, int bytes) {
        Words4 values = {0, 0, 0, 0};
        if (bytes != 0) {
            values = load<Words4>(from);
        }
        stage(to, values);
    }

    // Copies 8 bytes from global memory to shared.
    HIP_DEVICE static void copy_8(void* to, const void* from) { stage(to, load<Words2>(from)); }

    // Each copy has landed when it returns; the kernels' `__syncthreads` after a wait shows it to the block.
    HIP_DEVICE static void copies_grouped() {}
    template <int PENDING>
    HIP_DEVICE static void copies_pending() {}
    HIP_DEVICE static void copies_landed() {}

    // The fragments below lie in a warp's lanes as NVIDIA's instructions take them: lane 4g + t has the values of row or
    // column g at places t. Shuffles bring them into WMMA's order and back, 48 a product of 16 x 32 by 32 x 8: correct
    // and slow, for an engine without a form in `rdna3_*.cuh`.

    // Four 8 x 8 tiles of 16-bit values from shared memory, each lane giving the address of one tile's row.
    HIP_DEVICE static void ldmatrix_x4(uint32_t (&r)[4], const void* at) {
        const uint32_t address = __cvta_generic_to_shared(at);
        const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            r[tile] = hip_shared_at<uint32_t>(word_of(address, 8 * tile + g) + 4 * t);
        }
    }

    // ldmatrix_x4 with each tile transposed.
    HIP_DEVICE static void ldmatrix_x4_trans(uint32_t (&r)[4], const void* at) {
        const uint32_t address = __cvta_generic_to_shared(at);
        const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const uint32_t low = hip_shared_at<uint16_t>(word_of(address, 8 * tile + 2 * t) + 2 * g);
            const uint32_t high = hip_shared_at<uint16_t>(word_of(address, 8 * tile + 2 * t + 1) + 2 * g);
            r[tile] = low | high << 16;
        }
    }

    // C = A B: A 16 x 32 levels by row, B 32 x 8 by column, in the layout of `Turing::mma_k32`.
    HIP_DEVICE static void mma_k32(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
        Ints8 sums = {0, 0, 0, 0, 0, 0, 0, 0};
        sums = wmma(rows_of(a[0], a[1]), columns_of(b[0]), sums);
        sums = wmma(rows_of(a[2], a[3]), columns_of(b[1]), sums);
        as_fragment(sums, c);
    }

    // C = A B: A 16 x 16 levels by row, B 16 x 8 by column.
    HIP_DEVICE static void mma_k16(int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
        const Ints8 none = {0, 0, 0, 0, 0, 0, 0, 0};
        as_fragment(wmma(rows_of(a[0], a[1]), columns_of(b[0]), none), c);
    }

    // C += A B: A 16 x 16 f16 by row, B 16 x 8 by column, C in f32.
    HIP_DEVICE static void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        const Floats8 none = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Words8 left, right;
        left.lo = rows_of(a[0], a[1]), left.hi = rows_of(a[2], a[3]);
        right.lo = columns_of(b0), right.hi = columns_of(b1);
        float products[4];
        as_fragment(wmma((Halves16)left, (Halves16)right, none), products);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            c[i] += products[i];
        }
    }

    // C += A B as mma_f16, C in f16: rows g and g + 8, two columns a register.
    HIP_DEVICE static void mma_f16_in_half(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        float sums[4] = {};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 before = __half22float2(hip_cast<__half2>(c[i]));
            sums[2 * i] = before.x, sums[2 * i + 1] = before.y;
        }
        mma_f16(sums, a, b0, b1);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            c[i] = hip_cast<uint32_t>(__floats2half2_rn(sums[2 * i], sums[2 * i + 1]));
        }
    }

    // A kernel starts once the kernels queued before it are done.
    HIP_DEVICE static void start_dependents() {}
    HIP_DEVICE static void wait_for_previous() {}

    // Weights come into the L2 with their loads.
    HIP_DEVICE static void prefetch(const void*) {}

private:
    // Row `lane % 16` of an operand by row, whose rows g and g + 8 lie in `first` and `second` of lanes 4g to 4g + 3.
    HIP_DEVICE static Words4 rows_of(uint32_t first, uint32_t second) {
        const int row = threadIdx.x % 16;
        Words4 words;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t low = word_of(first, 4 * (row % 8) + t), high = word_of(second, 4 * (row % 8) + t);
            words[t] = row < 8 ? low : high;
        }
        return words;
    }

    // Column `lane % 16` of an operand by column, whose 8 columns lie in lanes 4g to 4g + 3.
    HIP_DEVICE static Words4 columns_of(uint32_t values) {
        const int column = threadIdx.x % 16;
        Words4 words;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t word = word_of(values, 4 * (column % 8) + t);
            words[t] = column < 8 ? word : 0u;
        }
        return words;
    }

    // The products of rows g and g + 8 with columns 2t and 2t + 1, from the wave's `sums`.
    template <typename Sums, typename T>
    HIP_DEVICE static void as_fragment(const Sums& sums, T (&c)[4]) {
        const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g + 8 * (i / 2), from = 2 * t + i % 2 + 16 * half_with(row);
            c[i] = T{};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (!RDNA_4 && e / 4 != i / 2) {
                    continue;
                }
                const uint32_t word = word_of(hip_cast<uint32_t>(static_cast<T>(sums[e])), from);
                c[i] = e == register_of(row) ? hip_cast<T>(word) : c[i];
            }
        }
    }
};

static_assert(Architecture<Rdna3>);

// An architecture whose products come from WMMA: what `rdna3_*.cuh` constrains its engines with, which are then picked
// over those of the shared headers.
template <typename Arch>
concept WholeRows = Architecture<Arch> && Arch::WHOLE_ROWS;
