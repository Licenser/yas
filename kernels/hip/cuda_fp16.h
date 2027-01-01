// What the kernels take from CUDA's headers, on HIP: the names HIP lacks, and warp operations that take a warp's mask.

#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <type_traits>

#define __grid_constant__
#define HIP_DEVICE __device__ __forceinline__

// The waves that each of the four SIMDs of a WGP holds where `blocks` blocks of `threads` threads lie beside each other.
__host__ __device__ constexpr int hip_waves(int threads, int blocks) {
    const int waves = ((threads + 31) / 32 * blocks + 3) / 4;
    return waves > 1 ? waves : 1;
}
// HIP takes the second bound as waves a SIMD, and leaves each no more registers than fit that often.
#undef __launch_bounds__
#define HIP_BOUNDS_1(threads) __attribute__((amdgpu_flat_work_group_size(1, (threads))))
#define HIP_BOUNDS_2(threads, blocks) \
    __attribute__((amdgpu_flat_work_group_size(1, (threads)), amdgpu_waves_per_eu(hip_waves(threads, blocks))))
#define HIP_BOUNDS(_1, _2, form, ...) form
#define __launch_bounds__(...) HIP_BOUNDS(__VA_ARGS__, HIP_BOUNDS_2, HIP_BOUNDS_1, )(__VA_ARGS__)

// The bits of `from` as a `To`.
template <typename To, typename From>
HIP_DEVICE To hip_cast(const From& from) {
    return __builtin_bit_cast(To, from);
}

// CUDA's operations that round once each: HIP's forms of them let the compiler make one of a product and a sum.
HIP_DEVICE float hip_mul_rn(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}
HIP_DEVICE float hip_add_rn(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}
HIP_DEVICE float hip_sub_rn(float a, float b) {
#pragma clang fp contract(off)
    return a - b;
}
#define __fmul_rn hip_mul_rn
#define __fadd_rn hip_add_rn
#define __fsub_rn hip_sub_rn

// Whether `at` lies in the card's memory, which `__builtin_assume` tells the compiler of matrices taken from a struct.
HIP_DEVICE bool hip_is_global(const void* at) {
#ifdef __HIP_DEVICE_COMPILE__
    return !__builtin_amdgcn_is_shared(at) && !__builtin_amdgcn_is_private(at);
#else
    return true;
#endif
}

// A load by the cache that a whole card shares.
// TODO: time loads past the L0 and L1 on RDNA, by the streaming hint of `__builtin_nontemporal_load`.
template <typename T>
HIP_DEVICE T __ldcg(const T* at) {
    return *at;
}

// `sum` plus the products of four bytes of `a` with four of `b`, each signed or not as its type is.
template <bool A_SIGNED, bool B_SIGNED>
HIP_DEVICE int hip_dots(uint32_t a, uint32_t b, int sum) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_sudot4(A_SIGNED, a, B_SIGNED, b, sum, false);
#else
    return sum;
#endif
}
HIP_DEVICE int __dp4a(int a, int b, int sum) { return hip_dots<true, true>(a, b, sum); }
HIP_DEVICE int __dp4a(unsigned a, int b, int sum) { return hip_dots<false, true>(a, b, sum); }
HIP_DEVICE int __dp4a(int a, unsigned b, int sum) { return hip_dots<true, false>(a, b, sum); }
HIP_DEVICE unsigned __dp4a(unsigned a, unsigned b, unsigned sum) { return hip_dots<false, false>(a, b, sum); }

// Each byte of `a` less that of `b`.
HIP_DEVICE unsigned __vsub4(unsigned a, unsigned b) {
    return ((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u);
}

// The bytes of `high` and `low`, 7 to 0, that the nibbles of `selectors` name; one past 7 gives the byte's sign in all bits.
// TODO: tables of byte selectors on RDNA, which `v_perm_b32` takes as they are: this spreads the nibbles for each pick.
HIP_DEVICE uint32_t hip_pick_bytes(uint32_t low, uint32_t high, uint32_t selectors) {
#ifdef __HIP_DEVICE_COMPILE__
    uint32_t each = selectors & 0xFFFFu;
    each = (each | each << 8) & 0x00FF00FFu;
    each = (each | each << 4) & 0x0F0F0F0Fu;
    const uint32_t picked = __builtin_amdgcn_perm(high, low, each & 0x07070707u);
    const uint32_t signs = (each >> 3 & 0x01010101u) * 255u, negative = (picked >> 7 & 0x01010101u) * 255u;
    return (picked & ~signs) | (negative & signs);
#else
    return low;
#endif
}

// Bytes of `low` and `high` by the nibbles of `selectors`, 0 to 3 of the first and 4 to 7 of the second, in the place of
// HIP's own, which looks them up in an array in memory.
HIP_DEVICE uint32_t hip_byte_perm(uint32_t low, uint32_t high, uint32_t selectors) {
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t each =
        (selectors & 0x7u) | (selectors & 0x70u) << 4 | (selectors & 0x700u) << 8 | (selectors & 0x7000u) << 12;
    return __builtin_amdgcn_perm(high, low, each);
#else
    return low;
#endif
}
#define __byte_perm hip_byte_perm

// The bytes of `low` and `high` that the bytes of `each` name, 0 to 3 of the first and 4 to 7 of the second.
HIP_DEVICE uint32_t hip_perm(uint32_t low, uint32_t high, uint32_t each) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_perm(high, low, each);
#else
    return low;
#endif
}

// The reciprocal of `by` within a unit in its last place.
HIP_DEVICE float hip_reciprocal(float by) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_rcpf(by);
#else
    return 1.0f / by;
#endif
}

// Keeps `value` in a register of its own, which the compiler takes for changed.
template <typename T>
HIP_DEVICE void hip_hold(T& value) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+v"(value));
#endif
}

// The address in shared memory that `at` stands for, and a load from such an address.
HIP_DEVICE unsigned __cvta_generic_to_shared(const void* at) {
    return static_cast<unsigned>(reinterpret_cast<uintptr_t>(at));
}

template <typename T>
HIP_DEVICE T hip_shared_at(unsigned address) {
#ifdef __HIP_DEVICE_COMPILE__
    return *(const __attribute__((address_space(3))) T*)address;
#else
    return T{};
#endif
}

// ---------------------------------------------------------------- lanes of a wave

// The word `value` of lane `lane ^ APART`.
template <int APART>
HIP_DEVICE uint32_t word_across(uint32_t value) {
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (APART == 16) {
        return __builtin_amdgcn_permlanex16(value, value, 0x76543210u, 0xFEDCBA98u, false, false);
    } else {
        // DPP's `row_xmask`, which goes with an addition into one instruction.
        return __builtin_amdgcn_update_dpp(value, value, 0x160 | APART, 0xF, 0xF, false);
    }
#else
    return value;
#endif
}

// The word `value` of lane `lane`, taken modulo 32.
HIP_DEVICE uint32_t word_of(uint32_t value, int lane) {
#ifdef __HIP_DEVICE_COMPILE__
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute((lane & 31) << 2, static_cast<int>(value)));
#else
    return value;
#endif
}

// `value`, word by word through `each`.
template <typename T, typename Each>
HIP_DEVICE T by_words(const T& value, const Each& each) {
    static_assert(sizeof(T) % 4 == 0 || sizeof(T) < 4, "whole words, or a part of one");
    if constexpr (sizeof(T) < 4) {
        uint32_t word = 0;
        __builtin_memcpy(&word, &value, sizeof(T));
        word = each(word);
        T got;
        __builtin_memcpy(&got, &word, sizeof(T));
        return got;
    } else {
        uint32_t words[sizeof(T) / 4];
        __builtin_memcpy(words, &value, sizeof(T));
#pragma unroll
        for (uint32_t& word : words) {
            word = each(word);
        }
        T got;
        __builtin_memcpy(&got, words, sizeof(T));
        return got;
    }
}

// The warp operations of all 32 lanes: every caller names the full mask.
template <typename T>
HIP_DEVICE T wave_shuffle(unsigned, T value, int lane) {
    return by_words(value, [=](uint32_t word) { return word_of(word, lane); });
}

// The same among each `width` lanes, a power of two.
template <typename T>
HIP_DEVICE T wave_shuffle(unsigned mask, T value, int lane, int width) {
    const int self = threadIdx.x % 32;
    return wave_shuffle(mask, value, (self & -width) | (lane & (width - 1)));
}

template <typename T>
HIP_DEVICE T wave_shuffle_xor(unsigned, T value, int apart) {
    // Distances the compiler knows take an instruction between registers, others go by the shared memory's crossbar.
    return by_words(value, [=](uint32_t word) {
        if (__builtin_constant_p(apart)) {
            switch (apart) {
                case 1: return word_across<1>(word);
                case 2: return word_across<2>(word);
                case 4: return word_across<4>(word);
                case 8: return word_across<8>(word);
                case 16: return word_across<16>(word);
                default: break;
            }
        }
        return word_of(word, static_cast<int>(threadIdx.x % 32) ^ apart);
    });
}

// A lane past the wave's ends keeps its own value.
template <typename T>
HIP_DEVICE T wave_shuffle_up(unsigned, T value, unsigned by) {
    const int lane = threadIdx.x % 32, from = lane - static_cast<int>(by);
    return by_words(value, [=](uint32_t word) { return word_of(word, from < 0 ? lane : from); });
}

template <typename T>
HIP_DEVICE T wave_shuffle_down(unsigned, T value, unsigned by) {
    const int lane = threadIdx.x % 32, from = lane + static_cast<int>(by);
    return by_words(value, [=](uint32_t word) { return word_of(word, from > 31 ? lane : from); });
}

HIP_DEVICE unsigned wave_ballot(unsigned, int predicate) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_ballot_w32(predicate != 0);
#else
    return 0;
#endif
}

HIP_DEVICE int wave_all(unsigned mask, int predicate) { return wave_ballot(mask, predicate) == mask; }
HIP_DEVICE int wave_any(unsigned mask, int predicate) { return wave_ballot(mask, predicate) != 0; }

// HIP's functions of these names check a 64-bit mask in a loop on every call.
#define __shfl_sync wave_shuffle
#define __shfl_xor_sync wave_shuffle_xor
#define __shfl_up_sync wave_shuffle_up
#define __shfl_down_sync wave_shuffle_down
#define __ballot_sync wave_ballot
#define __all_sync wave_all
#define __any_sync wave_any
#define __isGlobal hip_is_global

// ---------------------------------------------------------------- waves of a block, and blocks of a grid

// A 32-bit or 64-bit value of the card's memory as other blocks' writes leave it.
template <typename T>
HIP_DEVICE T hip_load_relaxed(const T* at) {
    return __hip_atomic_load(const_cast<T*>(at), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <typename T>
HIP_DEVICE T hip_load_acquire(const T* at) {
    return __hip_atomic_load(const_cast<T*>(at), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

template <typename T>
HIP_DEVICE void hip_store_relaxed(T* at, T value) {
    __hip_atomic_store(at, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

HIP_DEVICE void hip_add_release(unsigned* at, unsigned add) {
    __hip_atomic_fetch_add(at, add, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

HIP_DEVICE unsigned hip_add_acquire_release(unsigned* at, unsigned add) {
    return __hip_atomic_fetch_add(at, add, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}

// Barriers among some of a block's waves: RDNA 3 has one for a whole block alone. Each counts arrivals in shared memory.
constexpr int WAVE_BARRIERS = 16;
__shared__ unsigned wave_arrivals[WAVE_BARRIERS];

// Sets the barriers' counts to zero, before the block's first use of one.
HIP_DEVICE void start_wave_barriers() {
    if (threadIdx.x < WAVE_BARRIERS) {
        wave_arrivals[threadIdx.x] = 0;
    }
    __syncthreads();
}

// Waits for the `waves` waves that wait at barrier `number`, each lane's writes before it seen by all of them after it.
HIP_DEVICE void waves_sync(int number, unsigned waves) {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    if (threadIdx.x % 32 == 0) {
        unsigned* arrivals = wave_arrivals + number;
        const unsigned before =
            __hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        const unsigned all = before - before % waves + waves;
        // Counts only grow, so a wave that comes back for the next round leaves this one complete.
        while (static_cast<int>(__hip_atomic_load(arrivals, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP) - all) < 0) {
        }
    }
    __syncwarp();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#endif
}
