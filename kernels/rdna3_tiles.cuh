// Tiles of 16 x 16 products by WMMA: which row or column each lane takes, and the sums in the layout of a warp's
// fragments, as the shared headers go on with them.

#pragma once

#include "rdna3.cuh"

// The rows of a tile are dealt to the 16 places of WMMA's operand A so that a lane's sums are of rows 4p to 4p + 3 and
// 8 + 4p to 8 + 4p + 3, for its half p of the wave; the columns so that four lanes 4 apart hold a fragment's.

// The row of a tile that register `e` of a lane in half `p` of the wave sums.
__host__ __device__ __forceinline__ constexpr int tile_row(int p, int e) { return 4 * p + e % 4 + 8 * (e / 4); }

// The row that lane `lane` gives for operand A, and the column it gives for B, whose sums it gets.
__host__ __device__ __forceinline__ constexpr int row_given(int lane) {
    return tile_row(half_with(lane % 16), register_of(lane % 16));
}
__host__ __device__ __forceinline__ constexpr int column_given(int lane) {
    return 2 * (lane % 4) + lane % 8 / 4 + 8 * (lane % 16 / 8);
}

// Of 16 floats in shared memory from `tile` on, one a row of a tile, those of the 8 rows that a lane sums.
HIP_DEVICE Floats8 of_rows(const float* tile) {
    const int own = 4 * (threadIdx.x % 32 / 16);
    Floats8 values;
    values.lo = load_staged<Floats4>(tile + own);
    values.hi = load_staged<Floats4>(tile + own + 8);
    return values;
}

// Two times 16 bytes as 16 halves.
HIP_DEVICE Halves16 halves_of(Words4 first, Words4 second) {
    Words8 words;
    words.lo = first, words.hi = second;
    return (Halves16)words;
}

// 32 bytes of shared memory as 16 halves, from two places of 16 bytes: on RDNA 4 the 16 that the lane multiplies, twice.
HIP_DEVICE Halves16 staged_halves(const void* first, const void* second) {
    if constexpr (RDNA_4) {
        const Words4 own = load_staged<Words4>(threadIdx.x % 32 < 16 ? first : second);
        return halves_of(own, own);
    } else {
        return halves_of(load_staged<Words4>(first), load_staged<Words4>(second));
    }
}

// 16 bytes of shared memory as an operand's row of levels or codes: on RDNA 4 the 8 that the lane multiplies, twice.
HIP_DEVICE Words4 staged_row(const void* at) {
    if constexpr (RDNA_4) {
        const Words2 own = load_staged<Words2>(static_cast<const uint8_t*>(at) + threadIdx.x % 32 / 16 * 8);
        return Words4{own[0], own[1], own[0], own[1]};
    } else {
        return load_staged<Words4>(at);
    }
}

// Four values a lane over four lanes, LOW and HIGH from each other: value `k` of the `i`th comes to be value `i` of the
// `k`th, where `LOW` tells the odd lanes from the even and `HIGH` the last two from the first.
template <int LOW, int HIGH = 2 * LOW, typename T>
HIP_DEVICE void turn_four(T (&v)[4]) {
    const int lane = threadIdx.x % 32;
    const auto trade = [&](int apart, int low, int high) {
        // The lower lane gives its high value for the upper one's low value.
        const bool upper = lane & apart;
        const T got = __shfl_xor_sync(0xffffffffu, upper ? v[low] : v[high], apart);
        v[low] = upper ? got : v[low];
        v[high] = upper ? v[high] : got;
    };
    trade(HIGH, 0, 2);
    trade(HIGH, 1, 3);
    trade(LOW, 0, 1);
    trade(LOW, 2, 3);
}

// A tile's `sums` as two fragments of a warp, of columns 0 to 7 and 8 to 15: lane 4g + t has the sums of rows g and
// g + 8 with columns 2t and 2t + 1, in that order.
HIP_DEVICE void as_fragments(const Floats8& sums, float (&first)[4], float (&second)[4]) {
    float upper[4] = {sums[0], sums[1], sums[2], sums[3]}, lower[4] = {sums[4], sums[5], sums[6], sums[7]};
    turn_four<4>(upper);
    turn_four<4>(lower);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        first[k] = upper[k], first[2 + k] = lower[k];
        second[k] = upper[2 + k], second[2 + k] = lower[2 + k];
    }
}

// The other way to deal a tile's rows, for sums that are operands of a next product: a lane's are of rows 8p to 8p + 7,
// for its half p of the wave, and the column is `lane % 16`. The row that lane `lane` then gives for operand A.
__host__ __device__ __forceinline__ constexpr int run_given(int lane) {
    return register_of(lane % 16) + 8 * half_with(lane % 16);
}

// Operand A or B from what each half of the wave holds of it: lanes below 16 its first 8 halves, the others its last.
HIP_DEVICE Halves16 joined_halves(Words4 own) {
    Words8 all;
    if constexpr (RDNA_4) {
        all.lo = own, all.hi = own;
    } else {
        Words4 others;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            others[i] = __shfl_xor_sync(0xffffffffu, own[i], 16);
        }
        const bool first = threadIdx.x % 32 < 16;
        all.lo = first ? own : others, all.hi = first ? others : own;
    }
    return (Halves16)all;
}

// 16 floats rounded to halves.
HIP_DEVICE Halves16 rounded_halves(const Floats8& low, const Floats8& high) {
    Halves16 halves;
    halves.lo = __builtin_convertvector(low, Halves8);
    halves.hi = __builtin_convertvector(high, Halves8);
    return halves;
}

// An architecture with the instructions of `Arch` whose engines work on a warp's fragments: the parts of an engine in the
// shared headers that its form for whole rows goes on with.
template <typename Arch>
struct AsWarps : Arch {
    static constexpr bool WHOLE_ROWS = false;
};

// Whether `Levels` loads a row's 64 columns apart from decoding them.
template <typename Levels>
concept LoadsApart = requires(const typename Levels::Block* blocks, typename Levels::Words& words, int (&q)[16],
                              float (&d)[64 / Levels::SCALE], float (&m)[64 / Levels::SCALE]) {
    Levels::load(blocks, 0, words);
    Levels::unpack(words, 0, q, d, m);
};

// A row's 64 columns, asked for while others multiply and decoded later: by `Levels` as a whole, or its loads ahead.
// TODO: part the loads of the types that have `decode` alone, which wait for the memory in every step.
template <typename Levels>
struct Coming {
    const typename Levels::Block* blocks;
    int col;
    HIP_DEVICE void ask(const typename Levels::Block* from, int at) { blocks = from, col = at; }
    HIP_DEVICE void decode(int (&q)[16], float (&d)[64 / Levels::SCALE], float (&m)[64 / Levels::SCALE]) const {
        Levels::decode(blocks, col, q, d, m);
    }
};

template <LoadsApart Levels>
struct Coming<Levels> {
    typename Levels::Words words;
    int col;
    HIP_DEVICE void ask(const typename Levels::Block* from, int at) {
        col = at;
        Levels::load(from, at, words);
    }
    HIP_DEVICE void decode(int (&q)[16], float (&d)[64 / Levels::SCALE], float (&m)[64 / Levels::SCALE]) const {
        Levels::unpack(words, col, q, d, m);
    }
};
