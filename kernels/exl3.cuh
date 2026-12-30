// Products of matrices in EXL3 with tokens, by the steps of those in STQ: only their tiles and codebook are EXL3's. A
// tile of 16 x 16 weights is 256 windows of 16 bits, one a weight; that of the second of two neighbours ends where
// STQ's of both does. The format and its codebook are ExLlamaV3's, under its MIT licence in `third_party/exllamav3/`.

#pragma once

#include <sm_61_intrinsics.h>

#include "stq.cuh"

// What a window is multiplied by: the bytes of the product add up to its level.
constexpr uint32_t EXL3_FACTOR = 0x83dcd12du;

// How windows give weights, for every matrix.
struct Exl3Codebook {
    __device__ __forceinline__ explicit Exl3Codebook(const StqPiece&) {}
    // The weights of two windows times `scale`, that of the `first` in the low half.
    __device__ __forceinline__ __half2 weights(uint32_t first, uint32_t second, float scale) const {
        // The f16 of 1,024 plus a level is 0x6400 plus the level: those of both are summed as one word.
        const uint32_t low = __dp4a(first * EXL3_FACTOR, 0x01010101u, 0x64006400u);
        const uint32_t high = __dp4a(second * EXL3_FACTOR, 0x01010101u, 0u);
        // Rounded once: ExLlamaV3 rounds a level times 0.00676727294921875, less 3.453125.
        return __hfma2(stq_halves(low + (high << 16)), __float2half2_rn(0.00676727294921875f * scale),
                       __float2half2_rn(-10.3828125f * scale));
    }
};

// The tiles of a chunk as `stq_sums` takes them from a matrix in EXL3: four of a row of tiles, then the four below.
// A lane fetches up to `MOST` of their 16 bytes.
template <int MOST>
struct Exl3Chunk {
    static constexpr int FETCHED = MOST;
    using Codebook = Exl3Codebook;
    static constexpr bool BY_ROWS = true;
    __device__ __forceinline__ static size_t start(int two_rows, int at, int quads, int across) {
        return (2 * static_cast<size_t>(two_rows) * across + at) * step(quads);
    }
    __device__ __forceinline__ static int step(int quads) { return quads / 2; }
    __device__ __forceinline__ static int place(int k, int quads, int across) {
        return k < step(quads) ? k : k + (across - 1) * step(quads);
    }
    template <Architecture Arch>
    __device__ __forceinline__ static void prefetch(const uint4* tiles, int quads, int across, int parts, int cols,
                                                    int stride, int lane) {
        const int its = step(quads);
        const size_t apart = static_cast<size_t>(parts) * its, below = static_cast<size_t>(across) * its;
        stq_prefetch<Arch>(tiles, its, apart, cols, stride, lane);
        stq_prefetch<Arch>(tiles + below, its, apart, cols, stride, lane);
    }
};

// Where a lane finds its windows in a tile whose two weights take up to 10 bits: those of two pairs in 32 bits.
struct Exl3NarrowLane {
    uint32_t low[2], high[2], down[2], second, next, both;
    __device__ __forceinline__ Exl3NarrowLane(uint32_t lane, uint32_t words) {
        const uint32_t bits = words / 4, apart = (bits + 1) / 2;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            // Bits count from the highest of the tile's last word on, which comes before the first.
            const uint32_t start = (4 * lane + 2 * p + 1) * bits + 16 - apart, word = start / 32;
            low[p] = word == words ? 0 : word;
            high[p] = word == 0 ? words - 1 : word - 1;
            down[p] = 32 - start % 32;
        }
        second = 16 - apart;
        next = 16 - bits;
        both = 16 - bits - apart;
    }
    // The window of `span` that `by` moves to its top.
    __device__ __forceinline__ uint32_t window(uint32_t span, uint32_t by) const {
        return span >> by & 0xffff;
    }
};

template <int MOST>
struct Exl3Narrow : Exl3Chunk<MOST> {
    using Lane = Exl3NarrowLane;
    template <typename Put>
    __device__ __forceinline__ static void weights(const uint32_t* tile, const Lane& at, const Exl3Codebook& codebook,
                                                   float scale, const Put& put) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint64_t words = static_cast<uint64_t>(tile[at.high[p]]) << 32 | tile[at.low[p]];
            const uint32_t span = static_cast<uint32_t>(words >> at.down[p]);
            put(2 * p, codebook.weights(span >> 16, at.window(span, at.second), scale));
            put(2 * p + 1, codebook.weights(at.window(span, at.next), at.window(span, at.both), scale));
        }
    }
};

// The same for `BITS` to two weights, from 12 on: a lane's windows are in three words.
template <int BITS>
struct Exl3WideLane {
    uint32_t before, first, start;
    __device__ __forceinline__ Exl3WideLane(uint32_t lane, uint32_t words) {
        const uint32_t bit = (4 * lane + 1) * BITS + 16 - BITS / 2;
        first = bit / 32;
        before = first == 0 ? words - 1 : first - 1;
        start = bit % 32;
    }
    // The window that starts `AT` bits into the words.
    template <int AT>
    __device__ __forceinline__ static uint32_t window(const uint32_t (&words)[3]) {
        const uint32_t word = words[AT / 32];
        if constexpr (AT % 32 > 16) {
            return __funnelshift_l(words[AT / 32 + 1], word, AT % 32 - 16) & 0xffff;
        } else {
            return word >> (16 - AT % 32) & 0xffff;
        }
    }
};

template <int BITS, int MOST>
struct Exl3Wide : Exl3Chunk<MOST> {
    using Lane = Exl3WideLane<BITS>;
    // The weights whose windows start `AT` bits into `words` and those of a weight further.
    template <int AT>
    __device__ __forceinline__ static __half2 pair(const uint32_t (&words)[3], const Exl3Codebook& codebook,
                                                   float scale) {
        return codebook.weights(Lane::template window<AT>(words), Lane::template window<AT + BITS / 2>(words), scale);
    }
    template <typename Put>
    __device__ __forceinline__ static void weights(const uint32_t* tile, const Lane& at, const Exl3Codebook& codebook,
                                                   float scale, const Put& put) {
        // The last lane's `low` may be past the tile, where none of its windows are.
        const uint32_t high = tile[at.before], middle = tile[at.first], low = tile[at.first + 1];
        // From the lane's first bit on.
        const uint32_t words[3] = {__funnelshift_l(middle, high, at.start), __funnelshift_l(low, middle, at.start),
                                   low << at.start};
        put(0, pair<0>(words, codebook, scale));
        put(1, pair<BITS>(words, codebook, scale));
        put(2, pair<2 * BITS>(words, codebook, scale));
        put(3, pair<3 * BITS>(words, codebook, scale));
    }
};

// Which tiles hold those of a matrix in EXL3, whatever its bits.
struct Exl3 {
    static constexpr int QUADS = 128;
    // TODO: time the tensor cores multiplying 1,024 plus the levels, with the tokens' own sums taken off in the end,
    // for up to 8 tokens, as they add the halves of STQ's weights.
    static constexpr bool HALVES = false;
    template <typename Run>
    __device__ __forceinline__ static auto with_tiles(uint32_t words, const Run& run) {
        switch (words / 4) {
            case 16: return run(static_cast<Exl3Wide<16, 4>*>(nullptr));
            case 14: return run(static_cast<Exl3Wide<14, 4>*>(nullptr));
            case 12: return run(static_cast<Exl3Wide<12, 3>*>(nullptr));
            case 10: return run(static_cast<Exl3Narrow<3>*>(nullptr));
            default: return run(static_cast<Exl3Narrow<2>*>(nullptr));
        }
    }
};

// The sums of an architecture, between STQ's steps before and after them.
#define EXL3_KERNELS(Arch)                              \
    STQ_SUMS(Arch, Exl3, exl3_few, 1, 16)               \
    STQ_SUMS(Arch, Exl3, exl3_many, 4, 10)              \
    STQ_HALF_SUMS(Arch, Exl3, exl3_many_in_half, 4, 10) \
    STQ_PICKED_SUMS(Arch, Exl3, exl3_few_picked, 16)
