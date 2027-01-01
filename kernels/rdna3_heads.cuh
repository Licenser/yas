// What the attention engines on RDNA share: heads on their way to shared memory, scores and outputs by WMMA, and the
// weights between the two.

#pragma once

#include "half_gemm.cuh"
#include "rdna3_tiles.cuh"

// Offset in halves of chunk `c` of 8 of row `r` in a tile of `T` columns: 8 rows' loads at one chunk fall in distinct banks.
template <int T>
__host__ __device__ __forceinline__ constexpr int spread_at(int r, int c) {
    static_assert(T == 16 || T == 32 || T == 64 || T == 128);
    if constexpr (T == 16) {
        return r * 16 + 8 * (c ^ (r / 4 % 2));
    } else if constexpr (T == 32) {
        return r * 32 + 8 * (c ^ (r % 8 / 2));
    } else {
        return r * T + 8 * (c % 8 ^ r % 8) + c / 8 * 64;
    }
}

// Where a lane's row of a tile of rows `WIDTH` halves wide lies in shared memory, swizzled as `chunk_at` does it.
template <int WIDTH>
struct RowOf {
    // Those that the lane multiplies: on RDNA 4 every other one, by its half of the wave.
    static constexpr int EACH = RDNA_4 ? 1 : 2;
    const uint16_t* chunks[4 * EACH];
    HIP_DEVICE RowOf(const uint16_t* tile, int row) {
        const int half = RDNA_4 ? threadIdx.x % 32 / 16 : 0;
#pragma unroll
        for (int c = 0; c < 4 * EACH; ++c) {
            chunks[c] = tile + row * WIDTH + 8 * ((2 / EACH * c + half) ^ (row & 7));
        }
    }
    // Its 16 values from `16 * s` on, or those of the row `more` halves after it.
    HIP_DEVICE Halves16 slice(int s, int more = 0) const {
        const int apart = s / 4 * 64 + more;
        const uint16_t* const first = chunks[s % 4 * EACH] + apart;
        return staged_halves(first, chunks[s % 4 * EACH + EACH - 1] + apart);
    }
};

// Eight values of a tile's row `r` from column `8 * c` on, placed in shared memory by column: value `i` as entry `r` of
// column `8 * c + i`, so that WMMA's operand B, 16 rows of a column, is two loads.
template <int T>
HIP_DEVICE void stage_by_column(uint16_t* to, int r, int c, Words4 values) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        stage(to + spread_at<T>(8 * c + i, r / 8) + r % 8, static_cast<uint16_t>(values[i / 2] >> (16 * (i % 2))));
    }
}

// Where a thread's `k`th chunk of a tile of `T` rows of `CHUNKS` chunks each lies, of blocks of `THREADS`: neighbouring
// lanes take neighbouring rows, whose stores by column then fill words beside each other.
template <int T, int THREADS>
struct ChunkOf {
    int row, chunk;
    HIP_DEVICE explicit ChunkOf(int k, unsigned thread = threadIdx.x) {
        if constexpr (THREADS % T == 0) {
            row = thread % T, chunk = thread / T % (THREADS / T) + k * (THREADS / T);
        } else {
            const int i = thread + k * THREADS;
            row = i % T, chunk = i / T;
        }
    }
};

// A tile's `sums` of 16 queries with 16 keys as `scores` of their two fragments.
HIP_DEVICE void as_scores(const Floats8& sums, float (*scores)[4]) { as_fragments(sums, scores[0], scores[1]); }

// A wave's weights of 16 queries over `T` keys, and a factor for each query, in shared memory at `at`: a lane writes them
// as fragments and reads WMMA's operand A, whole rows of 16.
template <int T>
struct WaveWeights {
    static constexpr int BYTES = 16 * T * sizeof(uint16_t) + 16 * sizeof(float);
    uint16_t* at;

    HIP_DEVICE float* factors() const { return reinterpret_cast<float*>(at + 16 * T); }

    // Puts the weights of the lane's queries g and g + 8 with keys 8n + 2t and the one after it.
    HIP_DEVICE void put(int n, const float (&weights)[4]) const {
        const unsigned lane = anew(threadIdx.x) % 32u;
        const int g = lane / 4, t = lane % 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            stage(at + spread_at<T>(g + 8 * i, n) + 2 * t, pack_halves(weights[2 * i], weights[2 * i + 1]));
        }
    }

    // Puts the factors of the lane's two queries.
    HIP_DEVICE void put_factors(const float (&of)[2]) const {
        const int lane = threadIdx.x % 32, g = lane / 4;
        if (lane % 4 == 0) {
            factors()[g] = of[0];
            factors()[g + 8] = of[1];
        }
    }

    // The lane's query with keys 16 * kk on, and the factors of the queries whose outputs it sums.
    HIP_DEVICE Halves16 operand(int kk) const {
        const int row = anew(row_given(threadIdx.x % 32));
        return staged_halves(at + spread_at<T>(row, 2 * kk), at + spread_at<T>(row, 2 * kk + 1));
    }
    HIP_DEVICE Floats8 own_factors() const { return of_rows(factors()); }
};

// The products whose operands are loaded together: two take more registers than a wave has beside 256 dims of outputs.
// TODO: time two in the engines with registers left, whose waves then wait less often for shared memory.
constexpr int SETTLED = 1;

// Adds the products of a wave's weights with the values that `stage_by_column` placed at `values` to its outputs `o`, of
// 16 columns each from `first` on.
template <int T, int TILES>
HIP_DEVICE void add_outputs(Floats8 (&o)[TILES], const WaveWeights<T>& weights, const uint16_t* values, int first) {
    const int column = first + anew(column_given(threadIdx.x % 32));
#pragma unroll
    for (int kk = 0; kk < T / 16; ++kk) {
        const Halves16 a = weights.operand(kk);
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
            const int d = column + 16 * j;
            const Halves16 b =
                staged_halves(values + spread_at<T>(d, 2 * kk), values + spread_at<T>(d, 2 * kk + 1));
            o[j] = wmma(a, b, o[j]);
            if (j % SETTLED == SETTLED - 1) {
                settle(o[j]);
            }
        }
    }
}
