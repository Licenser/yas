// Reads of a few tokens' streams by columns, by `v_dot4`: 8 tokens would leave half of WMMA's columns unused.

#pragma once

#include "columns.cuh"
#include "rdna3_tiles.cuh"

// `add_pair`: a lane multiplies its levels of both rows with every token's, and the four lanes of the rows add up each
// two tokens' in one of them.
template <WholeRows Arch, int COLS, typename Row>
__device__ __forceinline__ void add_pair(const Row (&rows)[2], int p, const TokenRows<COLS>& x, float (&sums)[2][2]) {
    static_assert(PERSIST_TOKENS == 8, "two tokens a lane");
    const int t = threadIdx.x % 4;
    uint32_t q[2][2][2];
    float d[2][2][Row::SPLITS], m[2][2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        rows[e].unpack(p, t, q[e], d[e], m[e]);
    }
    // Adds up two lanes' `N` sums, the first half of them in the lower lane and the others in the upper one.
    const auto halve = [&]<int N>(int (&from)[N], int (&to)[N / 2], int apart) {
        const bool upper = t & apart;
#pragma unroll
        for (int k = 0; k < N / 2; ++k) {
            const int got = __shfl_xor_sync(0xffffffffu, upper ? from[k] : from[N / 2 + k], apart);
            to[k] = (upper ? from[N / 2 + k] : from[k]) + got;
        }
    };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int group = 2 * p + h;
        int dots[2][PERSIST_TOKENS];
#pragma unroll
        for (int k = 0; k < PERSIST_TOKENS; ++k) {
            const Words2 levels = load_staged<Words2>(x[k] + 32 * group + 8 * t);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                dots[e][k] = __dp4a(static_cast<int>(q[e][h][0]), static_cast<int>(levels[0]), 0);
                dots[e][k] = __dp4a(static_cast<int>(q[e][h][1]), static_cast<int>(levels[1]), dots[e][k]);
            }
        }
        const float* scales[2] = {reinterpret_cast<const float*>(x[2 * t] + COLS) + group,
                                  reinterpret_cast<const float*>(x[2 * t + 1] + COLS) + group};
        const float xs[2] = {*scales[0], *scales[1]};
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
            for (int s = 0; s < Row::SPLITS; ++s) {
                int eight[PERSIST_TOKENS], four[4], two[2];
#pragma unroll
                for (int k = 0; k < PERSIST_TOKENS; ++k) {
                    eight[k] = Row::SPLITS == 1 || t / 2 == s ? dots[e][k] : 0;
                }
                halve(eight, four, 2);
                halve(four, two, 1);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    sums[e][i] = fmaf(static_cast<float>(two[i]) * xs[i], d[e][h][s], sums[e][i]);
                }
            }
            if constexpr (Row::MINIMUMS) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    sums[e][i] = fmaf(-scales[i][COLS / 32], m[e][h], sums[e][i]);
                }
            }
        }
    }
}
