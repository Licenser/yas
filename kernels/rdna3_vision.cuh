// Attention among patches by WMMA.

#pragma once

#include "rdna3_heads.cuh"
#include "vision.cuh"

// `attend_patches_block` with values by column and the weights in shared memory. A tile's values are asked for before its
// scores and placed after them, the next tile's keys before the outputs and placed after those.
template <WholeRows Arch, int D, int T>
__device__ __forceinline__ void attend_patches_block(const __half* prepared, float* out, int first, int patches,
                                                     int all, int heads, int width) {
    constexpr int CHUNKS = D / 8, STRIDE = CHUNKS % 8 == 0 ? D + 16 : D, THREADS = 32 * PATCH_WARPS;
    constexpr int COPIES = T * CHUNKS / THREADS;
    static_assert(D % 16 == 0 && STRIDE / 8 % 4 == 2 && T % 16 == 0 && T * CHUNKS % THREADS == 0);
    __shared__ __align__(16) uint16_t ks[T * STRIDE];
    __shared__ __align__(16) uint16_t vs[D * T];
    __shared__ __align__(16) uint16_t weighed[PATCH_WARPS][WaveWeights<T>::BYTES / 2];
    const int tid = threadIdx.x, warp = uniform(tid >> 5), lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const WaveWeights<T> weights{weighed[warp]};
    const auto rows_of_part = [&](int part) {
        return prepared + (static_cast<size_t>(part) * heads + blockIdx.y) * all * D;
    };
    const __half *queries = rows_of_part(0), *keys = rows_of_part(1), *values = rows_of_part(2);
    const int query = first + PATCH_QUERIES * blockIdx.x + 16 * warp, end = first + patches;
    Halves16 q[D / 16];
    {
        const int row = query + row_given(lane);
        const bool in = row < end;
        const __half* from = queries + static_cast<size_t>(in ? row : 0) * D;
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            const Halves16 slice = halves_of(load<Words4>(from + 16 * kk), load<Words4>(from + 16 * kk + 8));
            q[kk] = in ? slice : Halves16(0);
        }
    }
    // Asks for the tile of rows from `begin` of `from`, zeros past the last.
    Words4 coming[COPIES];
    const auto ask = [&](const __half* from, int begin) {
#pragma unroll
        for (int k = 0; k < COPIES; ++k) {
            const ChunkOf<T, THREADS> of(k);
            const bool in = begin + of.row < all;
            const Words4 chunk = load<Words4>(from + static_cast<size_t>(in ? begin + of.row : 0) * D + 8 * of.chunk);
            coming[k] = in ? chunk : Words4{0, 0, 0, 0};
        }
    };
    const auto place_keys = [&] {
        const unsigned thread = anew(tid);
#pragma unroll
        for (int k = 0; k < COPIES; ++k) {
            const ChunkOf<T, THREADS> of(k, thread);
            stage(ks + of.row * STRIDE + 8 * of.chunk, coming[k]);
        }
    };
    const auto place_values = [&] {
        const unsigned thread = anew(tid);
#pragma unroll
        for (int k = 0; k < COPIES; ++k) {
            const ChunkOf<T, THREADS> of(k, thread);
            stage_by_column<T>(vs, of.row, of.chunk, coming[k]);
        }
    };
    const float factor = rsqrtf(static_cast<float>(width)) * 1.4426950408889634f;
    Floats8 o[D / 16] = {};
    float most[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    ask(keys, 0);
    place_keys();
    ask(values, 0);
#pragma unroll 1
    for (int begin = 0; begin < all; begin += T) {
        __syncthreads();
        float s[T / 8][4];
#pragma unroll
        for (int n = 0; n < T / 16; ++n) {
            const uint16_t* key = ks + (16 * n + column_given(lane)) * STRIDE;
            Floats8 scores = 0.0f;
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                scores = wmma(q[kk], staged_halves(key + 16 * kk, key + 16 * kk + 8), scores);
                if (kk % SETTLED == SETTLED - 1) {
                    settle(scores);
                }
            }
            as_scores(scores, s + 2 * n);
        }
        place_values();
        const bool more = begin + T < all;
        if (more) {
            ask(keys, begin + T);
        }
        __syncthreads();
        float top[2] = {most[0], most[1]};
#pragma unroll
        for (int n = 0; n < T / 8; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool in = begin + 8 * n + 2 * tq + (e & 1) < all;
                s[n][e] = in ? s[n][e] * factor : -INFINITY;
                top[e >> 1] = fmaxf(top[e >> 1], s[n][e]);
            }
        }
        float fade[2], added[2] = {0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 1));
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 2));
            fade[i] = exp2f(most[i] - top[i]);
            most[i] = top[i];
        }
#pragma unroll
        for (int n = 0; n < T / 8; ++n) {
            float e[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                e[k] = exp2f(s[n][k] - most[k >> 1]);
                added[k >> 1] += e[k];
            }
            weights.put(n, e);
        }
        weights.put_factors(fade);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sum[i] = sum[i] * fade[i] + added[i];
        }
        const Floats8 fades = weights.own_factors();
#pragma unroll
        for (int j = 0; j < D / 16; ++j) {
            o[j] *= fades;
        }
        add_outputs(o, weights, vs, 0);
        // Every wave has scored the tile, so the next one's keys may take its place.
        if (more) {
            place_keys();
            ask(values, begin + T);
        }
    }
    float left[D / 8][4];
#pragma unroll
    for (int j = 0; j < D / 16; ++j) {
        as_scores(o[j], left + 2 * j);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
        const int row = query + g + 8 * i;
        if (row >= end) {
            continue;
        }
        const float inverse = 1.0f / sum[i];
        float* head = out + (static_cast<size_t>(row - first) * heads + blockIdx.y) * width;
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            const int d = 8 * j + 2 * tq;
            if (d < width) {
                *reinterpret_cast<float2*>(head + d) =
                    make_float2(left[j][2 * i] * inverse, left[j][2 * i + 1] * inverse);
            }
        }
    }
}
