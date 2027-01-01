// The lightning indexer's scores by WMMA.

#pragma once

#include "index.cuh"
#include "rdna3_tiles.cuh"

// The block of `index_tiles_block`, whose scores go to `exact`, or where NEAR of `index_tiles_near_block`, whose go to
// `near` with the bounds of what f16 leaves out: a wave holds 16 keys, its lanes one each, as operands of the products
// with 32 tokens' heads, which take turns in shared memory.
template <bool NEAR>
HIP_DEVICE void index_by_keys(float* exact, float2* longest, uint16_t* near, int stride, const float* queries,
                              const float* weights, const float* keys, int key_count, int tokens, int heads, float scale,
                              int first_token, int first_key) {
    constexpr int D = NEAR_DIMS, P = D + 8, SLICES = D / 16, TILES = NEAR_TOKENS / 16;
    constexpr int EACH = 256 / NEAR_TOKENS, LOADS = D / 4 / EACH;
    __shared__ __align__(16) uint16_t qs[2][NEAR_TOKENS * P];
    __shared__ __align__(16) float ws[2][NEAR_TOKENS], off_by[2][NEAR_TOKENS];
    __shared__ float2 of_waves[8];
    const int tid = threadIdx.x, warp = uniform(tid >> 5), lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int wave_key = first_key + 16 * warp;
    Halves16 b[SLICES];
    float length = 0.0f, rest = 0.0f;
    {
        const int key = wave_key + column_given(lane);
        const bool in = key < key_count;
        const float* own = keys + static_cast<size_t>(in ? key : 0) * D;
        Floats8 v[2 * SLICES];
#pragma unroll
        for (int i = 0; i < 2 * SLICES; ++i) {
            v[i].lo = load<Floats4>(own + 8 * i), v[i].hi = load<Floats4>(own + 8 * i + 4);
        }
#pragma unroll
        for (int i = 0; i < 2 * SLICES; ++i) {
            v[i] = in ? v[i] : Floats8(0.0f);
            if constexpr (NEAR) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float left = left_by_half(v[i][e]);
                    length += v[i][e] * v[i][e];
                    rest += left * left;
                }
            }
        }
#pragma unroll
        for (int s = 0; s < SLICES; ++s) {
            b[s] = rounded_halves(v[2 * s], v[2 * s + 1]);
        }
    }
    if constexpr (NEAR) {
        length = warp_max(length), rest = warp_max(rest);
        if (lane == 0) {
            of_waves[warp] = make_float2(sqrtf(length + LEAST_SQUARES), sqrtf(rest + LEAST_LEFT));
        }
        __syncthreads();
        length = rest = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            length = fmaxf(length, of_waves[w].x);
            rest = fmaxf(rest, of_waves[w].y);
        }
        if (tid == 0 && min(tokens, first_token + NEAR_TOKENS) == tokens) {
            longest[blockIdx.y] = make_float2(length, rest);
        }
    }
    // A thread's share of a head's queries and its token's weight, a head ahead.
    const int row = tid / EACH, part = tid % EACH, token = first_token + row;
    Floats4 qv[LOADS];
    float wv = 0.0f;
    const auto fetch = [&](int h) {
        const bool in = token < tokens;
        const size_t head = static_cast<size_t>(in ? token : 0) * heads + h;
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const Floats4 four = load<Floats4>(queries + head * D + 4 * (part + EACH * i));
            qv[i] = in ? four : Floats4(0.0f);
        }
        wv = in ? weights[head] * scale : 0.0f;
    };
    // Puts the head into `side`, where NEAR with how far its products with the block's keys may lie from those in f32.
    const auto place = [&](int side) {
        float squares = 0.0f, rests = 0.0f;
#pragma unroll
        for (int i = 0; i < LOADS; ++i) {
            const Floats4 a = qv[i];
            stage(qs[side] + row * P + 4 * (part + EACH * i), Words2{pack_halves(a.x, a.y), pack_halves(a.z, a.w)});
            if constexpr (NEAR) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float left = left_by_half(a[e]);
                    squares += a[e] * a[e];
                    rests += left * left;
                }
            }
        }
        if constexpr (NEAR) {
#pragma unroll
            for (int o = 1; o < EACH; o *= 2) {
                squares += __shfl_xor_sync(0xffffffffu, squares, o);
                rests += __shfl_xor_sync(0xffffffffu, rests, o);
            }
        }
        if (part == 0) {
            ws[side][row] = wv;
            if constexpr (NEAR) {
                const float own = sqrtf(squares + LEAST_SQUARES), left = sqrtf(rests + LEAST_LEFT);
                off_by[side][row] = halves_apart(own, left, length, rest, rounds_apart(D));
            }
        }
    };
    fetch(0);
    place(0);
    __syncthreads();
    // The scores, and for each a one where one of its products may be above zero in f32.
    Floats8 sums[TILES] = {}, may[TILES] = {};
#pragma unroll 1
    for (int h = 0; h < heads; ++h) {
        const int side = h & 1;
        if (h + 1 < heads) {
            fetch(h + 1);
        }
#pragma unroll
        for (int mt = 0; mt < TILES; ++mt) {
            const uint16_t* query = qs[side] + (16 * mt + row_given(lane)) * P;
            Floats8 products = 0.0f;
#pragma unroll
            for (int s = 0; s < SLICES; ++s) {
                products = wmma(staged_halves(query + 16 * s, query + 16 * s + 8), b[s], products);
            }
            if constexpr (NEAR) {
                const Floats8 off = of_rows(off_by[side] + 16 * mt);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    may[mt][e] = products[e] < -off[e] ? may[mt][e] : 1.0f;
                }
            }
            const Floats8 above = __builtin_elementwise_max(products, Floats8(0.0f));
            sums[mt] = __builtin_elementwise_fma(above, of_rows(ws[side] + 16 * mt), sums[mt]);
        }
        if (h + 1 < heads) {
            place(1 - side);
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < TILES; ++mt) {
        float of[2][4], sure[2][4];
        as_fragments(sums[mt], of[0], of[1]);
        if constexpr (NEAR) {
            as_fragments(may[mt], sure[0], sure[1]);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int t = first_token + 16 * mt + g + 8 * r;
            if (t >= tokens) {
                continue;
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int key = wave_key + 8 * nt + 2 * tq;
                const size_t at = static_cast<size_t>(t) * stride + key;
                if constexpr (NEAR) {
                    const auto bits = [&](int e) {
                        const uint16_t sum = f2h(of[nt][2 * r + e]);
                        return sure[nt][2 * r + e] == 0.0f ? SURE_ZERO : sum == SURE_ZERO ? uint16_t(0) : sum;
                    };
                    if (key < key_count) {
                        *reinterpret_cast<ushort2*>(near + at) = make_ushort2(bits(0), bits(1));
                    }
                } else {
                    if (key < key_count) {
                        exact[at] = of[nt][2 * r];
                    }
                    if (key + 1 < key_count) {
                        exact[at + 1] = of[nt][2 * r + 1];
                    }
                }
            }
        }
    }
}

template <WholeRows Arch>
__device__ __forceinline__ void index_tiles_block(float* scores, int stride, const float* queries,
                                                  const float* weights, const float* keys, int key_count, int tokens,
                                                  int heads, float scale, int start, int ratio) {
    const int first_token = blockIdx.x * NEAR_TOKENS, first_key = blockIdx.y * NEAR_KEYS;
    const int last_token = min(tokens, first_token + NEAR_TOKENS) - 1;
    if (first_key < seen(start + last_token, ratio, key_count)) {
        index_by_keys<false>(scores, nullptr, nullptr, stride, queries, weights, keys, key_count, tokens, heads, scale,
                             first_token, first_key);
    }
}

template <WholeRows Arch>
__device__ __forceinline__ void index_tiles_near_block(float2* longest, uint16_t* scores, int stride,
                                                       const float* queries, const float* weights, const float* keys,
                                                       int key_count, int tokens, int heads, float scale, int start,
                                                       int ratio, int k) {
    const int first_token = blockIdx.x * NEAR_TOKENS, first_key = blockIdx.y * NEAR_KEYS;
    const int last_token = min(tokens, first_token + NEAR_TOKENS) - 1, most = seen(start + last_token, ratio, key_count);
    // A token that sees at most `k` keys picks them all, unscored.
    if (first_key < most && most > k) {
        index_by_keys<true>(nullptr, longest, scores, stride, queries, weights, keys, key_count, tokens, heads, scale,
                            first_token, first_key);
    }
}

// `index_tiles_few_block`: a wave's 16 keys are the rows of the products and a token's heads the columns.
template <WholeRows Arch>
__device__ __forceinline__ void index_tiles_few_block(float* scores, int stride, const float* queries,
                                                      const float* weights, const float* keys, int key_count,
                                                      int tokens, int heads, float scale, int start, int ratio,
                                                      int run) {
    constexpr int D = 128, P = D + 8, HEADS = 32, KEYS = 32, THREADS = 64, SLICES = D / 16;
    constexpr int QUERY_LOADS = HEADS * D / 4 / THREADS;
    __shared__ __align__(16) uint16_t qs[2][HEADS * P];
    __shared__ float ws[2][HEADS], dots[KEYS][HEADS + 1];
    const int first_token = blockIdx.x * run, end = min(tokens, first_token + run), first_key = blockIdx.y * KEYS;
    if (first_key >= seen(start + end - 1, ratio, key_count)) {
        return;
    }
    const int tid = threadIdx.x, warp = uniform(tid >> 5), lane = tid & 31;
    Halves16 a[SLICES];
    {
        const int key = first_key + 16 * warp + row_given(lane);
        const bool in = key < key_count;
        const float* own = keys + static_cast<size_t>(in ? key : 0) * D;
#pragma unroll
        for (int s = 0; s < SLICES; ++s) {
            Floats8 low, high;
            low.lo = load<Floats4>(own + 16 * s), low.hi = load<Floats4>(own + 16 * s + 4);
            high.lo = load<Floats4>(own + 16 * s + 8), high.hi = load<Floats4>(own + 16 * s + 12);
            a[s] = in ? rounded_halves(low, high) : Halves16(0);
        }
    }
    Floats4 qv[QUERY_LOADS];
    float wv = 0.0f;
    const auto fetch = [&](int t) {
        const float* from = queries + static_cast<size_t>(t) * heads * D;
#pragma unroll
        for (int i = 0; i < QUERY_LOADS; ++i) {
            const int at = tid + i * THREADS;
            const bool in = at < heads * D / 4;
            const Floats4 four = load<Floats4>(from + 4 * (in ? at : 0));
            qv[i] = in ? four : Floats4(0.0f);
        }
        wv = tid < heads ? weights[static_cast<size_t>(t) * heads + tid] * scale : 0.0f;
    };
    const auto place = [&](int side) {
#pragma unroll
        for (int i = 0; i < QUERY_LOADS; ++i) {
            const int at = tid + i * THREADS;
            stage(qs[side] + at / 32 * P + at % 32 * 4,
                  Words2{pack_halves(qv[i].x, qv[i].y), pack_halves(qv[i].z, qv[i].w)});
        }
        if (tid < HEADS) {
            ws[side][tid] = wv;
        }
    };
    fetch(first_token);
    place(0);
    __syncthreads();
#pragma unroll 1
    for (int t = first_token; t < end; ++t) {
        const int side = (t - first_token) & 1;
        if (t + 1 < end) {
            fetch(t + 1);
        }
#pragma unroll
        for (int j = 0; j < HEADS / 16; ++j) {
            const int head = 16 * j + column_given(lane);
            const uint16_t* query = qs[side] + head * P;
            Floats8 products = 0.0f;
#pragma unroll
            for (int s = 0; s < SLICES; ++s) {
                products = wmma(a[s], staged_halves(query + 16 * s, query + 16 * s + 8), products);
            }
            // Lanes 16 apart have different rows of the same column.
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                dots[16 * warp + tile_row(lane / 16, e)][head] = products[e];
            }
        }
        __syncthreads();
        if (t + 1 < end) {
            place(1 - side);
        }
        if (tid < KEYS && first_key + tid < key_count) {
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                sum = h < heads ? fmaf(fmaxf(dots[tid][h], 0.0f), ws[side][h], sum) : sum;
            }
            scores[static_cast<size_t>(t) * stride + first_key + tid] = sum;
        }
        __syncthreads();
    }
}
