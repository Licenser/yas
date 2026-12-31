// The lightning indexer's kernels that any model runs: the scores of queries against the index keys they see,
// and each token's best keys. The kernels every architecture runs, and the templates of those on the tensor cores,
// which each architecture's file instantiates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "architecture.cuh"
#include "halves.cuh"
#include "reduce.cuh"
#include "select.cuh"
#include "sizes.cuh"

// Tokens and keys a block of index_scores takes, the heads it takes at a time, and the columns of its tiles.
constexpr int SCORE_TOKENS = SIZED<32, 32, 16>, SCORE_KEYS = SIZED<128, 64>, SCORE_HEADS = 4, SCORE_DEPTH = 32;

// The score of each of `tokens` queries, the first at `start`, against each index key it sees: over its
// `heads` heads, the head's product with the key, below zero taken as zero, times the head's weight times
// `scale`. Block (SCORE_KEYS keys, SCORE_TOKENS tokens) of 16 x 16 threads, a thread 2 tokens' heads by 8 keys, the next
// columns copied while it multiplies; heads are whole blocks of SCORE_DEPTH values.
template <Architecture Arch>
__device__ __forceinline__ void index_scores_block(float* scores, int stride, const float* queries,
                                                   const float* weights, const float* keys, int key_count, int tokens,
                                                   int heads, int head_dim, float scale, int start, int ratio) {
    constexpr int SIDE = 16, THREADS = SIDE * SIDE, T = SCORE_TOKENS / SIDE, K = SCORE_KEYS / SIDE, H = SCORE_HEADS;
    constexpr int CHUNKS = SCORE_DEPTH / 4;
    constexpr int QUERY_TILE = SCORE_TOKENS * H * SCORE_DEPTH, KEY_TILE = SCORE_KEYS * SCORE_DEPTH;
    extern __shared__ __align__(16) float score_tiles[];  // two tiles of the queries' columns, two of the keys'
    const int first_token = blockIdx.y * SCORE_TOKENS, first_key = blockIdx.x * SCORE_KEYS;
    const int last_token = min(tokens, first_token + SCORE_TOKENS) - 1;
    if (first_key >= seen(start + last_token, ratio, key_count)) {
        return;
    }
    const int tid = threadIdx.x, across = tid % SIDE, down = tid / SIDE;
    const auto query_tile = [&](int half) { return score_tiles + half * QUERY_TILE; };
    const auto key_tile = [&](int half) { return score_tiles + 2 * QUERY_TILE + half * KEY_TILE; };
    // Where a tile holds the four columns from 4 c of a row, so that 8 rows' lie in banks of their own.
    const auto place = [](int row, int c) { return row * SCORE_DEPTH + 4 * (c ^ (row & 7)); };
    // Starts to copy the columns from `depth` of the heads from `head` and of the keys, zeros past the last of each.
    const auto load = [&](int half, int head, int depth) {
#pragma unroll
        for (int i = tid; i < QUERY_TILE / 4; i += THREADS) {
            const int row = i / CHUNKS, c = i % CHUNKS, token = first_token + row / H, h = head + row % H;
            const bool in = token < tokens && h < heads;
            const size_t nth = in ? static_cast<size_t>(token) * heads + h : 0;
            Arch::copy_16(query_tile(half) + place(row, c), queries + nth * head_dim + depth + 4 * c, in ? 16 : 0);
        }
#pragma unroll
        for (int i = tid; i < KEY_TILE / 4; i += THREADS) {
            const int row = i / CHUNKS, c = i % CHUNKS, key = first_key + row;
            const bool in = key < key_count;
            const size_t nth = in ? key : 0;
            Arch::copy_16(key_tile(half) + place(row, c), keys + nth * head_dim + depth + 4 * c, in ? 16 : 0);
        }
        Arch::copies_grouped();
    };
    const auto four = [](const float* at, float (&to)[4]) {
        const float4 v = *reinterpret_cast<const float4*>(at);
        to[0] = v.x;
        to[1] = v.y;
        to[2] = v.z;
        to[3] = v.w;
    };
    float sums[T][K] = {};
    load(0, 0, 0);
    int half = 0;
#pragma unroll 1
    for (int head = 0; head < heads; head += H) {
        float products[T][H][K] = {};
#pragma unroll 1
        for (int depth = 0; depth < head_dim; depth += SCORE_DEPTH) {
            const bool ends = depth + SCORE_DEPTH >= head_dim;
            if (!ends || head + H < heads) {
                load(half ^ 1, ends ? head + H : head, ends ? 0 : depth + SCORE_DEPTH);
                Arch::template copies_pending<1>();
            } else {
                Arch::copies_landed();
            }
            __syncthreads();
            const float *query = query_tile(half), *key = key_tile(half);
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                float a[T][H][4], b[K][4];
#pragma unroll
                for (int t = 0; t < T; ++t) {
#pragma unroll
                    for (int h = 0; h < H; ++h) {
                        four(query + place((down + SIDE * t) * H + h, c), a[t][h]);
                    }
                }
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    four(key + place(across + SIDE * k, c), b[k]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int t = 0; t < T; ++t) {
#pragma unroll
                        for (int h = 0; h < H; ++h) {
#pragma unroll
                            for (int k = 0; k < K; ++k) {
                                products[t][h][k] = fmaf(a[t][h][i], b[k][i], products[t][h][k]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            half ^= 1;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int token = first_token + down + SIDE * t;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                if (token < tokens && head + h < heads) {
                    const float weight = weights[static_cast<size_t>(token) * heads + head + h] * scale;
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        sums[t][k] = fmaf(fmaxf(products[t][h][k], 0.0f), weight, sums[t][k]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int token = first_token + down + SIDE * t;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int key = first_key + across + SIDE * k;
            if (token < tokens && key < key_count) {
                scores[static_cast<size_t>(token) * stride + key] = sums[t][k];
            }
        }
    }
}

#define INDEX_SCORES(Arch)                                                                                       \
    extern "C" __global__ void __launch_bounds__(256, 1)                                                         \
        index_scores(float* scores, int stride, const float* queries, const float* weights, const float* keys,   \
                     int key_count, int tokens, int heads, int head_dim, float scale, int start, int ratio) {    \
        index_scores_block<Arch>(scores, stride, queries, weights, keys, key_count, tokens, heads, head_dim,     \
                                 scale, start, ratio);                                                           \
    }

// Block (keys, token), a thread a key: index_scores for passes of few tokens, each score summed in the order
// index_scores sums it, so that a token scores alike in either; the token's heads lie in shared memory, and a key's
// row is read once for every four heads, 16 bytes at a time.
extern "C" __global__ void __launch_bounds__(64)
    index_scores_few(float* scores, int stride, const float* queries, const float* weights, const float* keys,
                     int key_count, int heads, int head_dim, float scale, int start, int ratio) {
    constexpr int GROUP = 4;
    extern __shared__ __align__(16) float query[];
    const int token = blockIdx.y, first_key = blockIdx.x * blockDim.x, key = first_key + threadIdx.x;
    if (first_key >= seen(start + token, ratio, key_count)) {
        return;
    }
    for (int i = threadIdx.x; i < heads * head_dim; i += blockDim.x) {
        query[i] = queries[static_cast<size_t>(token) * heads * head_dim + i];
    }
    __syncthreads();
    if (key >= key_count) {
        return;
    }
    const float4* row = reinterpret_cast<const float4*>(keys + static_cast<size_t>(key) * head_dim);
    float sum = 0.0f;
    for (int first = 0; first < heads; first += GROUP) {
        const int group = min(GROUP, heads - first);
        float products[GROUP] = {};
#pragma unroll 8
        for (int c = 0; c < head_dim / 4; ++c) {
            const float4 k = __ldg(row + c);
#pragma unroll
            for (int h = 0; h < GROUP; ++h) {
                if (h < group) {
                    const float4 q = *reinterpret_cast<const float4*>(query + (first + h) * head_dim + 4 * c);
                    products[h] = fmaf(q.x, k.x, products[h]);
                    products[h] = fmaf(q.y, k.y, products[h]);
                    products[h] = fmaf(q.z, k.z, products[h]);
                    products[h] = fmaf(q.w, k.w, products[h]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < GROUP; ++h) {
            if (h < group) {
                const float weight = weights[static_cast<size_t>(token) * heads + first + h] * scale;
                sum = fmaf(fmaxf(products[h], 0.0f), weight, sum);
            }
        }
    }
    scores[static_cast<size_t>(token) * stride + key] = sum;
}

// index_scores on the tensor cores for heads 128 wide, f16 in, f32 sums, of queries and keys that f16 holds. Block (32 tokens,
// 128 keys) of 8 warps, a warp 16 keys held as mma operands, the heads in turn through shared memory; neighbouring blocks
// read the same keys.
template <Architecture Arch>
__device__ __forceinline__ void index_tiles_block(float* scores, int stride, const float* queries,
                                                  const float* weights, const float* keys, int key_count, int tokens,
                                                  int heads, float scale, int start, int ratio) {
    constexpr int D = 128, P = D + 8, TOKENS = 32, KEYS = 128, KEYS_8 = KEYS / 64;
    __shared__ __align__(16) uint16_t qs[2][TOKENS * P];
    const int first_token = blockIdx.x * TOKENS, first_key = blockIdx.y * KEYS;
    const int last_token = min(tokens, first_token + TOKENS) - 1;
    if (first_key >= seen(start + last_token, ratio, key_count)) {
        return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int r8 = (lane & 7) + 8 * ((lane >> 3) & 1), c8 = 8 * (lane >> 4);
    // The warp's keys: columns of 8 keys by 8 steps of 16 dims.
    uint32_t kb[KEYS_8][8][2];
#pragma unroll
    for (int nt = 0; nt < KEYS_8; nt++) {
        const int key = first_key + 8 * (KEYS_8 * warp + nt) + g;
        const bool in = key < key_count;
        const float* row = keys + static_cast<size_t>(in ? key : 0) * D + 2 * tq;
#pragma unroll
        for (int s = 0; s < 8; s++) {
            const float2 lo = in ? *reinterpret_cast<const float2*>(row + 16 * s) : make_float2(0.f, 0.f);
            const float2 hi = in ? *reinterpret_cast<const float2*>(row + 16 * s + 8) : make_float2(0.f, 0.f);
            kb[nt][s][0] = pack_halves(lo.x, lo.y);
            kb[nt][s][1] = pack_halves(hi.x, hi.y);
        }
    }
    // A thread's share of a head's queries, and the weights of the lane's 4 tokens, a head ahead.
    const int row = tid >> 3, token = first_token + row;
    float4 qv[4];
    float wv[4];
    const auto fetch = [&](int h) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float* at = queries + (static_cast<size_t>(token) * heads + h) * D + 4 * ((tid & 7) + 8 * i);
            qv[i] = token < tokens ? *reinterpret_cast<const float4*>(at) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int t = first_token + 8 * i + g;
            wv[i] = t < tokens ? weights[static_cast<size_t>(t) * heads + h] * scale : 0.f;
        }
    };
    const auto stage = [&](uint16_t* to) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 a = qv[i];
            *reinterpret_cast<ushort4*>(to + row * P + 4 * ((tid & 7) + 8 * i)) =
                make_ushort4(f2h(a.x), f2h(a.y), f2h(a.z), f2h(a.w));
        }
    };
    fetch(0);
    stage(qs[0]);
    __syncthreads();
    float sums[2][KEYS_8][4] = {};
#pragma unroll 1
    for (int h = 0; h < heads; h++) {
        const float w[4] = {wv[0], wv[1], wv[2], wv[3]};
        if (h + 1 < heads) {
            fetch(h + 1);
        }
        const uint16_t* q = qs[h & 1];
        float c[2][KEYS_8][4] = {};
#pragma unroll
        for (int s = 0; s < 8; s++) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                Arch::ldmatrix_x4(a[mt], q + (16 * mt + r8) * P + 16 * s + c8);
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
#pragma unroll
                for (int nt = 0; nt < KEYS_8; nt++) {
                    Arch::mma_f16(c[mt][nt], a[mt], kb[nt][s][0], kb[nt][s][1]);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
#pragma unroll
            for (int nt = 0; nt < KEYS_8; nt++) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    sums[mt][nt][e] += fmaxf(c[mt][nt][e], 0.0f) * w[2 * mt + (e >> 1)];
                }
            }
        }
        if (h + 1 < heads) {
            stage(qs[(h + 1) & 1]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int t = first_token + 16 * mt + g + 8 * r;
            if (t >= tokens) {
                continue;
            }
#pragma unroll
            for (int nt = 0; nt < KEYS_8; nt++) {
                const int key = first_key + 8 * (KEYS_8 * warp + nt) + 2 * tq;
                float* out = scores + static_cast<size_t>(t) * stride + key;
                if (key < key_count) {
                    out[0] = sums[mt][nt][2 * r];
                }
                if (key + 1 < key_count) {
                    out[1] = sums[mt][nt][2 * r + 1];
                }
            }
        }
    }
}

// index_tiles_block for passes of few tokens, its scores bit for bit. Block (`run` tokens, 32 keys) of 2 warps, a
// warp 16 keys held as mma operands, the tokens in turn: a token's heads, at most 32, are the mma's columns.
template <Architecture Arch>
__device__ __forceinline__ void index_tiles_few_block(float* scores, int stride, const float* queries,
                                                      const float* weights, const float* keys, int key_count,
                                                      int tokens, int heads, float scale, int start, int ratio,
                                                      int run) {
    constexpr int D = 128, P = D + 8, HEADS = 32, KEYS = 32, THREADS = 64;
    // Floats of a head's row a thread of the 64 takes, and of a key's, whose row two threads share.
    constexpr int QUERY_LOADS = HEADS * D / 4 / THREADS, KEY_LOADS = D / 4 / 2;
    __shared__ __align__(16) uint16_t ks[KEYS][P], qs[2][HEADS][P];
    __shared__ float ws[2][HEADS], dots[KEYS][HEADS + 1];
    const int first_token = blockIdx.x * run, end = min(tokens, first_token + run), first_key = blockIdx.y * KEYS;
    if (first_key >= seen(start + end - 1, ratio, key_count)) {
        return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int key = first_key + (tid >> 1), part = tid & 1;
    const bool in = key < key_count;
    float4 kv[KEY_LOADS], qv[QUERY_LOADS];
    float wv = 0.0f;
    const auto fetch = [&](int t) {
        const float4* from = reinterpret_cast<const float4*>(queries + static_cast<size_t>(t) * heads * D);
#pragma unroll
        for (int i = 0; i < QUERY_LOADS; i++) {
            const int at = tid + i * THREADS;
            qv[i] = at < heads * D / 4 ? from[at] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        wv = tid < heads ? weights[static_cast<size_t>(t) * heads + tid] * scale : 0.f;
    };
    const auto halved = [](float4 v) { return make_ushort4(f2h(v.x), f2h(v.y), f2h(v.z), f2h(v.w)); };
    const auto stage = [&](int side) {
#pragma unroll
        for (int i = 0; i < QUERY_LOADS; i++) {
            const int at = tid + i * THREADS;
            *reinterpret_cast<ushort4*>(&qs[side][at / 32][at % 32 * 4]) = halved(qv[i]);
        }
        if (tid < HEADS) {
            ws[side][tid] = wv;
        }
    };
    const float* from_key = keys + static_cast<size_t>(in ? key : 0) * D;
    const float4* row = reinterpret_cast<const float4*>(from_key) + part * KEY_LOADS;
#pragma unroll
    for (int i = 0; i < KEY_LOADS; i++) {
        kv[i] = in ? row[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    fetch(first_token);
#pragma unroll
    for (int i = 0; i < KEY_LOADS; i++) {
        *reinterpret_cast<ushort4*>(&ks[tid >> 1][4 * (part * KEY_LOADS + i)]) = halved(kv[i]);
    }
    stage(0);
    __syncthreads();
    uint32_t a[D / 16][4];
#pragma unroll
    for (int s = 0; s < D / 16; s++) {
        Arch::ldmatrix_x4(a[s], &ks[16 * warp + (lane & 15)][16 * s + 8 * (lane >> 4)]);
    }
#pragma unroll 1
    for (int t = first_token; t < end; t++) {
        const int side = (t - first_token) & 1;
        if (t + 1 < end) {
            fetch(t + 1);
        }
        float c[HEADS / 8][4] = {};
#pragma unroll
        for (int s = 0; s < D / 16; s += 2) {
            // A lane's pairs of dimensions of both steps, from the 8 heads of each product.
            uint32_t b[HEADS / 8][4];
#pragma unroll
            for (int h = 0; h < HEADS / 8; h++) {
                Arch::ldmatrix_x4(b[h], &qs[side][8 * h + (lane & 7)][16 * s + 8 * (lane >> 3)]);
            }
#pragma unroll
            for (int h = 0; h < HEADS / 8; h++) {
                Arch::mma_f16(c[h], a[s], b[h][0], b[h][1]);
                Arch::mma_f16(c[h], a[s + 1], b[h][2], b[h][3]);
            }
        }
#pragma unroll
        for (int h = 0; h < HEADS / 8; h++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                dots[16 * warp + g + 8 * (e >> 1)][8 * h + 2 * tq + (e & 1)] = c[h][e];
            }
        }
        __syncthreads();
        if (t + 1 < end) {
            stage(1 - side);
        }
        if (tid < KEYS && first_key + tid < key_count) {
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < HEADS; h++) {
                sum = h < heads ? fmaf(fmaxf(dots[tid][h], 0.0f), ws[side][h], sum) : sum;
            }
            scores[static_cast<size_t>(t) * stride + first_key + tid] = sum;
        }
        __syncthreads();
    }
}

// Tokens and keys a block of index_tiles_near takes, and the width of its keys.
constexpr int NEAR_TOKENS = 32, NEAR_KEYS = 128, NEAR_DIMS = 128;
// Equal parts of the range of a token's scores in which index_pick_near finds the last picked, and the bits of a score in
// f32 it searches at a time.
constexpr int NEAR_PARTS = 3072, NEAR_BITS = 9;
// The f16 of a score that is zero in f32 too, and the largest f16.
constexpr uint16_t SURE_ZERO = 0x8000;
constexpr float HALF_MOST = 65504.0f;
// Added to the squares of a head or key, as each value counts as at least 2^-14, f16's least exponent, where it is cut.
constexpr float LEAST_SQUARES = 0x1p-20f;
// Added to the squares of what f16 leaves of one, which f32 may lose.
constexpr float LEAST_LEFT = 0x1p-126f;

// What rounding `x` to f16 leaves of it.
__device__ __forceinline__ float left_by_half(float x) { return x - __half2float(__float2half_rn(x)); }

// How far a product of `terms` roundings in f32 and one on the tensor cores may lie apart, for factors of length one: 2^-24 for
// each of the first and 2^-23 for each of the NEAR_DIMS values the latter cut at the largest's last bit, a quarter to spare.
__device__ __forceinline__ float rounds_apart(int terms) { return (terms + NEAR_DIMS) * 0x1p-23f; }

// How far a product in f32 and that of its factors in f16 may lie apart, by the factors' lengths, those of what f16 leaves
// of them and the `rounding` for factors of length one.
__device__ __forceinline__ float halves_apart(float a, float a_left, float b, float b_left, float rounding) {
    return 1.01f * (a * b_left + a_left * (b + b_left) + rounding * a * b);
}

// Tokens' index scores in f16, for index_pick_near: over a token's `heads` heads, the head's product with the key in f16,
// below zero taken as zero, times the head's weight times `scale`; SURE_ZERO where each product is below zero in f32 too.
// Block (NEAR_TOKENS tokens, NEAR_KEYS keys), 256 threads, a warp 16 keys, so that neighbouring blocks read the same keys.
// The last tokens' blocks give `longest` the length of their longest key and that of the most f16 leaves of one.
template <Architecture Arch>
__device__ __forceinline__ void index_tiles_near_block(float2* longest, uint16_t* scores, int stride,
                                                       const float* queries, const float* weights, const float* keys,
                                                       int key_count, int tokens, int heads, float scale, int start,
                                                       int ratio, int k) {
    constexpr int D = NEAR_DIMS, P = D + 8, KEYS_8 = NEAR_KEYS / 64, TOKENS_16 = NEAR_TOKENS / 16;
    constexpr int ROW_THREADS = 256 / NEAR_TOKENS, LOADS = D / 4 / ROW_THREADS;
    __shared__ __align__(16) uint16_t qs[2][NEAR_TOKENS * P];
    __shared__ float2 of_warps[8];
    __shared__ float off_by[2][NEAR_TOKENS];
    const int first_token = blockIdx.x * NEAR_TOKENS, first_key = blockIdx.y * NEAR_KEYS;
    const int last_token = min(tokens, first_token + NEAR_TOKENS) - 1, most = seen(start + last_token, ratio, key_count);
    // A token that sees at most `k` keys picks them all, unscored.
    if (first_key >= most || most <= k) {
        return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int r8 = lane & 15, c8 = 8 * (lane >> 4);
    uint32_t kb[KEYS_8][8][2];
    float length = 0.0f, rest = 0.0f;
#pragma unroll
    for (int nt = 0; nt < KEYS_8; nt++) {
        const int key = first_key + 8 * (KEYS_8 * warp + nt) + g;
        const bool in = key < key_count;
        const float2* row = reinterpret_cast<const float2*>(keys + static_cast<size_t>(in ? key : 0) * D) + tq;
        float2 v[16];
#pragma unroll
        for (int s = 0; s < 16; s++) {
            v[s] = in ? row[4 * s] : make_float2(0.f, 0.f);
        }
        float squares = 0.0f, rests = 0.0f;
#pragma unroll
        for (int s = 0; s < 16; s++) {
            kb[nt][s / 2][s % 2] = pack_halves(v[s].x, v[s].y);
            const float a = left_by_half(v[s].x), b = left_by_half(v[s].y);
            squares += v[s].x * v[s].x + v[s].y * v[s].y;
            rests += a * a + b * b;
        }
#pragma unroll
        for (int o = 1; o < 4; o *= 2) {
            squares += __shfl_xor_sync(0xffffffffu, squares, o);
            rests += __shfl_xor_sync(0xffffffffu, rests, o);
        }
        length = fmaxf(length, squares);
        rest = fmaxf(rest, rests);
    }
#pragma unroll
    for (int o = 4; o < 32; o *= 2) {
        length = fmaxf(length, __shfl_xor_sync(0xffffffffu, length, o));
        rest = fmaxf(rest, __shfl_xor_sync(0xffffffffu, rest, o));
    }
    if (lane == 0) {
        of_warps[warp] = make_float2(sqrtf(length + LEAST_SQUARES), sqrtf(rest + LEAST_LEFT));
    }
    __syncthreads();
    length = rest = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        length = fmaxf(length, of_warps[w].x);
        rest = fmaxf(rest, of_warps[w].y);
    }
    if (tid == 0 && last_token == tokens - 1) {
        longest[blockIdx.y] = make_float2(length, rest);
    }
    // A thread's share of a head's queries, and the weights of the lane's tokens, a head ahead.
    const int row = tid / ROW_THREADS, part = tid % ROW_THREADS, token = first_token + row;
    float4 qv[LOADS];
    float wv[2 * TOKENS_16];
    const auto fetch = [&](int h) {
#pragma unroll
        for (int i = 0; i < LOADS; i++) {
            const float* at = queries + (static_cast<size_t>(token) * heads + h) * D + 4 * (part + ROW_THREADS * i);
            qv[i] = token < tokens ? *reinterpret_cast<const float4*>(at) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < 2 * TOKENS_16; i++) {
            const int t = first_token + 8 * i + g;
            wv[i] = t < tokens ? weights[static_cast<size_t>(t) * heads + h] * scale : 0.f;
        }
    };
    // Puts the head into `side`, with how far its products with the block's keys may lie from those in f32.
    const auto stage = [&](int side) {
        float squares = 0.0f, rests = 0.0f;
#pragma unroll
        for (int i = 0; i < LOADS; i++) {
            const float4 a = qv[i];
            const float4 b = make_float4(left_by_half(a.x), left_by_half(a.y), left_by_half(a.z), left_by_half(a.w));
            *reinterpret_cast<ushort4*>(qs[side] + row * P + 4 * (part + ROW_THREADS * i)) =
                make_ushort4(f2h(a.x), f2h(a.y), f2h(a.z), f2h(a.w));
            squares += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            rests += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
#pragma unroll
        for (int o = 1; o < ROW_THREADS; o *= 2) {
            squares += __shfl_xor_sync(0xffffffffu, squares, o);
            rests += __shfl_xor_sync(0xffffffffu, rests, o);
        }
        if (part == 0) {
            const float own = sqrtf(squares + LEAST_SQUARES), left = sqrtf(rests + LEAST_LEFT);
            off_by[side][row] = halves_apart(own, left, length, rest, rounds_apart(D));
        }
    };
    fetch(0);
    stage(0);
    __syncthreads();
    // The scores, and a bit each: whether one of its products may be above zero in f32.
    float sums[TOKENS_16][KEYS_8][4] = {};
    unsigned may = 0;
#pragma unroll 1
    for (int h = 0; h < heads; h++) {
        float w[2 * TOKENS_16];
#pragma unroll
        for (int i = 0; i < 2 * TOKENS_16; i++) {
            w[i] = wv[i];
        }
        if (h + 1 < heads) {
            fetch(h + 1);
        }
        float c[TOKENS_16][KEYS_8][4] = {};
#pragma unroll
        for (int s = 0; s < 8; s++) {
#pragma unroll
            for (int mt = 0; mt < TOKENS_16; mt++) {
                uint32_t a[4];
                Arch::ldmatrix_x4(a, qs[h & 1] + (16 * mt + r8) * P + 16 * s + c8);
#pragma unroll
                for (int nt = 0; nt < KEYS_8; nt++) {
                    Arch::mma_f16(c[mt][nt], a, kb[nt][s][0], kb[nt][s][1]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2 * TOKENS_16; i++) {
            const float below = -off_by[h & 1][8 * i + g];
#pragma unroll
            for (int j = 0; j < 2 * KEYS_8; j++) {
                const int e = 2 * (i & 1) + (j & 1);
                const float product = c[i / 2][j / 2][e];
                sums[i / 2][j / 2][e] += fmaxf(product, 0.0f) * w[i];
                may |= product < below ? 0u : 1u << (2 * KEYS_8 * i + j);
            }
        }
        if (h + 1 < heads) {
            stage((h + 1) & 1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2 * TOKENS_16; i++) {
        const int t = first_token + 8 * i + g;
#pragma unroll
        for (int nt = 0; nt < KEYS_8; nt++) {
            const int key = first_key + 8 * (KEYS_8 * warp + nt) + 2 * tq;
            const auto bits = [&](int e) {
                const uint16_t sum = f2h(sums[i / 2][nt][2 * (i & 1) + e]);
                const bool sure = (may >> (2 * (KEYS_8 * i + nt) + e) & 1) == 0;
                return sure ? SURE_ZERO : sum == SURE_ZERO ? uint16_t(0) : sum;
            };
            if (t < tokens && key < key_count) {
                *reinterpret_cast<ushort2*>(scores + static_cast<size_t>(t) * stride + key) = make_ushort2(bits(0), bits(1));
            }
        }
    }
}

#define INDEX_TILES(Arch)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256, 1)                                                         \
        index_tiles(float* scores, int stride, const float* queries, const float* weights, const float* keys,    \
                    int key_count, int tokens, int heads, float scale, int start, int ratio) {                   \
        index_tiles_block<Arch>(scores, stride, queries, weights, keys, key_count, tokens, heads, scale, start,  \
                                ratio);                                                                          \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(64)                                                             \
        index_tiles_few(float* scores, int stride, const float* queries, const float* weights,                   \
                        const float* keys, int key_count, int tokens, int heads, float scale, int start,         \
                        int ratio, int run) {                                                                    \
        index_tiles_few_block<Arch>(scores, stride, queries, weights, keys, key_count, tokens, heads, scale,     \
                                    start, ratio, run);                                                          \
    }                                                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 1)                                                         \
        index_tiles_near(float2* longest, uint16_t* scores, int stride, const float* queries,                    \
                         const float* weights, const float* keys, int key_count, int tokens, int heads,          \
                         float scale, int start, int ratio, int k) {                                             \
        index_tiles_near_block<Arch>(longest, scores, stride, queries, weights, keys, key_count, tokens, heads,  \
                                     scale, start, ratio, k);                                                    \
    }

// Block t, 256 threads: the `k` keys with the highest scores of those token t sees, the first token at
// `start`, in key order, into its `k` slots of `picks`, and how many into `counts`; a thread loads AHEAD scores at once.
#define INDEX_PICK(AHEAD)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        index_pick_##AHEAD(const float* scores, int stride, unsigned* picks, int* counts, int k, int key_count,  \
                           int start, int ratio) {                                                               \
        const int token = blockIdx.x, n = seen(start + token, ratio, key_count);                                 \
        highest<AHEAD>(scores + static_cast<size_t>(token) * stride, n, Plain{},                                 \
                       picks + static_cast<size_t>(token) * k, k);                                               \
        if (threadIdx.x == 0) {                                                                                  \
            counts[token] = min(n, k);                                                                           \
        }                                                                                                        \
    }

INDEX_PICK(8)
INDEX_PICK(16)
INDEX_PICK(32)
INDEX_PICK(64)

// The sum of the `value`s of the block's 256 threads before this one, and that of `all`.
__device__ __forceinline__ int before_in_block(int value, int (&of_warps)[8], int& all) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int before = value;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const int earlier = __shfl_up_sync(0xffffffffu, before, o);
        before += lane >= o ? earlier : 0;
    }
    if (lane == 31) {
        of_warps[warp] = before;
    }
    __syncthreads();
    before -= value;
    all = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        before += w < warp ? of_warps[w] : 0;
        all += of_warps[w];
    }
    __syncthreads();
    return before;
}

// Which of the `N` counts the `nth` of all counted falls into, and how many are counted before that.
template <int N>
__device__ __forceinline__ int2 nth_in(const int* count, int nth, int (&of_warps)[8], int (&found)[2]) {
    constexpr int EACH = N / 256;
    const int* own = count + EACH * threadIdx.x;
    int sum = 0, all;
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        sum += own[i];
    }
    int before = before_in_block(sum, of_warps, all);
    if (before < nth && before + sum >= nth) {
        int i = 0;
        while (before + own[i] < nth) {
            before += own[i++];
        }
        found[0] = EACH * threadIdx.x + i;
        found[1] = before;
    }
    __syncthreads();
    const int2 at = make_int2(found[0], found[1]);
    __syncthreads();
    return at;
}

// The score of `key` by the `heads` heads in `query` that `weigh` weighs, by index_scores' chain of sums.
__device__ __forceinline__ float exact_score(const float* query, const float* weigh, const float* key, int heads) {
    constexpr int HEADS = 4, AHEAD = 8;
    const float4* row = reinterpret_cast<const float4*>(key);
    float sum = 0.0f;
    for (int first = 0; first < heads; first += HEADS) {
        float products[HEADS] = {};
#pragma unroll 1
        for (int c = 0; c < NEAR_DIMS / 4; c += AHEAD) {
            float4 k[AHEAD];
#pragma unroll
            for (int j = 0; j < AHEAD; ++j) {
                k[j] = row[c + j];
            }
#pragma unroll
            for (int j = 0; j < AHEAD * HEADS; ++j) {
                const int h = j % HEADS;
                if (first + h < heads) {
                    const float* head = query + (first + h) * NEAR_DIMS + 4 * (c + j / HEADS);
                    const float4 q = *reinterpret_cast<const float4*>(head), of = k[j / HEADS];
                    products[h] = fmaf(q.x, of.x, products[h]);
                    products[h] = fmaf(q.y, of.y, products[h]);
                    products[h] = fmaf(q.z, of.z, products[h]);
                    products[h] = fmaf(q.w, of.w, products[h]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < HEADS; ++h) {
            if (first + h < heads) {
                sum = fmaf(fmaxf(products[h], 0.0f), weigh[first + h], sum);
            }
        }
    }
    return sum;
}

// The block, one a token, that takes the token's keys alone in pick_near. A type in its place says how a group of
// blocks takes them together.
struct Alone {
    struct Shared {
        int of_warps[8], found[2];
    };
    Shared& shared;

    __device__ __forceinline__ static int token() { return blockIdx.x; }
    // The blocks that share the token's keys, and which of them this one is.
    __device__ __forceinline__ static int blocks() { return 1; }
    __device__ __forceinline__ static int own() { return 0; }

    // Readies what the blocks tell each other by, before all else.
    __device__ __forceinline__ void begin() {}
    // Tells the others that this block has come here with what it wrote; `wait` waits until all blocks have.
    __device__ __forceinline__ void arrive() {}
    __device__ __forceinline__ void wait() { __syncthreads(); }

    // As nth_in, of the blocks' counts added up.
    template <int N>
    __device__ __forceinline__ int2 nth(const int* count, int nth) {
        return nth_in<N>(count, nth, shared.of_warps, shared.found);
    }

    // Has each of `values` be the sum of those of the threads before this one, the blocks before its own too, and gives
    // the sums of all; the blocks wait for each other.
    template <int M>
    __device__ __forceinline__ void before(int (&values)[M], int (&all)[M]) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            values[m] = before_in_block(values[m], shared.of_warps, all[m]);
        }
    }
};

// As the index_pick kernels, from the f16 `scores` of index_tiles_near: the keys surely among the `k` highest, and of
// those near the last of them the ones that index_scores scores highest. The blocks of `Group` for each token, 256
// threads each; the token's heads and what weighs them lie in dynamic shared memory. Its row of `scores` has room for a
// float and a quarter byte a key, for the keys near the cut.
template <typename Group>
__device__ __forceinline__ void pick_near(uint16_t* scores, int stride, const float2* longest, const float* queries,
                                          const float* weights, const float* keys, int heads, float scale,
                                          unsigned* picks, int* counts, int k, int key_count, int start, int ratio) {
    constexpr int D = NEAR_DIMS, THREADS = 256, WARPS = 8, AHEAD = 2, PARTS = NEAR_PARTS, DIGITS = 1 << NEAR_BITS;
    extern __shared__ __align__(16) float near_query[];
    __shared__ __align__(16) int count[PARTS];
    __shared__ typename Group::Shared shared;
    __shared__ float sizes[WARPS][5];
    Group group{shared};
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int token = Group::token(), n = seen(start + token, ratio, key_count);
    const int among = Group::own() * THREADS + tid, threads = Group::blocks() * THREADS;
    unsigned* out = picks + static_cast<size_t>(token) * k;
    if (among == 0) {
        counts[token] = min(n, k);
    }
    if (n <= k) {
        for (int i = among; i < n; i += threads) {
            out[i] = i;
        }
        return;
    }
    group.begin();
    // The block's run of keys, whole words of flags.
    const int run = Group::blocks() == 1 ? n : ((n + Group::blocks() - 1) / Group::blocks() + 15) / 16 * 16;
    const int first_key = min(n, Group::own() * run), end = min(n, first_key + run);
    // The heads, the lengths that weigh above and below zero, and that of what f16 leaves of them.
    float* weigh = near_query + heads * D;
    float over = 0.0f, under = 0.0f, rests = 0.0f, length = 0.0f, rest = 0.0f;
    for (int h = warp; h < heads; h += WARPS) {
        const float* head = queries + (static_cast<size_t>(token) * heads + h) * D;
        float squares = 0.0f, left = 0.0f;
#pragma unroll
        for (int d = lane; d < D; d += 32) {
            const float v = head[d], r = left_by_half(v);
            near_query[h * D + d] = v;
            squares += v * v;
            left += r * r;
        }
        const float w = weights[static_cast<size_t>(token) * heads + h] * scale;
        const float own = sqrtf(warp_sum(squares) + LEAST_SQUARES);
        over += fmaxf(w, 0.0f) * own;
        under += fmaxf(-w, 0.0f) * own;
        rests += fabsf(w) * sqrtf(warp_sum(left) + LEAST_LEFT);
        if (lane == 0) {
            weigh[h] = w;
        }
    }
    for (int b = tid; b < (n + NEAR_KEYS - 1) / NEAR_KEYS; b += THREADS) {
        length = fmaxf(length, longest[b].x);
        rest = fmaxf(rest, longest[b].y);
    }
    length = warp_max(length);
    rest = warp_max(rest);
    if (lane == 0) {
        const float own[5] = {over, under, rests, length, rest};
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            sizes[warp][i] = own[i];
        }
    }
#pragma unroll
    for (int b = tid; b < PARTS; b += THREADS) {
        count[b] = 0;
    }
    __syncthreads();
    over = under = rests = length = rest = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        over += sizes[w][0];
        under += sizes[w][1];
        rests += sizes[w][2];
        length = fmaxf(length, sizes[w][3]);
        rest = fmaxf(rest, sizes[w][4]);
    }
    // How far a score's sum in f16 may lie from that in f32, without bound where a value is NaN or infinite, and the range
    // of the sums, which ends where f16 does.
    float off = halves_apart(over + under, rests, length, rest, rounds_apart(D + 2 * heads));
    const bool bounded = off < INFINITY;
    const float highest_sum = 1.01f * over * length + off, lowest_sum = -1.01f * under * length - off;
    const bool in_f16 = highest_sum < HALF_MOST && lowest_sum > -HALF_MOST;
    const float top = fminf(highest_sum, HALF_MOST), bottom = fmaxf(lowest_sum, -HALF_MOST);
    const float width = (top - bottom) / PARTS, per = 1.0f / width;
    uint16_t* row = scores + static_cast<size_t>(token) * stride;
    const auto value = [](uint16_t bits) { return __half2float(__ushort_as_half(bits)); };
    // Gives `take` each four scores of this thread, those past the last as well, and the first one's key.
    const auto each_four = [&](const auto& take) {
        for (int i = first_key + 4 * tid; i < end; i += 4 * THREADS * AHEAD) {
            ushort4 v[AHEAD];
#pragma unroll
            for (int a = 0; a < AHEAD; ++a) {
                const int at = i + 4 * THREADS * a;
                v[a] = *reinterpret_cast<const ushort4*>(row + (at < end ? at : i));
            }
#pragma unroll
            for (int a = 0; a < AHEAD; ++a) {
                const uint16_t bits[4] = {v[a].x, v[a].y, v[a].z, v[a].w};
                if (i + 4 * THREADS * a < end) {
                    take(i + 4 * THREADS * a, bits);
                }
            }
        }
    };
    each_four([&](int at, const uint16_t (&bits)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int part = static_cast<int>((top - value(bits[j])) * per);
            if (at + j < n) {
                atomicAdd(&count[min(max(part, 0), PARTS - 1)], 1);
            }
        }
    });
    __syncthreads();
    // The k-th highest f16 score lies in its part, the k-th highest f32 score at most `off` from that, f16's rounding in it.
    const float upper = top - group.template nth<PARTS>(count, k).x * width + width * 0x1p-8f;
    const float lower = upper - width * (1.0f + 0x1p-7f);
    off = 1.01f * (off + 0x1p-10f * (fmaxf(fabsf(upper), fabsf(lower)) + 2.0f * off) + 0x1p-24f);
    const float high = upper + 2.0f * off, low = lower - 2.0f * off;
    // A byte for each four keys: a bit each that is picked, and one each that is near the cut; both where it scores zero.
    constexpr unsigned PICKED = 1, NEAR = 16, LOW = 0x0f0f0f0fu;
    float* near_scores = reinterpret_cast<float*>(row);
    const bool fit = end - first_key <= 16 * (PARTS - DIGITS);
    int* behind = reinterpret_cast<int*>(near_scores) + (n + 3) / 4 * 4 + first_key / 16;
    unsigned* word = reinterpret_cast<unsigned*>(fit ? count : behind);
    uint8_t* flags = reinterpret_cast<uint8_t*>(word);
    each_four([&](int at, const uint16_t (&bits)[4]) {
        unsigned flag = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float s = value(bits[j]);
            const bool past_f16 = (bits[j] & 0x7fff) >= 0x7c00;
            const unsigned near = bits[j] == SURE_ZERO && bounded ? PICKED | NEAR : NEAR;
            flag |= (at + j >= n || (s < low && !past_f16) ? 0u : s > high && !past_f16 ? PICKED : near) << j;
        }
        flags[(at - first_key) / 4] = flag;
    });
    __syncthreads();
    const int bytes = (end - first_key + 3) / 4, words = (bytes + 3) / 4, each = (words + THREADS - 1) / THREADS;
    const int from = min(words, each * tid), to = min(words, from + each);
    if (tid < words * 4 - bytes) {
        flags[bytes + tid] = 0;
    }
    __syncthreads();
    // Those surely picked, those near and those that score zero, before the thread's keys and in all.
    int before[3] = {}, all[3];
    for (int w = from; w < to; ++w) {
        const unsigned a = word[w] & LOW, b = word[w] >> 4 & LOW;
        before[0] += __popc(a & ~b);
        before[1] += __popc(b & ~a);
        before[2] += __popc(a & b);
    }
    // All blocks have read their f16 scores then, whose place the near keys take.
    group.before(before, all);
    const int first = before[1], all_picked = all[0], all_near = all[1], all_zeros = all[2];
    // The key of a bit of word `w`, which has a byte's bits for each four.
    const auto key_of = [&](int w, unsigned bits) {
        const int bit = __ffs(bits) - 1;
        return first_key + 16 * w + bit / 8 * 4 + bit % 8;
    };
    // The near keys in the row, then their scores in their places, shared out evenly among the blocks.
    // TODO: score those within `off` of the last picked first: all near keys' scores are 0.19 of the pick's 0.47 ms (A40).
    for (int w = from, at = first; w < to; ++w) {
        for (unsigned bits = word[w] >> 4 & LOW & ~word[w]; bits != 0; bits &= bits - 1) {
            reinterpret_cast<int*>(near_scores)[at++] = key_of(w, bits);
        }
    }
    group.arrive();
    group.wait();
    for (int i = among; i < all_near; i += threads) {
        const float* key = keys + static_cast<size_t>(reinterpret_cast<const int*>(near_scores)[i]) * D;
        near_scores[i] = exact_score(near_query, weigh, key, heads);
    }
    group.arrive();
    // The last picked of them and the zeros, NEAR_BITS at a time from the first in which they may differ.
    int left = k - all_picked;
    const unsigned base = in_f16 ? ordered(low - off) : 0u, span = in_f16 ? ordered(high + off) - base : ~0u;
    const auto of = [&](float s) { return min(max(ordered(s), base) - base, span); };
    int* digits = count + PARTS - DIGITS;
    unsigned last = 0;
    for (int bits = 32 - __clz(span), known = 0; bits > 0 || known == 0; known = 1) {
        const int shift = max(0, bits - NEAR_BITS);
#pragma unroll
        for (int d = tid; d < DIGITS; d += THREADS) {
            digits[d] = 0;
        }
        __syncthreads();
        const auto counts_in = [&](unsigned u, int times) {
            if (known == 0 || u >> bits == last) {
                atomicAdd(&digits[DIGITS - 1 - (u >> shift & (DIGITS - 1))], times);
            }
        };
        for (int i = among; i < all_near; i += threads) {
            counts_in(of(near_scores[i]), 1);
        }
        if (among == 0) {
            counts_in(of(0.0f), all_zeros);
        }
        __syncthreads();
        const int2 at = group.template nth<DIGITS>(digits, left);
        left -= at.y;
        last = (known == 0 ? 0u : last << (bits - shift)) | (DIGITS - 1 - at.x);
        bits = shift;
    }
    // The other blocks' near scores are in the row.
    group.wait();
    // Those above it are picked, and the first `left` of its equals, which both bits mark.
    int taken[2] = {}, taken_by_all[2];
    for (int w = from, at = first; w < to; ++w) {
        const unsigned a = word[w] & LOW, b = word[w] >> 4 & LOW, zero = of(0.0f);
        unsigned above = (a & ~b) | (zero > last ? a & b : 0u), equals = zero == last ? a & b : 0u;
        for (unsigned bits = b & ~a; bits != 0; bits &= bits - 1, ++at) {
            const unsigned u = of(near_scores[at]), bit = bits & -bits;
            above |= u > last ? bit : 0u;
            equals |= u == last ? bit : 0u;
        }
        taken[0] += __popc(above);
        taken[1] += __popc(equals);
        word[w] = above | equals | equals << 4;
    }
    group.before(taken, taken_by_all);
    int equals_before = taken[1], place = taken[0] + min(equals_before, left);
    for (int w = from; w < to; ++w) {
        const unsigned a = word[w] & LOW, b = word[w] >> 4 & LOW;
        for (unsigned bits = a; bits != 0; bits &= bits - 1) {
            if ((b & bits & -bits) == 0 || equals_before++ < left) {
                out[place++] = key_of(w, bits);
            }
        }
    }
}

// Block t, 256 threads: pick_near for token t.
extern "C" __global__ void __launch_bounds__(256)
    index_pick_near(uint16_t* scores, int stride, const float2* longest, const float* queries, const float* weights,
                    const float* keys, int heads, float scale, unsigned* picks, int* counts, int k, int key_count,
                    int start, int ratio) {
    pick_near<Alone>(scores, stride, longest, queries, weights, keys, heads, scale, picks, counts, k, key_count, start,
                     ratio);
}
