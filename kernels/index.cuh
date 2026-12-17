// The lightning indexer's kernels that any model runs: the scores of queries against the index keys they see,
// and each token's best keys. The kernels every architecture runs, and the templates of those on the tensor cores,
// which each architecture's file instantiates.

#pragma once

#include <cstddef>
#include <cstdint>

#include "architecture.cuh"
#include "halves.cuh"
#include "select.cuh"

// The score of each of `tokens` queries, the first at `start`, against each index key it sees: over its
// `heads` heads, the head's product with the key, below zero taken as zero, times the head's weight times
// `scale`. Block (64 keys, 64 tokens), a thread 4 tokens by 4 keys; heads are whole blocks of 32 values.
extern "C" __global__ void __launch_bounds__(256)
    index_scores(float* scores, int stride, const float* queries, const float* weights, const float* keys,
                 int key_count, int tokens, int heads, int head_dim, float scale, int start, int ratio) {
    constexpr int SIDE = 64, DEPTH = 32;
    __shared__ float query_tile[SIDE][DEPTH + 1], key_tile[SIDE][DEPTH + 1];
    const int first_token = blockIdx.y * SIDE, first_key = blockIdx.x * SIDE;
    const int last_token = min(tokens, first_token + SIDE) - 1;
    if (first_key >= seen(start + last_token, ratio, key_count)) {
        return;
    }
    const int across = threadIdx.x % 16, down = threadIdx.x / 16;
    float sums[4][4] = {};
    for (int head = 0; head < heads; ++head) {
        float products[4][4] = {};
        for (int depth = 0; depth < head_dim; depth += DEPTH) {
            for (int i = threadIdx.x; i < SIDE * DEPTH; i += blockDim.x) {
                const int row = i / DEPTH, column = i % DEPTH;
                const int token = first_token + row, key = first_key + row;
                query_tile[row][column] =
                    token < tokens ? queries[(static_cast<size_t>(token) * heads + head) * head_dim + depth + column]
                                   : 0.0f;
                key_tile[row][column] =
                    key < key_count ? keys[static_cast<size_t>(key) * head_dim + depth + column] : 0.0f;
            }
            __syncthreads();
#pragma unroll 8
            for (int column = 0; column < DEPTH; ++column) {
                float a[4], b[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    a[i] = query_tile[down + 16 * i][column];
                    b[i] = key_tile[across + 16 * i][column];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        products[i][j] = fmaf(a[i], b[j], products[i][j]);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = first_token + down + 16 * i;
            const float weight = token < tokens ? weights[static_cast<size_t>(token) * heads + head] * scale : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sums[i][j] += fmaxf(products[i][j], 0.0f) * weight;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = first_token + down + 16 * i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = first_key + across + 16 * j;
            if (token < tokens && key < key_count) {
                scores[static_cast<size_t>(token) * stride + key] = sums[i][j];
            }
        }
    }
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
                sum += fmaxf(products[h], 0.0f) * weight;
            }
        }
    }
    scores[static_cast<size_t>(token) * stride + key] = sum;
}

// index_scores on the tensor cores for heads 128 wide, f16 in, f32 sums, of queries and keys that f16 holds. Block (256 keys, 32 tokens) of 8 warps, a warp 32 keys held as mma operands, the heads in
// turn through shared memory.
template <Architecture Arch>
__device__ __forceinline__ void index_tiles_block(float* scores, int stride, const float* queries,
                                                  const float* weights, const float* keys, int key_count, int tokens,
                                                  int heads, float scale, int start, int ratio) {
    constexpr int D = 128, P = D + 8, TOKENS = 32, KEYS = 256;
    __shared__ __align__(16) uint16_t qs[2][TOKENS * P];
    const int first_token = blockIdx.y * TOKENS, first_key = blockIdx.x * KEYS;
    const int last_token = min(tokens, first_token + TOKENS) - 1;
    if (first_key >= seen(start + last_token, ratio, key_count)) {
        return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int r8 = (lane & 7) + 8 * ((lane >> 3) & 1), c8 = 8 * (lane >> 4);
    // The warp's keys: 4 columns of 8 keys by 8 steps of 16 dims.
    uint32_t kb[4][8][2];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
        const int key = first_key + 32 * warp + 8 * nt + g;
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
    float sums[2][4][4] = {};
#pragma unroll 1
    for (int h = 0; h < heads; h++) {
        const float w[4] = {wv[0], wv[1], wv[2], wv[3]};
        if (h + 1 < heads) {
            fetch(h + 1);
        }
        const uint16_t* q = qs[h & 1];
        float c[2][4][4] = {};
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
                for (int nt = 0; nt < 4; nt++) {
                    Arch::mma_f16(c[mt][nt], a[mt], kb[nt][s][0], kb[nt][s][1]);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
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
            for (int nt = 0; nt < 4; nt++) {
                const int key = first_key + 32 * warp + 8 * nt + 2 * tq;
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

// index_tiles_block for passes of few tokens, its scores bit for bit. Block (32 keys, `run` tokens) of 2 warps, a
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
    const int first_token = blockIdx.y * run, end = min(tokens, first_token + run), first_key = blockIdx.x * KEYS;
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
    }

// Block t, 256 threads: the `k` keys with the highest scores of those token t sees, the first token at
// `start`, in key order, into its `k` slots of `picks`, and how many into `counts`.
extern "C" __global__ void __launch_bounds__(256)
    index_pick(const float* scores, int stride, unsigned* picks, int* counts, int k, int key_count, int start,
               int ratio) {
    const int token = blockIdx.x, n = seen(start + token, ratio, key_count);
    highest(scores + static_cast<size_t>(token) * stride, n, Plain{}, picks + static_cast<size_t>(token) * k, k);
    if (threadIdx.x == 0) {
        counts[token] = min(n, k);
    }
}
