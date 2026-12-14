// The lightning indexer's kernels that any model runs: the scores of queries against the index keys they see,
// and each token's best keys.

#pragma once

#include <cstddef>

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
