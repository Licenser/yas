// The lightning indexer's kernels that any model runs: the scores of queries against the index keys they see,
// and each token's best keys.

#include "common.h"
#include "select.h"

// The score of each of `tokens` queries, the first at `start`, against each index key it sees: over its `heads`
// heads, the head's product with the key, below zero taken as zero, times the head's weight times `scale`. Block
// (64 keys, 64 tokens), a thread 4 tokens by 4 keys; heads are whole blocks of 32 values.
KERNEL void index_scores(__global float* scores, int stride, __global const float* queries,
                         __global const float* weights, __global const float* keys, int key_count, int tokens,
                         int heads, int head_dim, float scale, int start, int ratio) {
#define SIDE 64
#define DEPTH 32
    __local float query_tile[SIDE][DEPTH + 1], key_tile[SIDE][DEPTH + 1];
    const int first_token = blockIdx_y * SIDE, first_key = blockIdx_x * SIDE;
    const int last_token = min(tokens, first_token + SIDE) - 1;
    if (first_key >= seen(start + last_token, ratio, key_count)) {
        return;
    }
    const int across = threadIdx_x % 16, down = threadIdx_x / 16;
    float sums[4][4];
    for (int i = 0; i < 16; ++i) {
        sums[i / 4][i % 4] = 0.0f;
    }
    for (int head = 0; head < heads; ++head) {
        float products[4][4];
        for (int i = 0; i < 16; ++i) {
            products[i / 4][i % 4] = 0.0f;
        }
        for (int depth = 0; depth < head_dim; depth += DEPTH) {
            for (int i = threadIdx_x; i < SIDE * DEPTH; i += blockDim_x) {
                const int row = i / DEPTH, column = i % DEPTH;
                const int token = first_token + row, key = first_key + row;
                query_tile[row][column] =
                    token < tokens ? queries[((size_t)token * heads + head) * head_dim + depth + column] : 0.0f;
                key_tile[row][column] = key < key_count ? keys[(size_t)key * head_dim + depth + column] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int column = 0; column < DEPTH; ++column) {
                float a[4], b[4];
                for (int i = 0; i < 4; ++i) {
                    a[i] = query_tile[down + 16 * i][column];
                    b[i] = key_tile[across + 16 * i][column];
                }
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        products[i][j] = fma(a[i], b[j], products[i][j]);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int i = 0; i < 4; ++i) {
            const int token = first_token + down + 16 * i;
            const float weight = token < tokens ? weights[(size_t)token * heads + head] * scale : 0.0f;
            for (int j = 0; j < 4; ++j) {
                sums[i][j] = fma(fmax(products[i][j], 0.0f), weight, sums[i][j]);
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        const int token = first_token + down + 16 * i;
        for (int j = 0; j < 4; ++j) {
            const int key = first_key + across + 16 * j;
            if (token < tokens && key < key_count) {
                scores[(size_t)token * stride + key] = sums[i][j];
            }
        }
    }
#undef SIDE
#undef DEPTH
}

// Block (keys, token), a thread a key: index_scores for passes of few tokens, each score summed in the order
// index_scores sums it, so that a token scores alike in either; the token's heads lie in local memory, and a
// key's row is read once for every four heads, 16 bytes at a time.
KERNEL void index_scores_few(__global float* scores, int stride, __global const float* queries,
                             __global const float* weights, __global const float* keys, int key_count, int heads,
                             int head_dim, float scale, int start, int ratio, __local float* query) {
#define GROUP 4
    const int token = blockIdx_y, first_key = blockIdx_x * blockDim_x, key = first_key + threadIdx_x;
    if (first_key >= seen(start + token, ratio, key_count)) {
        return;
    }
    for (int i = threadIdx_x; i < heads * head_dim; i += blockDim_x) {
        query[i] = queries[(size_t)token * heads * head_dim + i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (key >= key_count) {
        return;
    }
    __global const float4* row = (__global const float4*)(keys + (size_t)key * head_dim);
    float sum = 0.0f;
    for (int first = 0; first < heads; first += GROUP) {
        const int group = min(GROUP, heads - first);
        float products[GROUP] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < head_dim / 4; ++c) {
            const float4 k = row[c];
            for (int h = 0; h < GROUP; ++h) {
                if (h < group) {
                    const float4 q = vload4(0, query + (first + h) * head_dim + 4 * c);
                    products[h] = fma(q.x, k.x, products[h]);
                    products[h] = fma(q.y, k.y, products[h]);
                    products[h] = fma(q.z, k.z, products[h]);
                    products[h] = fma(q.w, k.w, products[h]);
                }
            }
        }
        for (int h = 0; h < GROUP; ++h) {
            if (h < group) {
                const float weight = weights[(size_t)token * heads + first + h] * scale;
                sum = fma(fmax(products[h], 0.0f), weight, sum);
            }
        }
    }
    scores[(size_t)token * stride + key] = sum;
#undef GROUP
}

// Block t, 256 threads: the `k` keys with the highest scores of those token t sees, the first token at `start`,
// in key order, into its `k` slots of `picks`, and how many into `counts`; a thread loads AHEAD scores at once.
#define INDEX_PICK(AHEAD)                                                                                        \
    KERNEL void index_pick_##AHEAD(__global const float* scores, int stride, __global uint* picks,               \
                                   __global int* counts, int k, int key_count, int start, int ratio) {           \
        __local struct HighestShared shared;                                                                     \
        const int token = blockIdx_x, n = seen(start + token, ratio, key_count);                                 \
        const Place plain = {0, 1};                                                                              \
        highest(scores + (size_t)token * stride, n, plain, picks + (size_t)token * k, k, AHEAD, &shared);        \
        if (threadIdx_x == 0) {                                                                                  \
            counts[token] = min(n, k);                                                                           \
        }                                                                                                        \
    }

INDEX_PICK(8)
INDEX_PICK(16)
INDEX_PICK(32)
INDEX_PICK(64)
