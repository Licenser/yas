// The lightning indexer's kernels for Blackwell: those of every architecture, and those on its tensor cores.

#include "../blackwell.cuh"
#include "../cluster_near.cuh"
#include "../cluster_select.cuh"
#include "../index.cuh"

INDEX_SCORES(Blackwell)
INDEX_TILES(Blackwell)

// Cluster (token) of `gridDim.x` blocks: the token's row of `picks` and its count as `index_pick_8` gives them; a thread
// loads AHEAD scores at once.
// TODO: time 32 and 64 too, as a block has them, for more scores than 16 a thread hold.
#define INDEX_PICK_IN_CLUSTER(AHEAD)                                                                             \
    extern "C" __global__ void __launch_bounds__(HIGHEST_THREADS)                                                \
        index_pick_in_cluster_##AHEAD(const float* scores, int stride, unsigned* picks, int* counts, int k,      \
                                      int key_count, int start, int ratio) {                                     \
        Blackwell::follow();                                                                                     \
        const int token = blockIdx.y, n = seen(start + token, ratio, key_count);                                 \
        if (blockIdx.x == 0 && threadIdx.x == 0) {                                                               \
            counts[token] = min(n, k);                                                                           \
        }                                                                                                        \
        highest_in_cluster<Blackwell, AHEAD>(scores + static_cast<size_t>(token) * stride, n, Plain{},           \
                                             picks + static_cast<size_t>(token) * k, k);                         \
    }

INDEX_PICK_IN_CLUSTER(8)
INDEX_PICK_IN_CLUSTER(16)

// Cluster (token) of `gridDim.x` blocks: the token's row of `picks` and its count as `index_pick_near` gives them.
extern "C" __global__ void __launch_bounds__(256)
    index_pick_near_in_cluster(uint16_t* scores, int stride, const float2* longest, const float* queries,
                               const float* weights, const float* keys, int heads, float scale, unsigned* picks,
                               int* counts, int k, int key_count, int start, int ratio) {
    Blackwell::follow();
    pick_near<Together<Blackwell>>(scores, stride, longest, queries, weights, keys, heads, scale, picks, counts, k,
                                   key_count, start, ratio);
}
