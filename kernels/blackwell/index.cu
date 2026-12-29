// The lightning indexer's kernels for Blackwell: those of every architecture, and those on its tensor cores.

#include "../blackwell.cuh"
#include "../cluster_select.cuh"
#include "../index.cuh"

INDEX_SCORES(Blackwell)
INDEX_TILES(Blackwell)

// Cluster (token) of `gridDim.x` blocks: the token's row of `picks` and its count as `index_pick` gives them.
extern "C" __global__ void __launch_bounds__(HIGHEST_THREADS)
    index_pick_in_cluster(const float* scores, int stride, unsigned* picks, int* counts, int k, int key_count,
                          int start, int ratio) {
    Blackwell::cluster_arrive();
    const int token = blockIdx.y, n = seen(start + token, ratio, key_count);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        counts[token] = min(n, k);
    }
    highest_in_cluster<Blackwell>(scores + static_cast<size_t>(token) * stride, n, Plain{},
                                  picks + static_cast<size_t>(token) * k, k);
}
