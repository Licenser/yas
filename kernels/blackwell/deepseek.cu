// DeepSeek-V4.1's kernels for Blackwell: those of every architecture, and those on its tensor cores.

#include "../blackwell.cuh"
#include "../cluster_select.cuh"
#include "../deepseek.cuh"

FP8_KERNELS(Blackwell)
ATTEND_TILES(Blackwell)

// Cluster (token) of `gridDim.x` blocks: the token's row of `picks` and its count as `candidate_pick` gives them.
extern "C" __global__ void __launch_bounds__(HIGHEST_THREADS)
    candidate_pick_in_cluster(const float* scores, int stride, const unsigned* candidates, const int* candidate_counts,
                              int keep, int block, unsigned* picks, int* counts, int k, int key_count, int start,
                              int ratio) {
    Blackwell::cluster_arrive();
    const int token = blockIdx.y, visible = seen(start + token, ratio, key_count);
    const unsigned* blocks = candidates + static_cast<size_t>(token) * keep;
    const int n = rows_in_blocks(blocks, candidate_counts[token], block, visible);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        counts[token] = min(n, k);
    }
    highest_in_cluster<Blackwell>(scores + static_cast<size_t>(token) * stride, n, InBlocks{blocks, block},
                                  picks + static_cast<size_t>(token) * k, k);
}
