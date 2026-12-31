// DeepSeek-V4.1's kernels for Blackwell: those of every architecture, those on its tensor cores, and those in clusters of
// blocks.
//
// The index keys' derives from Aether's `attn_index_window.cuh`, under the MIT licence it states, that of the ggml
// authors, and those in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#include "../blackwell.cuh"
#include "../cluster_select.cuh"
#include "../deepseek.cuh"
#include "../levels.cuh"

FP8_KERNELS(Blackwell)
ATTEND_TILES(Blackwell)

// Cluster (token) of `gridDim.x` blocks: the token's row of `picks` and its count as `candidate_pick_8` gives them; a
// thread loads AHEAD scores at once.
#define CANDIDATE_PICK_IN_CLUSTER(AHEAD)                                                                         \
    extern "C" __global__ void __launch_bounds__(HIGHEST_THREADS)                                                \
        candidate_pick_in_cluster_##AHEAD(const float* scores, int stride, const unsigned* candidates,           \
                                          const int* candidate_counts, int keep, int block, unsigned* picks,     \
                                          int* counts, int k, int key_count, int start, int ratio) {             \
        Blackwell::follow();                                                                                     \
        const int token = blockIdx.y, visible = seen(start + token, ratio, key_count);                           \
        const unsigned* blocks = candidates + static_cast<size_t>(token) * keep;                                 \
        const int n = rows_in_blocks(blocks, candidate_counts[token], block, visible);                           \
        if (blockIdx.x == 0 && threadIdx.x == 0) {                                                               \
            counts[token] = min(n, k);                                                                           \
        }                                                                                                        \
        highest_in_cluster<Blackwell, AHEAD>(scores + static_cast<size_t>(token) * stride, n,                    \
                                             InBlocks{blocks, block}, picks + static_cast<size_t>(token) * k, k);\
    }

CANDIDATE_PICK_IN_CLUSTER(8)
CANDIDATE_PICK_IN_CLUSTER(16)

// Cluster (token) of `gridDim.x` blocks: the token's row of `candidates` and its count as `candidate_blocks_8` gives
// them; a thread loads AHEAD best scores at once.
#define CANDIDATE_BLOCKS_IN_CLUSTER(AHEAD)                                                                       \
    extern "C" __global__ void __launch_bounds__(HIGHEST_THREADS)                                                \
        candidate_blocks_in_cluster_##AHEAD(const float* best, int best_stride, unsigned* candidates,            \
                                            int* counts, int keep, int block, int key_count, int start,          \
                                            int ratio) {                                                         \
        Blackwell::follow();                                                                                     \
        const int token = blockIdx.y, blocks = (seen(start + token, ratio, key_count) + block - 1) / block;      \
        const int thread = blockIdx.x * HIGHEST_THREADS + threadIdx.x;                                           \
        unsigned* out = candidates + static_cast<size_t>(token) * keep;                                          \
        if (thread == 0) {                                                                                       \
            counts[token] = min(blocks, keep);                                                                   \
        }                                                                                                        \
        if (blocks <= keep) {                                                                                    \
            for (int i = thread; i < blocks; i += gridDim.x * HIGHEST_THREADS) {                                 \
                out[i] = static_cast<unsigned>(i);                                                               \
            }                                                                                                    \
            return;                                                                                              \
        }                                                                                                        \
        if (thread == 0) {                                                                                       \
            out[keep - 1] = static_cast<unsigned>(blocks - 1);                                                   \
        }                                                                                                        \
        highest_in_cluster<Blackwell, AHEAD>(best + static_cast<size_t>(token) * best_stride, blocks - 1,        \
                                             Plain{}, out, keep - 1);                                            \
    }

CANDIDATE_BLOCKS_IN_CLUSTER(8)
CANDIDATE_BLOCKS_IN_CLUSTER(16)

// The warps of a block of index_keys_in_cluster, and the widest key whose squares it sums in the order of norm_rows.
constexpr int KEY_WARPS = 16, MOST_INDEX_KEY = 256;

// Cluster (group) of `gridDim.x` blocks: the group's index key of `n` floats into its row of `keys`. Its row of `latents`
// multiplies the `n` rows of `project`, `cols` BF16 each, a warp a row; the first block norms the products by `weight` as
// norm_rows does as the host, turns the last `rope` by the group's row of `rotations` as rope_rows does, and rounds as
// fp4_rows does.
extern "C" __global__ void __launch_bounds__(32 * KEY_WARPS)
    index_keys_in_cluster(const uint16_t* __restrict__ project, const float* __restrict__ latents,
                          const float* __restrict__ weight, const float* __restrict__ rotations,
                          float* __restrict__ keys, int n, int cols, int rope, float eps) {
    constexpr int AHEAD = 16;
    __shared__ float products[MOST_INDEX_KEY];
    Blackwell::cluster_arrive();
    Blackwell::follow();
    const int d = threadIdx.x, lane = d % 32, tail = n - rope;
    const size_t group = blockIdx.y;
    const float* x = latents + group * cols;
    float by = 0.0f;
    float2 rotation = {1.0f, 0.0f};
    if (blockIdx.x == 0 && d < n) {
        by = weight[d];
        if (d >= tail) {
            rotation = reinterpret_cast<const float2*>(rotations + group * rope)[(d - tail) / 2];
        }
    }
    // The first block runs, so that it takes the products.
    Blackwell::cluster_wait();
    for (int row = blockIdx.x * KEY_WARPS + d / 32; row < n; row += gridDim.x * KEY_WARPS) {
        const uint16_t* values = project + static_cast<size_t>(row) * cols;
        float sum = 0.0f;
        for (int col = lane; col < cols; col += 32 * AHEAD) {
            float w[AHEAD], in[AHEAD];
#pragma unroll
            for (int k = 0; k < AHEAD; ++k) {
                const bool inside = col + 32 * k < cols;
                w[k] = inside ? from_bf16(values[col + 32 * k]) : 0.0f;
                in[k] = inside ? x[col + 32 * k] : 0.0f;
            }
#pragma unroll
            for (int k = 0; k < AHEAD; ++k) {
                sum += w[k] * in[k];
            }
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            *Blackwell::of_block(products + row, 0) = sum;
        }
    }
    Blackwell::cluster_arrive();
    if (blockIdx.x != 0) {
        return;
    }
    Blackwell::cluster_wait();
    const float product = d < n ? products[d] : 0.0f;
    const auto square = [&] { return add_square(0.0, product); };
    const float factor = host_factor<KEY_WARPS>(add_square(FloatPair{}, product), n, eps, square);
    float key = __fmul_rn(by, __fmul_rn(product, factor));
    // A rotated pair sits in neighbouring lanes, its first value in the even one.
    const float partner = __shfl_xor_sync(0xffffffffu, key, 1);
    if (d >= tail && d < n) {
        const bool first = d % 2 == 0;
        const float2 turned = turn(first ? key : partner, first ? partner : key, rotation.x, rotation.y, 1.0f);
        key = first ? turned.x : turned.y;
    }
    key = fp4(key);
    if (d < n) {
        keys[group * n + d] = key;
    }
}
