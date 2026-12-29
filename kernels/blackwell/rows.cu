// The kernels over rows for Blackwell.
//
// The pick in a cluster of blocks derives from Aether's `sampler_greedy.cuh`, which is Basalt's file, under the MIT
// licences in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#include "../blackwell.cuh"
#include "../rows.cuh"

// Threads of a block of likeliest_in_cluster and their warps, those of the groups that sum a part each, and the most
// blocks of a cluster.
constexpr int PICK_THREADS = 1024, PICK_WARPS = PICK_THREADS / 32, PART_THREADS = 256, PART_WARPS = PART_THREADS / 32,
              PICK_BLOCKS = 32;

// Cluster (row) of `gridDim.x` blocks: `likeliest` and, unless `shares` is null, `likeliest_shares` of `parts` parts in one,
// to their bits.
// TODO: pick among the candidates of a rough head, as `likeliest_candidate` does, in a cluster too.
// TODO: time 8 loads at once here, which Ampere's `likeliest` would gain by, and 4 in the sum of the shares.
extern "C" __global__ void __launch_bounds__(PICK_THREADS)
    likeliest_in_cluster(float* __restrict__ logits, const float* __restrict__ bias, int n,
                         unsigned long long* __restrict__ best, float* __restrict__ shares, int parts) {
    __shared__ unsigned long long of_warps[PICK_WARPS], of_blocks[PICK_BLOCKS];
    __shared__ float partial[PICK_WARPS];
    Blackwell::cluster_arrive();
    const int blocks = gridDim.x, thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    const int step = blocks * PICK_THREADS;
    float* row = logits + static_cast<size_t>(blockIdx.y) * n;
    unsigned long long key = 0ull;
    for (int i = blockIdx.x * PICK_THREADS + thread; i < n; i += 4 * step) {
        // Loads that do not wait for each other.
        float values[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            values[k] = i + k * step < n ? row[i + k * step] : -INFINITY;
        }
        if (bias != nullptr) {
            float added[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                added[k] = i + k * step < n ? bias[i + k * step] : 0.0f;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                values[k] = __fadd_rn(values[k], added[k]);
                if (i + k * step < n) {
                    row[i + k * step] = values[k];
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            key = max(key, likeliest_key(values[k], static_cast<unsigned>(i + k * step)));
        }
    }
    key = warp_max(key);
    if (lane == 0) {
        of_warps[warp] = key;
    }
    __syncthreads();
    if (warp == 0) {
        key = warp_max(of_warps[lane]);
    }
    // The other blocks run, so that each takes this one's key.
    Blackwell::cluster_wait();
    if (thread < blocks) {
        *Blackwell::of_block(of_blocks + blockIdx.x, thread) = key;
    }
    Blackwell::cluster_arrive();
    Blackwell::cluster_wait();
    key = 0ull;
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        key = max(key, of_blocks[b]);
    }
    if (blockIdx.x == 0 && thread == 0) {
        best[blockIdx.y] = key;
    }
    if (shares == nullptr) {
        return;
    }
    const float top = key == 0ull ? 0.0f : row[~static_cast<unsigned>(key)];
    const int groups = blocks * (PICK_THREADS / PART_THREADS);
    const int group = blockIdx.x * (PICK_THREADS / PART_THREADS) + thread / PART_THREADS;
    for (int first = 0; first < parts; first += groups) {
        const int part = first + group;
        float sum = 0.0f;
        if (part < parts) {
            for (int i = part * PART_THREADS + thread % PART_THREADS; i < n; i += parts * PART_THREADS) {
                const float value = row[i];
                if (value > -INFINITY) {
                    sum += expf(value - top);
                }
            }
        }
        // The steps of block_sum over a group.
        sum = warp_sum(sum);
        if (lane == 0) {
            partial[warp] = sum;
        }
        __syncthreads();
        if (warp % PART_WARPS == 0) {
            sum = warp_sum(lane < PART_WARPS ? partial[warp + lane] : 0.0f);
            if (lane == 0 && part < parts) {
                shares[static_cast<size_t>(blockIdx.y) * parts + part] = sum;
            }
        }
        __syncthreads();
    }
}
