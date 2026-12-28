// The kernels over rows for Blackwell.
//
// The pick in a cluster of blocks derives from Aether's `sampler_greedy.cuh`, and the write of the streams with the reads
// after it from its `streams.cu`, which are Basalt's files, under the MIT licences in `third_party/aether/LICENSE` and
// `third_party/basalt/LICENSE`.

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

// TODO: time a cluster for `norm_sums` too, whose block adds up a token's picked rows 1,024 values after another.
// Cluster (token) of `gridDim.x` blocks: write_and_read_streams in place, `written` being `streams`, to its bits. A block
// takes every gridDim.x-th step of the row from its own on, and the first one sums the squares of all in their order. A
// block's shared memory holds a float4 for each thread of each step of each read.
extern "C" __global__ void __launch_bounds__(32 * NORM_WARPS)
    write_and_read_in_cluster(const float* streams, float* written, const float* update, const float* beside,
                              const float* turns, int count, int n, const float* weights, const float* norm, float eps,
                              float* floats, __half* halves, uint8_t* plain, uint8_t* rotated,
                              const float* other_weights, const float* other_norm, float other_eps,
                              float* other_floats, __half* other_halves, uint8_t* other_plain,
                              uint8_t* other_rotated) {
    extern __shared__ __align__(16) float4 room[];
    __shared__ float shared_factors[2], shared_squares[2 * NORM_WARPS];
    float4* const sums = room;
    float *const factors = shared_factors, *const of_warps = shared_squares;
    Blackwell::cluster_arrive();
    by_streams(count, [&]<int MOST>(int count) {
        const int blocks = gridDim.x, place = blockIdx.x, threads = blockDim.x;
        const int first = threadIdx.x * NEIGHBOURS, stretch = threads * NEIGHBOURS;
        const int steps = (n + stretch - 1) / stretch, reads = other_weights == nullptr ? 1 : 2;
        const size_t token = blockIdx.y;
        const float *from = streams + token * count * n, *more = beside == nullptr ? nullptr : beside + token * n;
        float* to = written + token * count * n;
        const float* norms[2] = {norm, other_norm};
        const auto slot = [&](int read, int step) { return sums + (read * steps + step) * threads + threadIdx.x; };
        float turned_by[MOST][MOST + 1], by[2][MOST], ahead[2][NEIGHBOURS];
        load_turns<MOST>(turns, count, turned_by);
        load_weights<MOST>(weights, count, by[0]);
        load_weights<MOST>(other_weights, reads == 2 ? count : 0, by[1]);
#pragma unroll
        for (int read = 0; read < 2; ++read) {
            load_neighbours(norms[read], read < reads ? n : 0, first + place * stretch, ahead[read]);
        }
        for (int step = place; step < steps; step += blocks) {
            const int j = first + step * stretch;
            float summed[2][NEIGHBOURS] = {};
            if (j < n) {
                float turned[MOST][NEIGHBOURS];
                turn_streams<MOST>(from, to, update + token * n, more, turned_by, count, n, j, true, turned);
                add_streams<MOST>(turned, by[0], count, summed[0]);
                if (reads == 2) {
                    add_streams<MOST>(turned, by[1], count, summed[1]);
                }
            }
#pragma unroll
            for (int read = 0; read < 2; ++read) {
                if (read < reads) {
                    *slot(read, step) = {summed[read][0], summed[read][1], summed[read][2], summed[read][3]};
                }
            }
        }
        // The first block runs, so that it takes the others' sums.
        Blackwell::cluster_wait();
        if (place != 0) {
            for (int read = 0; read < reads; ++read) {
                for (int step = place; step < steps; step += blocks) {
                    *Blackwell::of_block(slot(read, step), 0) = *slot(read, step);
                }
            }
        }
        Blackwell::cluster_arrive();
        Blackwell::cluster_wait();
        if (place == 0) {
            const int lane = threadIdx.x % 32;
            for (int read = 0; read < reads; ++read) {
                float squares = 0.0f;
                for (int step = 0; step < steps; ++step) {
                    const float4 sum = *slot(read, step);
                    squares = fmaf(sum.x, sum.x, squares);
                    squares = fmaf(sum.y, sum.y, squares);
                    squares = fmaf(sum.z, sum.z, squares);
                    squares = fmaf(sum.w, sum.w, squares);
                }
                squares = warp_sum(squares);
                if (lane == 0) {
                    of_warps[read * NORM_WARPS + threadIdx.x / 32] = squares;
                }
            }
            // The warps' sums of both reads join behind one barrier, in the steps of last_sum.
            __syncthreads();
            for (int read = 0; read < reads; ++read) {
                float squares = of_warps[read * NORM_WARPS + lane % NORM_WARPS];
#pragma unroll
                for (int offset = NORM_WARPS / 2; offset > 0; offset /= 2) {
                    squares += __shfl_xor_sync(0xffffffffu, squares, offset);
                }
                const float factor = rsqrtf(squares / n + (read == 0 ? eps : other_eps));
                if (static_cast<int>(threadIdx.x) < blocks) {
                    *Blackwell::of_block(factors + read, threadIdx.x) = factor;
                }
            }
        }
        Blackwell::cluster_arrive();
        Blackwell::cluster_wait();
        for (int read = 0; read < reads; ++read) {
            const float factor = factors[read];
            for (int step = place; step < steps; step += blocks) {
                const int j = first + step * stretch;
                const float4 sum = *slot(read, step);
                float values[NEIGHBOURS] = {sum.x, sum.y, sum.z, sum.w}, scales[NEIGHBOURS];
                if (step != place) {
                    load_neighbours(norms[read], n, j, scales);
                }
#pragma unroll
                for (int k = 0; k < NEIGHBOURS; ++k) {
                    const float scale = step == place ? ahead[read][k] : scales[k];
                    values[k] = __fmul_rn(__fmul_rn(values[k], factor), scale);
                }
                if (read == 0) {
                    write_row(values, token, j, n, floats, halves, plain, rotated, nullptr);
                } else {
                    write_row(values, token, j, n, other_floats, other_halves, other_plain, other_rotated, nullptr);
                }
            }
        }
    });
}
