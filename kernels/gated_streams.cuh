// Hyper-connections without a mixing matrix: a sublayer reads the sum of a token's residual streams by a gate for each,
// and each stream takes its output by another, all made of the streams that it reads.

#pragma once

#include "rows.cuh"
#include "stream_parts.cuh"

// A connection's gates: COPIES that read, then COPIES that write.
constexpr int GATES = 2 * COPIES;

// The sums a part of a token's columns gives: the products of each stream with itself, then with each one after it, then
// of the streams with each row of the projection.
constexpr int STREAM_PRODUCTS = COPIES * (COPIES + 1) / 2, GATE_SUMS = STREAM_PRODUCTS + GATES;

// What turns a connection's projected values into its gates: a scale for those that read and those that write, a base
// for each, the most that a stream takes of an output, and what is added to each gate.
struct StreamGates {
    float scale[2];
    float base[GATES];
    float magnitude, least;
};

// `body` for each two different streams, with the place of their product among a part's sums.
__device__ __forceinline__ void each_pair(const auto& body) {
    int at = COPIES;
#pragma unroll
    for (int a = 0; a < COPIES; ++a) {
#pragma unroll
        for (int b = a + 1; b < COPIES; ++b) {
            body(at++, a, b);
        }
    }
}

// Blocks and threads as in stream_parts: adds each token's row of `f`, unless null, to its streams `x` by its COPIES
// gates of `writes`, and leaves their GATE_SUMS sums in `parts` for gate_streams, by the `rows` rows of `project`: GATES,
// or COPIES where nothing is written; without `project` it only writes the streams.
extern "C" __global__ void __launch_bounds__(STREAM_WARPS * 32, 3)
    gate_parts(const float* __restrict__ f, float* __restrict__ x, const float* __restrict__ writes,
               const float* __restrict__ project, int rows, float* __restrict__ parts, int n, int tokens, int run) {
    const int sums = project != nullptr ? GATE_SUMS : 0;
    const auto turn = [](const float* k, float added, float(&r)[COPIES]) {
#pragma unroll
        for (int s = 0; s < COPIES; ++s) {
            r[s] = fmaf(k[s], added, r[s]);
        }
    };
    stream_parts<COPIES, GATES>(f, x, writes, project, rows, parts, n, tokens, run, sums, turn,
        [&](int, int, const float*, const float(&r)[COPIES], const float(&w)[GATES][COPIES], float* partial) {
            if (project == nullptr) {
                return;
            }
            float v[32] = {};
#pragma unroll
            for (int s = 0; s < COPIES; ++s) {
                v[s] = r[s] * r[s];
            }
            each_pair([&](int at, int a, int b) { v[at] = r[a] * r[b]; });
#pragma unroll
            for (int i = 0; i < GATES; ++i) {
                v[STREAM_PRODUCTS + i] = projected(w[i], r);
            }
            partial[threadIdx.x % 32] = warp_sums(v);
        });
}

// Block (stretch, token) of 256 threads, a thread four neighbours of the row: turns the token's `count` parts in `parts`
// into its connection's gates, sums its streams of `n` floats in `x` by those that read, and norms the sum by the `n`
// floats of `norm` as norm_rows does; the row goes where write_row writes it, the gates that write into `writes`, unless
// null. The sum's squares follow from the streams' products, so that a block needs no other's.
extern "C" __global__ void __launch_bounds__(256)
    gate_streams(const float* __restrict__ parts, int count, const float* __restrict__ x,
                 const __grid_constant__ StreamGates by, float streams_eps, const float* __restrict__ norm, float eps,
                 int n, float* __restrict__ writes, float* floats, __half* halves, uint8_t* plain, uint8_t* rotated) {
    __shared__ float sums[GATE_SUMS], gates[GATES];
    static_assert(GATE_SUMS * 8 <= 256, "eight threads a sum");
    const size_t token = blockIdx.y;
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) * NEIGHBOURS;
    // The columns load beside the parts.
    float held[COPIES][NEIGHBOURS], scales[NEIGHBOURS];
    load_streams<COPIES>(x + token * COPIES * n, COPIES, n, j, held);
    load_neighbours(norm, n, j, scales);
    const float total = parts_sum(parts + token * count * GATE_SUMS, count, GATE_SUMS, GATE_SUMS);
    if (threadIdx.x < 8 * GATE_SUMS && threadIdx.x % 8 == 0) {
        sums[threadIdx.x / 8] = total;
    }
    __syncthreads();
    if (threadIdx.x < GATES) {
        const int i = threadIdx.x, kind = i / COPIES;
        const float squares = sums[0] + sums[1] + sums[2] + sums[3];
        const float factor = rsqrtf(squares / static_cast<float>(COPIES * n) + streams_eps);
        const float open = sigmoid(sums[STREAM_PRODUCTS + i] * factor * by.scale[kind] + by.base[i]);
        gates[i] = (kind == 0 ? open : by.magnitude * open) + by.least;
        if (writes != nullptr && kind == 1 && blockIdx.x == 0) {
            writes[token * COPIES + i - COPIES] = gates[i];
        }
    }
    __syncthreads();
    float reads[COPIES], squares = 0.0f;
#pragma unroll
    for (int s = 0; s < COPIES; ++s) {
        reads[s] = gates[s];
        squares = fmaf(reads[s] * reads[s], sums[s], squares);
    }
    each_pair([&](int at, int a, int b) { squares = fmaf(2.0f * reads[a] * reads[b], sums[at], squares); });
    const float factor = rsqrtf(fmaxf(squares, 0.0f) / n + eps);
    float values[NEIGHBOURS] = {};
    add_streams<COPIES>(held, reads, COPIES, values);
#pragma unroll
    for (int k = 0; k < NEIGHBOURS; ++k) {
        values[k] = __fmul_rn(__fmul_rn(values[k], factor), scales[k]);
    }
    write_row(values, token, j, n, floats, halves, plain, rotated, nullptr);
}
