// DeepSeek-V4.1's own kernels: the hyper-connections that carry its residual streams, and the Engram.

#include <cstddef>

// The copies of a token's residual stream.
constexpr int COPIES = 4;
// A token's coefficients: COPIES pre, COPIES post, then comb by source copy and target copy.
constexpr int COEFFICIENTS = (2 + COPIES) * COPIES;

// The sum of `value` over the warp's lanes, in every lane.
__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// The sum of `value` over a block of whole warps, in every thread.
__device__ float block_sum(float value) {
    __shared__ float partial[32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    value = warp_sum(value);
    if (lane == 0) {
        partial[warp] = value;
    }
    __syncthreads();
    value = warp_sum(lane < static_cast<int>(blockDim.x / 32) ? partial[lane] : 0.0f);
    // The next sum may overwrite `partial` only once every thread has read it.
    __syncthreads();
    return value;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// What a hyper-connection adds to its projected values: a scale for pre, post and comb, and a base
// value for each coefficient.
struct HyperConstants {
    float scale[3];
    float base[COEFFICIENTS];
};

// Turns each token's projected values in `m` into its coefficients, in place, after scaling them by
// its `inverse_rms`: gates for pre and post, and comb made doubly stochastic by Sinkhorn's
// normalizations. Sixteen threads a token; thread `target + COPIES * source` holds that comb value.
extern "C" __global__ void hyper_coefficients(float* m, const float* inverse_rms, const HyperConstants k, float eps,
                                              int iterations, int tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, j = i % 16;
    const size_t token = i / 16;
    const bool on = token < static_cast<size_t>(tokens);
    float* x = m + token * COEFFICIENTS;
    const float r = on ? inverse_rms[token] : 1.0f;
    if (on && j < COPIES) {
        x[j] = sigmoid(x[j] * r * k.scale[0] + k.base[j]) + eps;
    } else if (on && j < 2 * COPIES) {
        x[j] = 2.0f * sigmoid(x[j] * r * k.scale[1] + k.base[j]);
    }
    const int at = 2 * COPIES + j;
    float c = on ? x[at] * r * k.scale[2] + k.base[at] : 0.0f;
    // Lanes 1 and 2 apart share a source, lanes 4 and 8 apart a target.
    auto sum = [](float v, int near, int far) {
        v += __shfl_xor_sync(0xffffffffu, v, near);
        return v + __shfl_xor_sync(0xffffffffu, v, far);
    };
    float most = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
    c = expf(c - most);
    c = c / sum(c, 1, 2) + eps;
    for (int round = 0; round < iterations; ++round) {
        if (round > 0) {
            c /= sum(c, 1, 2) + eps;
        }
        c /= sum(c, 4, 8) + eps;
    }
    if (on) {
        x[at] = c;
    }
}

// For token blockIdx.x: adds its sublayer output `f` to its streams `x` as its coefficients `c`
// give, unless `f` is null; collapses the streams by `c`'s pre into `out`, normed and scaled by
// `weight`; and writes one over the streams' root mean square to `inverse_rms`. `n` floats of
// shared memory.
extern "C" __global__ void hyper_post_collapse(const float* f, float* x, const float* c, const float* weight,
                                               float* out, float* inverse_rms, int n, float eps) {
    extern __shared__ float collapsed[];
    const size_t token = blockIdx.x;
    float k[COEFFICIENTS];
#pragma unroll
    for (int i = 0; i < COEFFICIENTS; ++i) {
        k[i] = c[token * COEFFICIENTS + i];
    }
    float* streams = x + token * COPIES * n;
    float streams_squares = 0.0f, collapsed_squares = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float r[COPIES];
#pragma unroll
        for (int s = 0; s < COPIES; ++s) {
            r[s] = streams[s * n + j];
        }
        if (f != nullptr) {
            const float out_j = f[token * n + j];
            float mixed[COPIES];
#pragma unroll
            for (int target = 0; target < COPIES; ++target) {
                mixed[target] = out_j * k[COPIES + target];
#pragma unroll
                for (int source = 0; source < COPIES; ++source) {
                    mixed[target] += r[source] * k[2 * COPIES + COPIES * source + target];
                }
            }
#pragma unroll
            for (int s = 0; s < COPIES; ++s) {
                r[s] = mixed[s];
                streams[s * n + j] = r[s];
            }
        }
        float a = 0.0f;
#pragma unroll
        for (int s = 0; s < COPIES; ++s) {
            a += r[s] * k[s];
            streams_squares += r[s] * r[s];
        }
        collapsed[j] = a;
        collapsed_squares += a * a;
    }
    const float collapsed_scale = rsqrtf(block_sum(collapsed_squares) / static_cast<float>(n) + eps);
    const float streams_scale = rsqrtf(block_sum(streams_squares) / static_cast<float>(COPIES * n) + eps);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        out[token * n + j] = weight[j] * (collapsed[j] * collapsed_scale);
    }
    if (threadIdx.x == 0) {
        inverse_rms[token] = streams_scale;
    }
}

// Block (copy, token): adds the token's Engram value, the last `n` of its `(COPIES + 1) n` floats
// in `kv`, to that copy of its streams `x`, gated by how far the copy matches the copy's key.
extern "C" __global__ void engram_gate(float* x, const float* kv, const float* weight, int n, float eps,
                                       float scale) {
    const int copy = blockIdx.x;
    const size_t token = blockIdx.y;
    float* stream = x + (token * COPIES + copy) * n;
    const float* key = kv + token * (COPIES + 1) * n + static_cast<size_t>(copy) * n;
    const float* w = weight + static_cast<size_t>(copy) * n;
    float stream_squares = 0.0f, key_squares = 0.0f, matched = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float s = stream[j], k = key[j];
        stream_squares += s * s;
        key_squares += k * k;
        matched += s * w[j] * k;
    }
    stream_squares = block_sum(stream_squares);
    key_squares = block_sum(key_squares);
    matched = block_sum(matched);
    const float similarity = matched * rsqrtf(stream_squares / n + eps) * rsqrtf(key_squares / n + eps) * scale;
    const float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(similarity), 1e-6f)), similarity));
    const float* value = kv + token * (COPIES + 1) * n + static_cast<size_t>(COPIES) * n;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        stream[j] += gate * value[j];
    }
}
