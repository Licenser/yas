// Multi-head latent attention: all heads of a token attend over keys they share, each a latent, which is its value too,
// and a part turned by the key's position.

#pragma once

#include <cstddef>
#include <cstdint>

#include "key_tiles.cuh"

// The dims of a latent, and of a key with its turned part.
constexpr int LATENT = 512, LATENT_KEY = LATENT + 64;

// The keys of a pass's tokens from position `start` on. Each token attends over the blocks of 2^`bits` rows of `keys` that
// its list of `stride` in `lists` names, as many as `counts` gives or it can fill, and then, where a block has several
// rows, over those of its own block up to its own; without lists over all rows up to its own; without `keys` over none.
// Where `together` is a row, the tokens share the first list, and that row takes the place of their own blocks' first.
// Then it attends over the last `reach` rows of `own` up to its own, which holds a ring of `ring` rows and, where
// `behind`, after it a row for each token of the pass.
struct LatentKeys {
    const uint16_t* keys;
    const unsigned* lists;
    const int* counts;
    int stride, bits, start, together;
    const uint16_t* own;
    int ring, behind, reach;

    // The rows of its own block that token `t` attends over beside those listed.
    __device__ __forceinline__ int first_beside(int t) const { return together >= 0 ? together : (start + t) >> bits << bits; }
    __device__ __forceinline__ int beside(int t) const { return bits > 0 ? start + t - first_beside(t) + 1 : 0; }
    __device__ __forceinline__ int listed(int t) const {
        const int seen = start + t + 1;
        if (keys == nullptr || lists == nullptr) {
            return keys == nullptr ? 0 : seen;
        }
        const int blocks = counts != nullptr ? counts[t] : min((seen - beside(t)) >> bits, stride);
        return (blocks << bits) + beside(t);
    }
    __device__ __forceinline__ int reached(int t) const { return min(reach, start + t + 1); }

    // Key `i` of token `t`, which attends over `listed` rows of `keys`.
    __device__ __forceinline__ const uint16_t* key(int t, int i, int listed) const {
        if (i < listed) {
            size_t row = i;
            if (lists != nullptr) {
                const int own_block = i - (listed - beside(t));
                const size_t list = together >= 0 ? 0 : static_cast<size_t>(t) * stride;
                row = own_block < 0 ? (static_cast<size_t>(lists[list + (i >> bits)]) << bits) +
                                          (i & ((1 << bits) - 1))
                                    : first_beside(t) + own_block;
            }
            return keys + row * LATENT_KEY;
        }
        const int before = reached(t) - 1 - (i - listed);
        const int row = behind && before <= t ? ring + t - before : (start + t - before) % ring;
        return own + static_cast<size_t>(row) * LATENT_KEY;
    }
};

// Block (token, HEADS heads, part), 8 threads a head: the heads of a token in `latents`, rows `head_stride` a head and
// `token_stride` a token apart, and in `turned`, a token's heads one after another, attend over the token's keys into
// its heads' rows of `out`. A head's sink, where `sinks` gives one, is the score of a key without a value. With `parts`, a
// block takes `part` keys and leaves its sums in its slots of `parts`, `most_parts` a head, for merge_latent, which adds
// the sinks.
// TODO: share a tile among the tokens that attend over the same keys: each reads up to 2.4 MB of its own.
// TODO: turn the queries while they load, in place of a launch of prepare_heads_f32 before it.
template <Architecture Arch, int HEADS>
__device__ __forceinline__ void attend_latent_block(const Written& out, const float* latents, int head_stride,
                                                    int token_stride, const float* turned, const LatentKeys& keys,
                                                    int heads, const float* sinks, float scale, float* parts, int part,
                                                    int most_parts) {
    using A = TileAttention<Arch, HEADS, LATENT_KEY>;
    extern __shared__ __align__(16) float sm[];
    A a(sm);
    const int blocks = heads / HEADS, t = blockIdx.x / blocks, h0 = blockIdx.x % blocks * HEADS;
    const bool split = parts != nullptr;
    const int skip = split ? blockIdx.y * part : 0, listed = keys.listed(t);
    const int left = listed + keys.reached(t) - skip, n = split ? min(left, part) : left;
    if (n <= 0) {
        return;
    }
    const auto tile = [&](int j) { return a.ks + j % A::TILES * A::T * LATENT_KEY; };
    // The thread's keys of a tile.
    struct Found {
        const uint16_t* at[A::EACH];
    };
    const int own = a.tid >> 3;
    const auto find = [&](int j) {
        Found found;
#pragma unroll
        for (int e = 0; e < A::EACH; e++) {
            const int i = j * A::T + own + HEADS * e;
            found.at[e] = i < n ? keys.key(t, skip + i, listed) : keys.keys;
        }
        return found;
    };
    const auto load = [&](int j, const Found& found) {
#pragma unroll
        for (int e = 0; e < A::EACH; e++) {
            const int row = own + HEADS * e;
            a.copy_key(tile(j), row, found.at[e] + 8 * (a.tid & 7), j * A::T + row < n);
        }
        Arch::copies_grouped();
    };
    // A tile is found while the one before it loads, and in a ring loads while the one before it is attended over.
    Found ahead = find(0);
    if constexpr (A::TILES > 1) {
        load(0, ahead);
        ahead = find(1);
    }
    const size_t head = h0 + own;
    const float* latent = latents + (head * head_stride + static_cast<size_t>(t) * token_stride) * LATENT;
    const float* rest = turned + (static_cast<size_t>(t) * heads + head) * (LATENT_KEY - LATENT);
    typename A::Query v;
#pragma unroll
    for (int i = 0; i < LATENT_KEY / 32; i++) {
        const float* run = i < LATENT / 32 ? latent + 32 * i : rest + 32 * i - LATENT;
        v[i] = *reinterpret_cast<const float4*>(run + 4 * (a.tid & 7));
    }
    typename A::Queries q;
    a.hold_queries(v, scale, tile(A::TILES - 1), q);
    __syncthreads();
    if constexpr (A::TILES > 1) {
        load(1, ahead);
        ahead = find(2);
        Arch::template copies_pending<1>();
        __syncthreads();
    }
    typename A::Sums acc = {};
    float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {}, s[4];
    if (sinks != nullptr && !split) {
        // Each lane holds its heads' maxima, and the first of a head's lanes the sink's weight, one at its own score.
#pragma unroll
        for (int i = 0; i < 2; i++) {
            mx[i] = sinks[h0 + 16 * a.half + a.g + 8 * i];
            sum[i] = a.quarter == 0 && a.tq == 0 ? 1.0f : 0.0f;
        }
    }
#pragma unroll 1
    for (int j = 0; j * A::T < n; j++) {
        if constexpr (A::TILES == 1) {
            load(j, ahead);
            ahead = find(j + 1);
            __syncthreads();
        }
        a.score(tile(j), q, n - j * A::T, s);
        __syncthreads();
        a.softmax(s, mx, sum);
        __syncthreads();
        a.add_values(tile(j), acc);
        Arch::template copies_pending<0>();
        __syncthreads();
        if constexpr (A::TILES > 1) {
            load(j + 2, ahead);
            ahead = find(j + 3);
        }
    }
    a.gather_sums(sum);
    __syncthreads();
    if (split) {
        a.store_part(parts, t, h0, heads, most_parts, mx, acc);
    } else {
        a.store(HeadGroups{{out.at}, heads, out.half}, t, h0, nullptr, A::D, false, acc);
    }
}

// The heads' rows of `width` values in `rows`, `head_stride` rows a head and `token_stride` a token apart, each value times
// the sigmoid of its own in `gates`, into `out`: there as in `gates` a token's heads one after another. A thread a value.
extern "C" __global__ void gate_heads(const float* rows, int head_stride, int token_stride, const float* gates,
                                      float* out, int tokens, int heads, int width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, row = i / width;
    if (row >= static_cast<size_t>(tokens) * heads) {
        return;
    }
    const size_t from = row % heads * head_stride + row / heads * token_stride;
    out[i] = rows[from * width + i % width] * sigmoid(gates[i]);
}

#define ATTEND_LATENT_OF(Arch, name, HEADS)                                                                      \
    extern "C" __global__ void __launch_bounds__(HEADS * 8, 1)                                                   \
        name(Written out, const float* latents, int head_stride, int token_stride, const float* turned,          \
             const uint16_t* keys, const unsigned* lists, const int* counts, int stride, int bits, int start,    \
             int together, const uint16_t* own, int ring, int behind, int reach, int heads, const float* sinks, float scale,   \
             float* parts, int part, int most_parts) {                                                           \
        const LatentKeys all{keys, lists, counts, stride, bits, start, together, own, ring, behind, reach};                \
        attend_latent_block<Arch, HEADS>(out, latents, head_stride, token_stride, turned, all, heads, sinks,     \
                                         scale, parts, part, most_parts);                                        \
    }

// The kernels on the tensor cores of `Arch`: attend_latent with 32 heads a block and with 16, and merge_latent, block
// (token, eight heads, 32 dims): the softmax of the head's sink and its parts in order, into its row of `out` and, given
// `rows`, into its plain int8 row there.
#define ATTEND_LATENT(Arch)                                                                                      \
    ATTEND_LATENT_OF(Arch, attend_latent, 32)                                                                    \
    ATTEND_LATENT_OF(Arch, attend_latent_few, 16)                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                            \
        merge_latent(Written out, const float* parts, int part, int most_parts, const uint16_t* keys,            \
                     const unsigned* lists, const int* counts, int stride, int bits, int start, int together,    \
                     int reach, int heads, const float* sinks, uint8_t* rows) {                                  \
        const LatentKeys all{keys, lists, counts, stride, bits, start, together, nullptr, 0, 0, reach};          \
        attend_merge_block<Arch>(                                                                                \
            HeadGroups{{out.at}, heads, out.half}, parts,                                                        \
            [&](int token) { return all.listed(token) + all.reached(token); }, part, most_parts,                 \
            [&](int head) { return sinks != nullptr ? sinks[head] : -INFINITY; }, nullptr, heads, LATENT, 0, 0,  \
            rows, LATENT);                                                                                       \
    }
