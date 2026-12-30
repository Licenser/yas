// Attention over grouped heads 256 wide, its heads made ready and the rows it reads: the kernels every architecture
// runs, and the template of the attention on the tensor cores, which each architecture's file instantiates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "architecture.cuh"
#include "halves.cuh"
#include "int8.cuh"
#include "reduce.cuh"

// The values of a head in 8 bits that share a scale.
constexpr int SCALED = 32;

// The bytes of a head of `dim` values in 8 bits: a signed byte each, then the f16 scale of every SCALED of them.
__device__ constexpr size_t head_bytes(int dim) { return dim + dim / SCALED * sizeof(__half); }

// Where a head goes in f16 or f32, value by value.
template <typename T>
struct HeadOut {
    T* at;

    __device__ __forceinline__ void put(int, int d, float v) const {
        if constexpr (sizeof(T) == 2) {
            at[d] = __float2half_rn(v);
        } else {
            at[d] = v;
        }
    }
};

// Where a head goes in 8 bits, as head_bytes lays it out.
template <>
struct HeadOut<uint8_t> {
    uint8_t* at;

    // A warp, whose lanes put the SCALED values of a group: writes `v` as value `d` of `dim`.
    __device__ __forceinline__ void put(int dim, int d, float v) const {
        const __half scale = __float2half_rn(warp_max(fabsf(v)) / 127.0f);
        const float step = __half2float(scale);
        const int level = step == 0.0f ? 0 : max(-127, min(127, __float2int_rn(v / step)));
        at[d] = static_cast<uint8_t>(level);
        if (d % SCALED == 0) {
            reinterpret_cast<__half*>(at + dim)[d / SCALED] = scale;
        }
    }
};

// Where a head's token stands: at `position`, or where `place` holds its time, its row and its column, by which the first
// `in_turn` pairs turn in turn and the others by its time.
struct Stand {
    float position;
    const unsigned* place;
    int in_turn;

    __device__ __forceinline__ float of(int pair) const {
        return place == nullptr ? position : static_cast<float>(place[pair < in_turn ? pair % 3 : 0]);
    }
};

// A warp: writes the head of `head_dim` values `in` gives to `out`, scaled to a root mean square of one and by
// `weight` unless it is null, `rope_dim` of its values turned by `stand`: where `pairs` is 0 the first, halves
// `rope_dim / 2` apart, else neighbours, the first where it is 1 and the last where it is 2.
template <typename Out, typename In>
__device__ __forceinline__ void prepare_head(In in, HeadOut<Out> out, const float* weight, int head_dim, int rope_dim,
                                             int pairs, float base, Stand stand, float eps) {
    const int lane = threadIdx.x % 32, each = head_dim / 32, first = pairs == 2 ? head_dim - rope_dim : 0;
    const bool adjacent = pairs != 0;
    float scale = 1.0f;
    if (weight != nullptr) {
        float squares = 0.0f;
        for (int k = 0; k < each; ++k) {
            const float v = in(lane + 32 * k);
            squares += v * v;
        }
        scale = rsqrtf(warp_sum(squares) / head_dim + eps);
    }
    auto value = [&](int d) { return in(d) * scale * (weight != nullptr ? weight[d] : 1.0f); };
    const int half = rope_dim / 2;
    // The lane that turns a pair has the places of both its values where they lie whole warps apart.
    const bool both = !adjacent && half % 32 == 0;
    for (int d = lane; d < head_dim; d += 32) {
        if (both && d >= half && d < rope_dim) {
            continue;
        }
        float v, second = 0.0f;
        if (d >= first && d < first + rope_dim) {
            const int pair = adjacent ? (d - first) / 2 : d % half;
            const int one = adjacent ? first + 2 * pair : pair, other = one + (adjacent ? 1 : half);
            const float theta = stand.of(pair) * powf(base, -2.0f * pair / rope_dim);
            float sin, cos;
            sincosf(theta, &sin, &cos);
            const float a = value(one), b = value(other);
            second = a * sin + b * cos;
            v = d == one ? a * cos - b * sin : second;
        } else {
            v = value(d);
        }
        out.put(head_dim, d, v);
        if (both && d < half) {
            out.put(head_dim, d + half, second);
        }
    }
}

// Block (token, some of its heads), a warp a head: copies each of the token's `heads` heads of `head_dim` values from
// `from`, a head every `from_stride` floats from `from_offset` on and a token every `from_heads` of those, into `to`
// from row `first_row + token` on, a head every `to_stride`, prepared as prepare_head says for the token's own of
// `places`, or where that is null for the position `step` past that of the token before it, the first at `start`.
template <typename Out>
__device__ __forceinline__ void prepare_heads_into(const float* __restrict__ from, int from_stride, int from_offset,
                                                   int from_heads, const float* __restrict__ weight, Out* to,
                                                   int to_stride, int heads, int head_dim, int rope_dim, int pairs,
                                                   float base, int first_row, int start, int step,
                                                   const unsigned* __restrict__ places, int in_turn, float eps) {
    const int token = blockIdx.x, warps = blockDim.x / 32;
    const Stand stand{static_cast<float>(start + token * step), places == nullptr ? nullptr : places + 3 * token, in_turn};
    for (int head = blockIdx.y * warps + threadIdx.x / 32; head < heads; head += gridDim.y * warps) {
        const float* in = from + static_cast<size_t>(token) * from_heads * from_stride + head * from_stride +
                          from_offset;
        const HeadOut<Out> out{to + (static_cast<size_t>(first_row + token) * heads + head) * to_stride};
        prepare_head([&](int d) { return in[d]; }, out, weight, head_dim, rope_dim, pairs, base, stand, eps);
    }
}

extern "C" __global__ void prepare_heads(const float* __restrict__ from, int from_stride, int from_offset,
                                         int from_heads, const float* __restrict__ weight, __half* __restrict__ to,
                                         int to_stride, int heads, int head_dim, int rope_dim, int pairs, float base,
                                         int first_row, int start, int step, const unsigned* __restrict__ places,
                                         int in_turn, float eps) {
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, to, to_stride, heads, head_dim, rope_dim,
                       pairs, base, first_row, start, step, places, in_turn, eps);
}

extern "C" __global__ void prepare_heads_f32(const float* __restrict__ from, int from_stride, int from_offset,
                                             int from_heads, const float* __restrict__ weight, float* __restrict__ to,
                                             int to_stride, int heads, int head_dim, int rope_dim, int pairs,
                                             float base, int first_row, int start, int step,
                                             const unsigned* __restrict__ places, int in_turn, float eps) {
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, to, to_stride, heads, head_dim, rope_dim,
                       pairs, base, first_row, start, step, places, in_turn, eps);
}

extern "C" __global__ void prepare_heads_bytes(const float* __restrict__ from, int from_stride, int from_offset,
                                               int from_heads, const float* __restrict__ weight,
                                               uint8_t* __restrict__ to, int to_stride, int heads, int head_dim,
                                               int rope_dim, int pairs, float base, int first_row, int start,
                                               int step, const unsigned* __restrict__ places, int in_turn, float eps) {
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, to, to_stride, heads, head_dim, rope_dim,
                       pairs, base, first_row, start, step, places, in_turn, eps);
}

// Block (block of keys), a warp: the pooled index key of block `first + blockIdx.x` into its row of `out`: the mean of
// its `ratio` rows of `head_dim` f16 in `raw`, which starts with block `first`, prepared as prepare_head says for the
// block's own of `places`, or where that is null for its first position, that of block `first` being `start`.
// TODO: load a value's rows at once, here and in prepare_head: 3.7 us less a layer at 4 tokens on an A40.
extern "C" __global__ void pool_blocks(const __half* __restrict__ raw, const float* __restrict__ weight,
                                       float* __restrict__ out, int head_dim, int ratio, int first, int rope_dim,
                                       int pairs, float base, int start, const unsigned* __restrict__ places,
                                       int in_turn, float eps) {
    const int block = first + blockIdx.x;
    const Stand stand{static_cast<float>(start + static_cast<int>(blockIdx.x) * ratio),
                      places == nullptr ? nullptr : places + 3 * blockIdx.x, in_turn};
    const __half* rows = raw + static_cast<size_t>(blockIdx.x) * ratio * head_dim;
    const float share = 1.0f / ratio;
    auto mean = [&](int d) {
        float sum = 0.0f;
        for (int r = 0; r < ratio; ++r) {
            sum += __half2float(rows[r * head_dim + d]);
        }
        return sum * share;
    };
    prepare_head(mean, HeadOut<float>{out + static_cast<size_t>(block) * head_dim}, weight, head_dim, rope_dim,
                 pairs, base, stand, eps);
}

// The width of the heads attend_groups takes, and a block's keys a tile, warps and queries: 16 rows of the products a
// warp.
constexpr int GROUP_DIM = 256, GROUP_KEYS = 32, GROUP_WARPS = 4, GROUP_QUERIES = 16 * GROUP_WARPS;

// Rows a bit of a mask stands for, as a byte covers a tile of GROUP_KEYS rows, and the tokens whose bytes are read at
// once.
constexpr int MASK_BLOCK = GROUP_KEYS / 8, MASK_TOKENS = 8;

// Block (slot of `stride`), a thread a tile of GROUP_KEYS rows: the token's byte of each tile of its mask, a byte a
// tile and token, `stride` tokens a tile; a bit stands for MASK_BLOCK rows, set where they are of a block of
// `bits_per * MASK_BLOCK` rows that the token picks, its `counts[token]` picks in key order, or does not see whole yet. A
// slot past the tokens takes the last token's.
extern "C" __global__ void pick_mask(const unsigned* __restrict__ picks, const int* __restrict__ counts, int k,
                                     uint8_t* __restrict__ mask, int stride, int tiles, int tokens, int start,
                                     int bits_per) {
    constexpr int PER = GROUP_KEYS / MASK_BLOCK;
    const int token = min(static_cast<int>(blockIdx.x), tokens - 1), count = counts[token];
    const unsigned* row = picks + static_cast<size_t>(token) * k;
    const int open = (start + token + 1) / (MASK_BLOCK * bits_per) * bits_per;
    for (int tile = threadIdx.x; tile < tiles; tile += blockDim.x) {
        const int first = tile * PER;
        int lo = 0, hi = count;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (static_cast<int>(row[mid] + 1) * bits_per <= first) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        unsigned bits = 0;
        for (int i = lo; i < count && static_cast<int>(row[i]) * bits_per < first + PER; ++i) {
            const int from = row[i] * bits_per;
            for (int b = max(first, from); b < min(first + PER, from + bits_per); ++b) {
                bits |= 1u << (b - first);
            }
        }
        for (int b = max(first, open); b < first + PER; ++b) {
            bits |= 1u << (b - first);
        }
        mask[static_cast<size_t>(tile) * stride + blockIdx.x] = static_cast<uint8_t>(bits);
    }
}

// The rows a tile of attend_shared holds, and the blocks of MASK_BLOCK that makes: more blocks than one run beside each
// other in the shared memory saved.
constexpr int SHARED_KEYS = 16, SHARED_BLOCKS = SHARED_KEYS / MASK_BLOCK;

// Whether a multiprocessor has the shared memory for `count` blocks beside each other of `rows` rows of a head each.
template <Architecture Arch>
__device__ constexpr bool fit_beside(int count, int rows) {
    return count * rows * GROUP_DIM * static_cast<int>(sizeof(uint16_t)) <= Arch::SHARED_MEMORY;
}

// The blocks of MASK_BLOCK rows that each `per` tokens attend over together: unit u's `counts[u]` entries from
// `lists + u * most` on, filled up to whole tiles. An entry holds a block's number, and from bit SHARED_TOKENS on a bit
// for each of the tokens that attends over it.
constexpr int SHARED_TOKENS = 24;
struct SharedBlocks {
    const unsigned* lists;
    const int* counts;
    int most, per;
};

// Block (unit of `per` tokens, at most 8) of 8 warps, a thread a tile of the mask: the blocks up to its own that any
// of the unit's tokens picks in `mask`, in order, as SharedBlocks says.
extern "C" __global__ void __launch_bounds__(256) share_blocks(const uint8_t* __restrict__ mask, int mask_stride,
                                                               int tiles, int tokens, int start, int per,
                                                               unsigned* __restrict__ lists,
                                                               int* __restrict__ counts, int most) {
    __shared__ int found[8];
    const int unit = blockIdx.x, t0 = unit * per, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    unsigned* list = lists + static_cast<size_t>(unit) * most;
    int listed = 0;
    for (int from = 0; from < tiles; from += 256) {
        const int tile = from + tid;
        unsigned bits[8] = {}, any = 0;
        if (tile < tiles) {
            const uint8_t* row = mask + static_cast<size_t>(tile) * mask_stride + t0;
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < per && t0 + t < tokens) {
                    // The token's own block is the last it sees.
                    const int own = (start + t0 + t) / MASK_BLOCK - 8 * tile;
                    bits[t] = own < 0 ? 0u : row[t] & (own >= 7 ? 0xffu : (2u << own) - 1u);
                    any |= bits[t];
                }
            }
        }
        const int mine = __popc(any);
        int upto = mine;
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const int before = __shfl_up_sync(0xffffffffu, upto, offset);
            upto += lane >= offset ? before : 0;
        }
        if (lane == 31) {
            found[warp] = upto;
        }
        __syncthreads();
        int at = listed + upto - mine;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            at += w < warp ? found[w] : 0;
            listed += found[w];
        }
        for (; any != 0; any &= any - 1) {
            const int bit = __ffs(any) - 1;
            unsigned entry = static_cast<unsigned>(8 * tile + bit);
#pragma unroll
            for (int t = 0; t < 8; t++) {
                entry |= (bits[t] >> bit & 1u) << (SHARED_TOKENS + t);
            }
            list[at++] = entry;
        }
        __syncthreads();
    }
    // Entries that no token attends over fill the last tile.
    if (tid < (SHARED_BLOCKS - listed % SHARED_BLOCKS) % SHARED_BLOCKS) {
        list[listed + tid] = 0;
    }
    if (tid == 0) {
        counts[unit] = listed;
    }
}

// The rows that the token at `position` attends over: all up to its own or, where it picks blocks of `block_rows` rows,
// those of its `picked` ones and of the block it does not see whole yet.
__device__ __forceinline__ int rows_of(int position, bool picks, int picked, int block_rows) {
    return picks ? picked * block_rows + (position + 1) % block_rows : position + 1;
}

// The blocks that the token at `position` picks: as many as `counts` says, or those it sees whole up to `slots`.
__device__ __forceinline__ int picks_of(int token, int position, const int* counts, int slots, int block_rows) {
    return counts != nullptr ? counts[token] : min((position + 1) / block_rows, slots);
}

// The rows of a part where a token alone splits its `rows` in at most `splits`.
__device__ __forceinline__ int part_alone(int rows, int splits) {
    return ((rows + splits - 1) / splits + GROUP_KEYS - 1) / GROUP_KEYS * GROUP_KEYS;
}

// Chunk c of 8 halves of row r of a tile of rows GROUP_DIM wide, swizzled so that 8 rows at one chunk fall in distinct
// banks.
__device__ __forceinline__ int chunk_at(int r, int c) { return r * GROUP_DIM + 8 * (c ^ (r & 7)); }

// Heads GROUP_DIM wide in f16, copied to shared memory while the block works on.
struct HalfHeads {
    using Stored = __half;
    const __half* at;

    // Starts to copy chunk `c` of 8 values of head `head` to `to`, zeros unless `in`.
    template <Architecture Arch>
    __device__ __forceinline__ void copy(void* to, size_t head, int c, bool in) const {
        Arch::copy_16(to, at + head * GROUP_DIM + 8 * c, in ? 16 : 0);
    }
};

// Heads GROUP_DIM wide in 8 bits, as head_bytes lays them out, brought to f16 on the way to shared memory.
struct ByteHeads {
    using Stored = uint8_t;
    const uint8_t* at;

    // Writes chunk `c` of 8 values of head `head` to `to`, zeros unless `in`.
    template <Architecture Arch>
    __device__ __forceinline__ void copy(void* to, size_t head, int c, bool in) const {
        const uint8_t* from = at + head * head_bytes(GROUP_DIM);
        const uint2 levels = *reinterpret_cast<const uint2*>(from + 8 * c);
        const __half scale = reinterpret_cast<const __half*>(from + GROUP_DIM)[8 * c / SCALED];
        const __half2 step = __half2half2(in ? scale : __ushort_as_half(0));
        // Two bytes at once: each, 128 up, is the low byte of a half from 1024 on.
        const auto pair = [&](uint32_t word, uint32_t bytes) {
            const uint32_t raised = __byte_perm(word ^ 0x80808080u, 0x64u, bytes);
            const __half2 levels = __hsub2(*reinterpret_cast<const __half2*>(&raised), __floats2half2_rn(1152.0f, 1152.0f));
            const __half2 values = __hmul2(levels, step);
            return *reinterpret_cast<const uint32_t*>(&values);
        };
        *static_cast<uint4*>(to) = make_uint4(pair(levels.x, 0x4140), pair(levels.x, 0x4342),
                                              pair(levels.y, 0x4140), pair(levels.y, 0x4342));
    }
};

// A warp's lanes of an attention's row `i` of the two each holds: leaves the 8 dims from `8 * (first + j)` on of
// each column j of `o` for head `at` of the pass. Without a `slot` they go to `out`, over `sum` and gated by the
// sigmoid of the head's gate where there are `gates`; else to that slot of a part, after `most` and `sum`.
template <int COLUMNS>
__device__ __forceinline__ void leave_head(const float (&o)[COLUMNS][4], int i, int first, float most, float sum,
                                           size_t at, const float* gates, int gate_stride, int gate_offset, Written out,
                                           float* slot) {
    const int tq = threadIdx.x & 3;
    if (slot == nullptr) {
        const float inverse = 1.0f / sum;
        const float* gate = gates != nullptr ? gates + at * gate_stride + gate_offset : nullptr;
        const size_t to = at * GROUP_DIM;
#pragma unroll
        for (int j = 0; j < COLUMNS; j++) {
            const int d = 8 * (first + j) + 2 * tq;
            if (gate != nullptr) {
                const float2 gd = *reinterpret_cast<const float2*>(gate + d);
                out.put_pair(to + d, o[j][2 * i] * inverse * sigmoid(gd.x), o[j][2 * i + 1] * inverse * sigmoid(gd.y));
            } else {
                out.put_pair(to + d, o[j][2 * i] * inverse, o[j][2 * i + 1] * inverse);
            }
        }
    } else {
        if (first == 0 && tq == 0) {
            slot[0] = most;
            slot[1] = sum;
        }
#pragma unroll
        for (int j = 0; j < COLUMNS; j++) {
            *reinterpret_cast<float2*>(slot + 2 + 8 * (first + j) + 2 * tq) = make_float2(o[j][2 * i], o[j][2 * i + 1]);
        }
    }
}

// Block (GROUP_QUERIES queries, key head, split) of 4 warps, the last tokens first: attention on the tensor cores, f16
// in, f32 sums, over keys and values as `Heads` holds them. A key head's queries are those of its `group` query heads, token by token, so a block may start and
// end between two of a token. Each query head of the key head attends over the rows from `split * part` on up to its
// token's own, `start + token`, those of the blocks its bits of `mask` set where there is one (as pick_mask lays it
// out, `mask_stride` tokens a tile), scaled by `scale`; tiles no token of the block picks are passed over. Unsplit, the
// output, gated by the sigmoid of its gate where there are `gates` (a head every `gate_stride` floats from
// `gate_offset` on), goes to its head of `out`; split, the block leaves each head's running maximum (in base 2), sum and
// output in its slot of `parts` for merge_groups.
// Where SHARED, a block takes the queries of a unit of `shared` instead, over the unit's blocks, unsplit.
// Queries HELD lie in registers, which leaves a multiprocessor the shared memory for two blocks.
template <Architecture Arch, typename Heads, bool SHARED, bool HELD>
__device__ __forceinline__ void attend_groups_block(int group, const __half* queries, Heads keys, Heads values,
                                                    const float* gates, int gate_stride,
                                                    int gate_offset, Written out, int heads, int kv_heads, int tokens,
                                                    int start, float scale, float* parts, int part, const uint8_t* mask,
                                                    int mask_stride, SharedBlocks shared) {
    constexpr int D = GROUP_DIM, T = SHARED ? SHARED_KEYS : GROUP_KEYS, M = GROUP_QUERIES, CHUNKS = D / 8;
    constexpr int THREADS = 32 * GROUP_WARPS;
    extern __shared__ __align__(16) uint16_t group_tiles[];
    uint16_t* qs = group_tiles;              // [M][D] the queries, unless HELD
    uint16_t* ks = qs + (HELD ? 0 : M * D);  // [T][D] a tile of keys
    uint16_t* vs = ks + T * D;               // [T][D] a tile of values
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    // The row and the chunk the lane names for ldmatrix_x4 of a 16 x 16 tile.
    const int r8 = (lane & 7) + 8 * ((lane >> 3) & 1), c8 = lane >> 4;
    // The block's queries and its first, and the tokens of its first and its last.
    const int unit = gridDim.x - 1 - blockIdx.x, taken = SHARED ? shared.per * group : M;
    const int kv = blockIdx.y, query = unit * taken;
    const int t0 = query / group, last = min((query + taken - 1) / group, tokens - 1);
    const int begin = blockIdx.z * part;
    const int end = SHARED ? shared.counts[unit] * MASK_BLOCK : min(begin + part, start + last + 1);
    if (begin >= end) {
        return;
    }
    // Row r of the block's queries, and whether it is one: zeros fill the block past the last.
    const auto query_at = [&](int r, bool& in) {
        const int t = (query + r) / group, head = kv * group + (query + r) % group;
        in = t < tokens && r < taken;
        return queries + (static_cast<size_t>(in ? t : 0) * heads + head) * D;
    };
    // The queries as operands of the products.
    uint32_t held[D / 32][2][4];
    if constexpr (HELD) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            bool in;
            const __half* from = query_at(16 * warp + g + 8 * (i & 1), in);
#pragma unroll
            for (int kk = 0; kk < D / 16; kk++) {
                const int d = 16 * kk + 8 * (i >> 1) + 2 * tq;
                held[kk / 2][kk % 2][i] = in ? *reinterpret_cast<const uint32_t*>(from + d) : 0u;
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < M * CHUNKS / THREADS; k++) {
            const int i = tid + k * THREADS, r = i / CHUNKS, c = i % CHUNKS;
            bool in;
            const __half* from = query_at(r, in);
            Arch::copy_16(qs + chunk_at(r, c), from + 8 * c, in ? 16 : 0);
        }
    }
    // The entries of the unit's blocks in the tile from `first`.
    const auto entries_at = [&](int first) {
        if constexpr (SHARED) {
            const unsigned* list = shared.lists + static_cast<size_t>(unit) * shared.most;
            return *reinterpret_cast<const uint4*>(list + first / MASK_BLOCK);
        } else {
            return uint4{};
        }
    };
    // Starts to copy the tile of rows from `first` of `rows`, those of `entries` where SHARED, zeros past the last
    // token's.
    const auto load = [&](uint16_t* to, Heads rows, int first, const uint4& entries) {
#pragma unroll
        for (int k = 0; k < T * CHUNKS / THREADS; k++) {
            const int i = tid + k * THREADS, r = i / CHUNKS, c = i % CHUNKS, row = first + r;
            bool in = row < end;
            int at = row;
            if constexpr (SHARED) {
                // Each warp takes a row of every block.
                static_assert(GROUP_WARPS == MASK_BLOCK && SHARED_BLOCKS == 4);
                const unsigned entry = k == 0 ? entries.x : k == 1 ? entries.y : k == 2 ? entries.z : entries.w;
                at = static_cast<int>(entry & ((1u << SHARED_TOKENS) - 1)) * MASK_BLOCK + warp;
                // The rows of an unfinished block past the last token are still to be written.
                in = at <= start + last;
            }
            const size_t head = static_cast<size_t>(in ? at : 0) * kv_heads + kv;
            rows.template copy<Arch>(to + chunk_at(r, c), head, c, in);
        }
    };
    // The mask's byte of token `token` for the tile of rows from `first`, and the bytes after it.
    const auto bytes_at = [&](int first, int token) {
        return mask + static_cast<size_t>(first / T) * mask_stride + token;
    };
    // The first tile from `first` on that a token of the block picks.
    const auto picked = [&](int first) {
        if constexpr (!SHARED) {
            for (; mask != nullptr && first < end; first += T) {
                for (int from = t0 / MASK_TOKENS * MASK_TOKENS; from <= last; from += MASK_TOKENS) {
                    const uint64_t of_block = (~0ull << 8 * max(t0 - from, 0)) &
                                              (~0ull >> 8 * max(from + MASK_TOKENS - 1 - last, 0));
                    if ((*reinterpret_cast<const uint64_t*>(bytes_at(first, from)) & of_block) != 0) {
                        return first;
                    }
                }
            }
        }
        return first;
    };
    int first = picked(begin);
    uint4 entries{};
    if (first < end) {
        entries = entries_at(first);
        load(ks, keys, first, entries);
    }
    Arch::copies_grouped();
    // The lane's two rows of the products are queries `own_query` and the eighth after it: each one's token, the last
    // for a row past the tokens, and the keys it sees, up to its own position.
    const int own_query = query + 16 * warp + g;
    int token[2], limit[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        token[i] = min((own_query + 8 * i) / group, last);
        limit[i] = SHARED ? start + token[i] : min(start + token[i], end - 1);
    }
    const float factor = scale * 1.4426950408889634f;
    float o[D / 8][4] = {}, most[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
#pragma unroll 1
    while (first < end) {
        const int following = picked(first + T);
        unsigned row_bits[2] = {0xffu, 0xffu};
        if (!SHARED && mask != nullptr) {
            row_bits[0] = *bytes_at(first, token[0]);
            row_bits[1] = *bytes_at(first, token[1]);
        }
        load(vs, values, first, entries);
        Arch::copies_grouped();
        Arch::template copies_pending<1>();
        __syncthreads();
        float s[T / 8][4] = {};
#pragma unroll
        for (int kk = 0; kk < D / 32; kk++) {
            uint32_t loaded[2][4];
            if constexpr (!HELD) {
                Arch::ldmatrix_x4(loaded[0], qs + chunk_at(16 * warp + r8, 4 * kk + c8));
                Arch::ldmatrix_x4(loaded[1], qs + chunk_at(16 * warp + r8, 4 * kk + 2 + c8));
            }
            const uint32_t(&a)[2][4] = HELD ? held[kk] : loaded;
#pragma unroll
            for (int n = 0; n < T / 8; n++) {
                uint32_t b[4];
                Arch::ldmatrix_x4(b, ks + chunk_at(8 * n + (lane & 7), 4 * kk + (lane >> 3)));
                Arch::mma_f16(s[n], a[0], b[0], b[1]);
                Arch::mma_f16(s[n], a[1], b[2], b[3]);
            }
        }
        __syncthreads();
        uint4 ahead{};
        if (following < end) {
            ahead = entries_at(following);
            load(ks, keys, following, ahead);
        }
        Arch::copies_grouped();
        float top[2] = {most[0], most[1]};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
            // The entry of the lane's two keys.
            const unsigned entry = n == 0 ? (tq < 2 ? entries.x : entries.y) : (tq < 2 ? entries.z : entries.w);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = first + 8 * n + 2 * tq + (e & 1);
                bool seen;
                if constexpr (SHARED) {
                    key = static_cast<int>(entry & ((1u << SHARED_TOKENS) - 1)) * MASK_BLOCK + key % MASK_BLOCK;
                    seen = (entry >> (SHARED_TOKENS + token[e >> 1] - t0) & 1u) != 0;
                } else {
                    seen = (row_bits[e >> 1] >> ((key % T) / MASK_BLOCK) & 1u) != 0;
                }
                seen = seen && key <= limit[e >> 1];
                s[n][e] = seen ? s[n][e] * factor : -INFINITY;
                top[e >> 1] = fmaxf(top[e >> 1], s[n][e]);
            }
        }
        float fade[2], base[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 1));
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 2));
            // A row that has seen no key yet keeps nothing.
            base[i] = top[i] == -INFINITY ? 0.0f : top[i];
            fade[i] = exp2f(most[i] - base[i]);
            most[i] = top[i];
        }
        uint32_t p[T / 16][4];
        float added[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
            float e[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                e[k] = exp2f(s[n][k] - base[k >> 1]);
                added[k >> 1] += e[k];
            }
            p[n / 2][2 * (n % 2)] = pack_halves(e[0], e[1]);
            p[n / 2][2 * (n % 2) + 1] = pack_halves(e[2], e[3]);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] = sum[i] * fade[i] + added[i];
        }
#pragma unroll
        for (int j = 0; j < D / 8; j++) {
            o[j][0] *= fade[0];
            o[j][1] *= fade[0];
            o[j][2] *= fade[1];
            o[j][3] *= fade[1];
        }
        Arch::template copies_pending<1>();
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < T / 16; kk++) {
#pragma unroll
            for (int j = 0; j < D / 8; j += 2) {
                uint32_t v[4];
                Arch::ldmatrix_x4_trans(v, vs + chunk_at(16 * kk + r8, j + c8));
                Arch::mma_f16(o[j], p[kk], v[0], v[1]);
                Arch::mma_f16(o[j + 1], p[kk], v[2], v[3]);
            }
        }
        __syncthreads();
        first = following;
        entries = ahead;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
        const int in_token = own_query + 8 * i - token[i] * group;
        if (in_token >= group) {
            continue;
        }
        const size_t at = static_cast<size_t>(token[i]) * heads + kv * group + in_token;
        float* const slot = parts != nullptr ? parts + (at * gridDim.z + blockIdx.z) * (GROUP_DIM + 2) : nullptr;
        leave_head(o, i, 0, most[i], sum[i], at, gates, gate_stride, gate_offset, out, slot);
    }
}

// The queries a block of attend_lists takes, the rows of a warp's products.
constexpr int LIST_QUERIES = 16;

// Block (LIST_QUERIES queries of a token, key head, split) of 4 warps, the last tokens first: attend_groups for tokens
// that attend each over rows of their own, numbered in the order the token attends over them: those of the blocks of
// `block_rows` rows in its `slots` of `blocks`, as many as picks_of says, then those of the block it does not see whole
// yet: every row where it has no slots. A split is `part` rows. With FEW it is `run` of the at most `splits` parts in
// which the token alone would split its rows, one after another, and the block writes the outputs where one part holds
// them all. Each warp scores a quarter of a tile's keys by every query, and sums a quarter of the outputs' dims over
// all of the tile's values, both in the order of attend_groups. Keys and values take TURNS in one tile where two each
// leave a multiprocessor no room for three blocks; else the next keys load while the block works, and a warp passes its
// scores on in a row of the tile's keys that it alone reads, and that it alone copies, once every warp has them.
// TOGETHER the splits of a key head's queries are a cluster along x, the queries' block along z; with FEW a `part` of
// rows may be given then, and the block leaves its `run` of parts in `parts`, one after another, a slot a query.
template <Architecture Arch, typename Heads, bool FEW, bool TOGETHER = false>
__device__ __forceinline__ void attend_lists_block(const __half* queries, Heads keys, Heads values, const float* gates,
                                                   int gate_stride, int gate_offset, Written out, int heads,
                                                   int kv_heads, int start, float scale, float* parts, int part,
                                                   int splits, int run, const unsigned* blocks, const int* counts,
                                                   int slots, int block_rows) {
    constexpr int D = GROUP_DIM, T = GROUP_KEYS, WARPS = GROUP_WARPS, ROWS = T / WARPS, COLUMNS = D / 8 / WARPS;
    static_assert(T == 8 * WARPS && D / 8 == 32, "8 keys a warp, and a lane a chunk of a row");
    constexpr bool TURNS = !fit_beside<Arch>(3, 2 * T);
    // The groups of copies that the products run beside.
    constexpr int AHEAD = TURNS ? 0 : 1;
    extern __shared__ __align__(16) uint16_t list_tiles[];
    uint16_t* ks = list_tiles;               // [T][D] a tile of keys
    uint16_t* vs = TURNS ? ks : ks + T * D;  // [T][D] a tile of values
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int r8 = (lane & 7) + 8 * ((lane >> 3) & 1), c8 = lane >> 4;
    const int group = heads / kv_heads, each = (group + LIST_QUERIES - 1) / LIST_QUERIES;
    const int unit = TOGETHER ? gridDim.z - 1 - blockIdx.z : gridDim.x - 1 - blockIdx.x;
    const int split = TOGETHER ? blockIdx.x : blockIdx.z, token = unit / each, query = unit % each * LIST_QUERIES;
    const size_t nth_head = static_cast<size_t>(token) * heads + blockIdx.y * group + query;
    const int picked = picks_of(token, start + token, counts, slots, block_rows), gathered = picked * block_rows;
    const int rows_seen = rows_of(start + token, true, picked, block_rows);
    const bool alone = FEW && part == 0;
    part = alone ? part_alone(rows_seen, splits) : part;
    const int begin = split * run * part, end = min(begin + run * part, rows_seen);
    if (begin >= end) {
        return;
    }
    // The queries as operands of the products, zeros past the group's.
    uint32_t q[D / 16][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = g + 8 * (i & 1);
        const bool in = query + r < group;
        const __half* from = queries + (nth_head + (in ? r : 0)) * D + 8 * (i >> 1) + 2 * tq;
#pragma unroll
        for (int kk = 0; kk < D / 16; kk++) {
            q[kk][i] = in ? *reinterpret_cast<const uint32_t*>(from + 16 * kk) : 0u;
        }
    }
    const unsigned* const list = blocks + static_cast<size_t>(token) * slots;
    // From a row's number to itself in the unfinished block, whose rows end with the token's own.
    const int unfinished = start + token + 1 - rows_seen;
    // The rows of the keys and values that the warp copies for the tile from `first`, below zero past the last.
    const auto find = [&](int (&at)[ROWS], int first) {
#pragma unroll
        for (int k = 0; k < ROWS; k++) {
            const int row = first + warp + WARPS * k;
            // The usual blocks divide by a constant, a shift, and single rows by none.
            const int block = block_rows == MASK_BLOCK ? row / MASK_BLOCK : block_rows == 1 ? row : row / block_rows;
            const bool in = row < end;
            const int found = row + (in && row < gathered ? block_rows * (static_cast<int>(list[block]) - block) : unfinished);
            at[k] = in ? found : -1;
        }
    };
    // Starts to copy the lane's chunk of row `at` of `rows`, zeros where that is below 0, to the warp's k-th of a tile.
    const auto copy = [&](uint16_t* to, Heads rows, int k, int at) {
        const size_t head = static_cast<size_t>(max(at, 0)) * kv_heads + blockIdx.y;
        rows.template copy<Arch>(to + chunk_at(warp + WARPS * k, lane), head, lane, at >= 0);
    };
    // Where the lane finds the scores of warp w: behind the tile that takes TURNS, else in the (2 w)-th row that warp
    // copies, one of the 8 keys it scores.
    const auto passed = [&](int w) {
        return reinterpret_cast<float4*>(ks + (TURNS ? T * D + 8 * 32 * w : (w + WARPS * 2 * w) * D)) + lane;
    };
    const int passing = 2 * warp;
    int at[ROWS];
    const auto copy_all = [&](uint16_t* to, Heads rows) {
#pragma unroll
        for (int k = 0; k < ROWS; k++) {
            copy(to, rows, k, at[k]);
        }
        Arch::copies_grouped();
    };
    find(at, begin);
    copy_all(ks, keys);
    const float factor = scale * 1.4426950408889634f;
    float* const parts_of = !alone || part < rows_seen ? parts : nullptr;
    int nth_part = split * run;
    [[maybe_unused]] int ends = begin + part;
    float o[COLUMNS][4] = {}, most[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    // Leaves the part the warp has summed.
    const auto leave = [&]() {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
            const int r = g + 8 * i;
            if (query + r < group) {
                const size_t at = nth_head + r, own = nth_part - split * run;
                const size_t slot = TOGETHER ? own * LIST_QUERIES + r : at * splits + nth_part;
                leave_head(o, i, COLUMNS * warp, most[i], sum[i], at, gates, gate_stride, gate_offset, out,
                           parts_of != nullptr ? parts_of + slot * (GROUP_DIM + 2) : nullptr);
            }
        }
    };
#pragma unroll 1
    for (int first = begin; first < end; first += T) {
        if constexpr (!TURNS) {
            copy_all(vs, values);
        }
        Arch::template copies_pending<AHEAD>();
        __syncthreads();
        float own[4] = {};
#pragma unroll
        for (int kk = 0; kk < D / 32; kk++) {
            uint32_t b[4];
            Arch::ldmatrix_x4(b, ks + chunk_at(8 * warp + (lane & 7), 4 * kk + (lane >> 3)));
            Arch::mma_f16(own, q[2 * kk], b[0], b[1]);
            Arch::mma_f16(own, q[2 * kk + 1], b[2], b[3]);
        }
        *passed(warp) = make_float4(own[0], own[1], own[2], own[3]);
        __syncthreads();
        const bool more = first + T < end;
        int last = -1;
        if constexpr (TURNS) {
            copy_all(vs, values);
        } else {
            if (more) {
                find(at, first + T);
#pragma unroll
                for (int k = 0; k < ROWS; k++) {
                    if (k == passing) {
                        last = at[k];
                    } else {
                        copy(ks, keys, k, at[k]);
                    }
                }
            }
            Arch::copies_grouped();
        }
        float s[T / 8][4], top[2] = {most[0], most[1]};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
            const float4 of = *passed(n);
            const float scores[4] = {of.x, of.y, of.z, of.w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                s[n][e] = first + 8 * n + 2 * tq + (e & 1) < end ? scores[e] * factor : -INFINITY;
                top[e >> 1] = fmaxf(top[e >> 1], s[n][e]);
            }
        }
        float fade[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 1));
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 2));
            fade[i] = exp2f(most[i] - top[i]);
            most[i] = top[i];
        }
        uint32_t p[T / 16][4];
        float added[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
            float e[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                e[k] = exp2f(s[n][k] - top[k >> 1]);
                added[k >> 1] += e[k];
            }
            p[n / 2][2 * (n % 2)] = pack_halves(e[0], e[1]);
            p[n / 2][2 * (n % 2) + 1] = pack_halves(e[2], e[3]);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] = sum[i] * fade[i] + added[i];
        }
#pragma unroll
        for (int j = 0; j < COLUMNS; j++) {
            o[j][0] *= fade[0];
            o[j][1] *= fade[0];
            o[j][2] *= fade[1];
            o[j][3] *= fade[1];
        }
        Arch::template copies_pending<AHEAD>();
        __syncthreads();
        if (!TURNS && more) {
            copy(ks, keys, passing, last);
        }
        Arch::copies_grouped();
#pragma unroll
        for (int kk = 0; kk < T / 16; kk++) {
#pragma unroll
            for (int j = 0; j < COLUMNS; j += 2) {
                uint32_t v[4];
                Arch::ldmatrix_x4_trans(v, vs + chunk_at(16 * kk + r8, COLUMNS * warp + j + c8));
                Arch::mma_f16(o[j], p[kk], v[0], v[1]);
                Arch::mma_f16(o[j + 1], p[kk], v[2], v[3]);
            }
        }
        __syncthreads();
        if (TURNS && more) {
            find(at, first + T);
            copy_all(ks, keys);
        }
        if constexpr (FEW) {
            if (first + T == ends || !more) {
                leave();
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    most[i] = -INFINITY, sum[i] = 0.0f;
                }
#pragma unroll
                for (int j = 0; j < COLUMNS; j++) {
                    o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
                }
                nth_part += 1, ends += part;
            }
        }
    }
    if constexpr (!FEW) {
        leave();
    }
}

#define ATTEND_GROUPS_OF(Arch, name, group, Heads, HELD)                                                          \
    extern "C" __global__ void __launch_bounds__(32 * GROUP_WARPS, HELD ? 2 : 1)                                  \
        name(const __half* queries, const Heads::Stored* keys, const Heads::Stored* values, const float* gates,   \
             int gate_stride, int gate_offset, Written out, int heads, int kv_heads, int tokens, int start,       \
             float scale, float* parts, int part, const uint8_t* mask, int mask_stride) {                         \
        attend_groups_block<Arch, Heads, false, HELD>(group, queries, Heads{keys}, Heads{values}, gates,          \
                                                      gate_stride, gate_offset, out, heads, kv_heads, tokens,     \
                                                      start, scale, parts, part, mask, mask_stride, {});          \
    }

// Three blocks beside each other on a multiprocessor.
#define ATTEND_LISTS_OF(Arch, name, Heads)                                                                        \
    extern "C" __global__ void __launch_bounds__(32 * GROUP_WARPS, 3)                                             \
        name(const __half* queries, const Heads::Stored* keys, const Heads::Stored* values, const float* gates,   \
             int gate_stride, int gate_offset, Written out, int heads, int kv_heads, int start, float scale,      \
             float* parts, int part, const unsigned* blocks, const int* counts, int slots, int block_rows) {      \
        attend_lists_block<Arch, Heads, false>(queries, Heads{keys}, Heads{values}, gates, gate_stride,           \
                                               gate_offset, out, heads, kv_heads, start, scale, parts, part,      \
                                               gridDim.z, 1, blocks, counts, slots, block_rows);                  \
    }

// The same for passes of a few tokens.
#define ATTEND_LISTS_FEW_OF(Arch, name, Heads)                                                                    \
    extern "C" __global__ void __launch_bounds__(32 * GROUP_WARPS, 3)                                             \
        name(const __half* queries, const Heads::Stored* keys, const Heads::Stored* values, const float* gates,   \
             int gate_stride, int gate_offset, Written out, int heads, int kv_heads, int start, float scale,      \
             float* parts, int run, int splits, const unsigned* blocks, const int* counts, int slots,             \
             int block_rows) {                                                                                    \
        attend_lists_block<Arch, Heads, true>(queries, Heads{keys}, Heads{values}, gates, gate_stride,            \
                                              gate_offset, out, heads, kv_heads, start, scale, parts, 0, splits,  \
                                              run, blocks, counts, slots, block_rows);                            \
    }

// Two blocks beside each other on a multiprocessor.
#define ATTEND_SHARED_OF(Arch, name, Heads)                                                                       \
    extern "C" __global__ void __launch_bounds__(32 * GROUP_WARPS, 2)                                             \
        name(const __half* queries, const Heads::Stored* keys, const Heads::Stored* values, const float* gates,   \
             int gate_stride, int gate_offset, Written out, int heads, int kv_heads, int tokens, int start,       \
             float scale, const unsigned* lists, const int* counts, int most, int per) {                          \
        constexpr bool HELD = !fit_beside<Arch>(2, GROUP_QUERIES + 2 * SHARED_KEYS);                              \
        attend_groups_block<Arch, Heads, true, HELD>(heads / kv_heads, queries, Heads{keys}, Heads{values},       \
                                                     gates, gate_stride, gate_offset, out, heads, kv_heads,       \
                                                     tokens, start, scale, nullptr, 0, nullptr, 0,                \
                                                     {lists, counts, most, per});                                 \
    }

// The attention over rows in f16 and in 8 bits: attend_groups with its queries in shared memory, for eight query heads a
// key head too, as the constant saves registers, and HELD; attend_shared HELD where two blocks beside each other need it.
#define ATTEND(Arch)                                                                                              \
    ATTEND_GROUPS_OF(Arch, attend_groups, heads / kv_heads, HalfHeads, false)                                     \
    ATTEND_GROUPS_OF(Arch, attend_groups_8, 8, HalfHeads, false)                                                  \
    ATTEND_GROUPS_OF(Arch, attend_groups_bytes, heads / kv_heads, ByteHeads, false)                               \
    ATTEND_GROUPS_OF(Arch, attend_groups_bytes_8, 8, ByteHeads, false)                                            \
    ATTEND_GROUPS_OF(Arch, attend_groups_held, heads / kv_heads, HalfHeads, true)                                 \
    ATTEND_GROUPS_OF(Arch, attend_groups_held_bytes, heads / kv_heads, ByteHeads, true)                           \
    ATTEND_LISTS_OF(Arch, attend_lists, HalfHeads)                                                                \
    ATTEND_LISTS_OF(Arch, attend_lists_bytes, ByteHeads)                                                          \
    ATTEND_LISTS_FEW_OF(Arch, attend_lists_few, HalfHeads)                                                        \
    ATTEND_LISTS_FEW_OF(Arch, attend_lists_few_bytes, ByteHeads)                                                  \
    ATTEND_SHARED_OF(Arch, attend_shared, HalfHeads)                                                              \
    ATTEND_SHARED_OF(Arch, attend_shared_bytes, ByteHeads)

// The most parts of a head that merge_groups takes, and those whose outputs a thread loads at once.
constexpr int MOST_PARTS = 512, PARTS_AHEAD = 32;

// Block (token, head), a thread a dim: merges the parts that attend_groups or attend_lists left of the head, `splits`
// slots of up to `part` rows each, over the rows that the token at `start + token` attends over, every one up to its
// own where it has no `slots`; the output, gated as attend_groups gates it, goes to its head of `out`. Where `part` is
// 0 the parts are as attend_lists_few says, and `out` holds the outputs of a token of one part. With `rows` they also
// go there, a token an int8 row.
extern "C" __global__ void merge_groups(const float* __restrict__ parts, const float* __restrict__ gates,
                                        int gate_stride, int gate_offset, Written out, uint8_t* __restrict__ rows,
                                        int heads, int splits, int part, int start, const int* __restrict__ counts,
                                        int slots, int block_rows) {
    constexpr int SLOT = GROUP_DIM + 2;
    const int token = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int picked = picks_of(token, start + token, counts, slots, block_rows);
    const int seen = rows_of(start + token, slots > 0, picked, block_rows);
    const bool alone = part == 0;
    part = alone ? part_alone(seen, splits) : part;
    const int used = (seen + part - 1) / part;
    const size_t at = static_cast<size_t>(token) * heads + head, to = at * GROUP_DIM + d;
    const float* slot = parts + at * splits * SLOT;
    const bool done = alone && used == 1;
    if (done && rows == nullptr) {
        return;
    }
    float value;
    if (done) {
        value = static_cast<const float*>(out.at)[to];
    } else {
        const float gate = gates != nullptr ? gates[at * gate_stride + gate_offset + d] : 0.0f;
        // The maximum and the sum of each part, which every thread needs: a thread loads one of them.
        __shared__ float2 of_part[MOST_PARTS];
        for (int z = d; z < used; z += GROUP_DIM) {
            of_part[z] = make_float2(slot[z * SLOT], slot[z * SLOT + 1]);
        }
        float next[PARTS_AHEAD];
        const auto load = [&](int first) {
#pragma unroll
            for (int i = 0; i < PARTS_AHEAD; i++) {
                next[i] = first + i < used ? slot[(first + i) * SLOT + 2 + d] : 0.0f;
            }
        };
        load(0);
        __syncthreads();
        float top = -INFINITY;
        for (int z = 0; z < used; z++) {
            top = fmaxf(top, of_part[z].x);
        }
        float total = 0.0f, sum = 0.0f;
        for (int first = 0; first < used; first += PARTS_AHEAD) {
            float outputs[PARTS_AHEAD];
#pragma unroll
            for (int i = 0; i < PARTS_AHEAD; i++) {
                outputs[i] = next[i];
            }
            load(first + PARTS_AHEAD);
#pragma unroll
            for (int i = 0; i < PARTS_AHEAD; i++) {
                if (first + i < used) {
                    const float weight = exp2f(of_part[first + i].x - top);
                    total += weight * of_part[first + i].y;
                    sum += weight * outputs[i];
                }
            }
        }
        value = sum / total * (gates != nullptr ? sigmoid(gate) : 1.0f);
        out.put(to, value);
    }
    if (rows != nullptr) {
        const int cols = heads * GROUP_DIM;
        round_group(value, rows + token * int8_row_bytes(cols), cols, head * (GROUP_DIM / 32) + d / 32, d % 32);
    }
}
