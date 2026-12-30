// Attention over grouped heads 256 wide, its heads made ready and the rows it reads.

#include "common.h"
#include "halves.h"

// Where a head's values come from: `head_dim` floats from `floats`, or with `halves` the mean of `ratio` rows of
// f16, `head_dim` apart.
typedef struct {
    __global const float* floats;
    __global const ushort* halves;
    int ratio, head_dim;
} HeadIn;

inline float head_in(HeadIn in, int d) {
    if (in.halves == 0) {
        return in.floats[d];
    }
    float sum = 0.0f;
    for (int r = 0; r < in.ratio; ++r) {
        sum += from_f16(in.halves[r * in.head_dim + d]);
    }
    return sum * (1.0f / in.ratio);
}

// The values of a head in 8 bits that share a scale, and the bytes of a head of `dim` values: a signed byte each, then
// the f16 scale of every SCALED of them.
#define SCALED 32
#define HEAD_BYTES(dim) ((dim) + (dim) / SCALED * 2)

// A warp, whose lanes put the SCALED values of a group: writes `v` as value `d` of the head of `dim` in 8 bits at `at`.
inline void put_byte(ulong at, int dim, int d, float v) {
    const ushort scale = f2h(warp_max(fabs(v)) / 127.0f);
    const float step = from_f16(scale);
    const int level = step == 0.0f ? 0 : clamp(float2int_rn(v / step), -127, 127);
    ((__global char*)at)[d] = (char)level;
    if (d % SCALED == 0) {
        ((__global ushort*)(at + dim))[d / SCALED] = scale;
    }
}

// Writes `v` as value `d` of a head of `dim` to `out`, in 8 bits where `bytes`: a warp puts the values of a group.
inline void put_value(Written out, bool bytes, int dim, int d, float v) {
    if (bytes) {
        put_byte(out.at, dim, d, v);
    } else {
        put(out, d, v);
    }
}

// Where a head's token stands: at `position`, or where `place` holds its time, its row and its column, by which the first
// `in_turn` pairs turn in turn and the others by its time.
typedef struct {
    float position;
    __global const uint* place;
    int in_turn;
} Stand;

inline float stand_of(Stand stand, int pair) {
    return stand.place == 0 ? stand.position : (float)stand.place[pair < stand.in_turn ? pair % 3 : 0];
}

// A warp: writes the head of `head_dim` values `in` gives to `out`, in 8 bits where `bytes`, else f16 where
// `is_half`, scaled to a root mean square of one and by `weight` unless it is null, `rope_dim` of its values turned by
// `stand`: where `pairs` is 0 the first, halves `rope_dim / 2` apart, else neighbours, the first where it is 1 and the
// last where it is 2.
inline void prepare_head(HeadIn in, Written out, bool bytes, __global const float* weight, int head_dim, int rope_dim,
                         int pairs, float base, Stand stand, float eps) {
    const int lane = LANE, each = head_dim / 32, first = pairs == 2 ? head_dim - rope_dim : 0;
    const bool adjacent = pairs != 0;
    float scale = 1.0f;
    if (weight != 0) {
        float squares = 0.0f;
        for (int k = 0; k < each; ++k) {
            const float v = head_in(in, lane + 32 * k);
            squares += v * v;
        }
        scale = rsqrt(warp_sum(squares) / head_dim + eps);
    }
    const int side = rope_dim / 2;
    // The lane that turns a pair has the places of both its values where they lie whole warps apart.
    const bool both = !adjacent && side % 32 == 0;
    for (int d = lane; d < head_dim; d += 32) {
        if (both && d >= side && d < rope_dim) {
            continue;
        }
        float v, second = 0.0f;
        if (d >= first && d < first + rope_dim) {
            const int pair = adjacent ? (d - first) / 2 : d % side;
            const int one = adjacent ? first + 2 * pair : pair, other = one + (adjacent ? 1 : side);
            const float theta = stand_of(stand, pair) * pow(base, -2.0f * pair / rope_dim);
            float cos_;
            const float sin_ = sincos(theta, &cos_);
            const float a = head_in(in, one) * scale * (weight != 0 ? weight[one] : 1.0f);
            const float b = head_in(in, other) * scale * (weight != 0 ? weight[other] : 1.0f);
            second = a * sin_ + b * cos_;
            v = d == one ? a * cos_ - b * sin_ : second;
        } else {
            v = head_in(in, d) * scale * (weight != 0 ? weight[d] : 1.0f);
        }
        put_value(out, bytes, head_dim, d, v);
        if (both && d < side) {
            put_value(out, bytes, head_dim, d + side, second);
        }
    }
}

// Block (token, some of its heads), a warp a head: copies each of the token's `heads` heads of `head_dim` values from
// `from`, a head every `from_stride` floats from `from_offset` on and a token every `from_heads` of those, into `to`
// from row `first_row + token` on, a head every `to_stride` of its elements, prepared as prepare_head says for the
// token's own of `places`, or where that is null for the position `step` past that of the token before it, the first at
// `start`.
inline void prepare_heads_into(__global const float* restrict from, int from_stride, int from_offset, int from_heads,
                               __global const float* restrict weight, Written to, bool bytes, int to_stride, int heads,
                               int head_dim, int rope_dim, int pairs, float base, int first_row, int start, int step,
                               __global const uint* restrict places, int in_turn, float eps) {
    const int token = blockIdx_x, warps = blockDim_x / 32;
    const Stand stand = {(float)(start + token * step), places == 0 ? 0 : places + 3 * token, in_turn};
    const size_t width = (size_t)to_stride * (bytes ? 1 : to.is_half ? 2 : 4);
    for (int head = blockIdx_y * warps + threadIdx_x / 32; head < heads; head += gridDim_y * warps) {
        const HeadIn in = {from + (size_t)token * from_heads * from_stride + head * from_stride + from_offset, 0, 1,
                           head_dim};
        const Written out = {to.at + ((size_t)(first_row + token) * heads + head) * width, to.is_half};
        prepare_head(in, out, bytes, weight, head_dim, rope_dim, pairs, base, stand, eps);
    }
}

KERNEL void prepare_heads(__global const float* restrict from, int from_stride, int from_offset, int from_heads,
                          __global const float* restrict weight, __global ushort* restrict to, int to_stride,
                          int heads, int head_dim, int rope_dim, int pairs, float base, int first_row, int start,
                          int step, __global const uint* restrict places, int in_turn, float eps) {
    const Written out = {(ulong)to, 1};
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, out, false, to_stride, heads, head_dim,
                       rope_dim, pairs, base, first_row, start, step, places, in_turn, eps);
}

KERNEL void prepare_heads_f32(__global const float* restrict from, int from_stride, int from_offset, int from_heads,
                              __global const float* restrict weight, __global float* restrict to, int to_stride,
                              int heads, int head_dim, int rope_dim, int pairs, float base, int first_row,
                              int start, int step, __global const uint* restrict places, int in_turn, float eps) {
    const Written out = {(ulong)to, 0};
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, out, false, to_stride, heads, head_dim,
                       rope_dim, pairs, base, first_row, start, step, places, in_turn, eps);
}

KERNEL void prepare_heads_bytes(__global const float* restrict from, int from_stride, int from_offset, int from_heads,
                                __global const float* restrict weight, __global uchar* restrict to, int to_stride,
                                int heads, int head_dim, int rope_dim, int pairs, float base, int first_row,
                                int start, int step, __global const uint* restrict places, int in_turn, float eps) {
    const Written out = {(ulong)to, 0};
    prepare_heads_into(from, from_stride, from_offset, from_heads, weight, out, true, to_stride, heads, head_dim,
                       rope_dim, pairs, base, first_row, start, step, places, in_turn, eps);
}

// Block (block of keys), a warp: the pooled index key of block `first + blockIdx.x` into its row of `out`: the
// mean of its `ratio` rows of `head_dim` f16 in `raw`, which starts with block `first`, prepared as prepare_head
// says for the block's own of `places`, or where that is null for its first position, that of block `first` being
// `start`.
KERNEL void pool_blocks(__global const ushort* restrict raw, __global const float* restrict weight,
                        __global float* restrict out, int head_dim, int ratio, int first, int rope_dim, int pairs,
                        float base, int start, __global const uint* restrict places, int in_turn, float eps) {
    const int block = first + blockIdx_x;
    const Stand stand = {(float)(start + (int)blockIdx_x * ratio), places == 0 ? 0 : places + 3 * blockIdx_x, in_turn};
    const HeadIn in = {0, raw + (size_t)blockIdx_x * ratio * head_dim, ratio, head_dim};
    const Written to = {(ulong)(out + (size_t)block * head_dim), 0};
    prepare_head(in, to, false, weight, head_dim, rope_dim, pairs, base, stand, eps);
}

// The width of the heads attend_groups takes, and a block's keys a tile, warps and queries.
#define GROUP_DIM 256
#define GROUP_KEYS 32
#define GROUP_WARPS 4
#define GROUP_QUERIES (16 * GROUP_WARPS)

// Rows a bit of a mask stands for, as a byte covers a tile of GROUP_KEYS rows, and the tokens whose bytes are read
// at once.
#define MASK_BLOCK (GROUP_KEYS / 8)
#define MASK_TOKENS 8

// Block (slot of `stride`), a thread a tile of GROUP_KEYS rows: the token's byte of each tile of its mask, a byte a
// tile and token, `stride` tokens a tile; a bit stands for MASK_BLOCK rows, set where they are of a block of
// `bits_per * MASK_BLOCK` rows that the token picks, its `counts[token]` picks in key order, or does not see whole
// yet. A slot past the tokens takes the last token's.
KERNEL void pick_mask(__global const uint* restrict picks, __global const int* restrict counts, int k,
                      __global uchar* restrict mask, int stride, int tiles, int tokens, int start, int bits_per) {
    const int PER = GROUP_KEYS / MASK_BLOCK;
    const int token = min(blockIdx_x, tokens - 1), count = counts[token];
    __global const uint* row = picks + (size_t)token * k;
    const int open = (start + token + 1) / (MASK_BLOCK * bits_per) * bits_per;
    for (int tile = threadIdx_x; tile < tiles; tile += blockDim_x) {
        const int first = tile * PER;
        int lo = 0, hi = count;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if ((int)(row[mid] + 1) * bits_per <= first) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        uint bits = 0;
        for (int i = lo; i < count && (int)row[i] * bits_per < first + PER; ++i) {
            const int from = row[i] * bits_per;
            for (int b = max(first, from); b < min(first + PER, from + bits_per); ++b) {
                bits |= 1u << (b - first);
            }
        }
        for (int b = max(first, open); b < first + PER; ++b) {
            bits |= 1u << (b - first);
        }
        mask[(size_t)tile * stride + blockIdx_x] = (uchar)bits;
    }
}

// The blocks of MASK_BLOCK rows that each `per` tokens attend over together: unit u's `counts[u]` entries from
// `lists + u * most` on, filled up to whole tiles. An entry holds a block's number, and from bit SHARED_TOKENS on a
// bit for each of the tokens that attends over it.
#define SHARED_TOKENS 24

// Block (unit of `per` tokens, at most 8), a thread a tile of the mask: the blocks up to its own that any of the
// unit's tokens picks in `mask`, in order, as said above.
KERNEL_HOLDING void share_blocks(__global const uchar* restrict mask, int mask_stride, int tiles, int tokens,
                                 int start, int per, __global uint* restrict lists, __global int* restrict counts,
                                 int most) {
    __local uchar found[256];
    const int unit = blockIdx_x, t0 = unit * per, tid = threadIdx_x;
    __global uint* list = lists + (size_t)unit * most;
    int listed = 0;
    for (int first = 0; first < tiles; first += 256) {
        const int tile = first + tid;
        uint bits[8], any = 0;
        for (int t = 0; t < 8; ++t) {
            bits[t] = 0;
            if (tile < tiles && t < per && t0 + t < tokens) {
                // The token's own block is the last it sees.
                const int own = (start + t0 + t) / MASK_BLOCK - 8 * tile;
                const uint seen = own < 0 ? 0u : own >= 7 ? 0xffu : (2u << own) - 1u;
                bits[t] = mask[(size_t)tile * mask_stride + t0 + t] & seen;
                any |= bits[t];
            }
        }
        found[tid] = (uchar)popcount(any);
        barrier(CLK_LOCAL_MEM_FENCE);
        int at = listed;
        for (int i = 0; i < 256; ++i) {
            at += i < tid ? found[i] : 0;
            listed += found[i];
        }
        for (; any != 0; any &= any - 1) {
            const int bit = 31 - clz(any & -any);
            uint entry = (uint)(8 * tile + bit);
            for (int t = 0; t < 8; ++t) {
                entry |= (bits[t] >> bit & 1u) << (SHARED_TOKENS + t);
            }
            list[at++] = entry;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // Entries that no token attends over fill the last tile.
    const int per_tile = GROUP_KEYS / MASK_BLOCK;
    if (tid < (per_tile - listed % per_tile) % per_tile) {
        list[listed + tid] = 0;
    }
    if (tid == 0) {
        counts[unit] = listed;
    }
}

// Values `2 * pair` and the one after it, as f16, of head `head` GROUP_DIM wide of `heads`, in 8 bits where `bytes`,
// else f16.
inline uint pair_of(__global const uchar* heads, bool bytes, size_t head, int pair) {
    if (!bytes) {
        return ((__global const uint*)heads)[head * (GROUP_DIM / 2) + pair];
    }
    __global const uchar* from = heads + head * HEAD_BYTES(GROUP_DIM);
    const float step = from_f16(((__global const ushort*)(from + GROUP_DIM))[2 * pair / SCALED]);
    const char2 levels = vload2(pair, (__global const char*)from);
    return f2h(levels.x * step) | (uint)f2h(levels.y * step) << 16;
}

// The rows that the token at `position` attends over: all up to its own or, where it picks blocks of `block_rows`
// rows, those of its `picked` ones and of the block it does not see whole yet.
inline int rows_of(int position, bool picks, int picked, int block_rows) {
    return picks ? picked * block_rows + (position + 1) % block_rows : position + 1;
}

// The blocks that the token at `position` picks: as many as `counts` says, or those it sees whole up to `slots`.
inline int picks_of(int token, int position, __global const int* counts, int slots, int block_rows) {
    return counts != 0 ? counts[token] : min((position + 1) / block_rows, slots);
}

// The rows of a part where a token alone splits its `rows` in at most `splits`.
inline int part_alone(int rows, int splits) {
    return ((rows + splits - 1) / splits + GROUP_KEYS - 1) / GROUP_KEYS * GROUP_KEYS;
}

// Leaves the `count` dims from `first` on, `o`, of an attention's head `at` of the pass: without a `slot` in `out`, over
// `sum` and gated by the sigmoid of the head's gate where there are `gates`; else in that slot of a part, after `most`
// and `sum`.
inline void leave_head(const float* o, int count, int first, float most, float sum, size_t at,
                       __global const float* gates, int gate_stride, int gate_offset, Written out,
                       __global float* slot) {
    if (slot == 0) {
        const float inverse = 1.0f / sum;
        const size_t to = at * GROUP_DIM + first;
        #pragma unroll
        for (int i = 0; i < count; i += 2) {
            float2 by = (float2)(1.0f, 1.0f);
            if (gates != 0) {
                const float2 gd = vload2(0, gates + at * gate_stride + gate_offset + first + i);
                by = (float2)(sigmoid(gd.x), sigmoid(gd.y));
            }
            put_pair(out, to + i, o[i] * inverse * by.x, o[i + 1] * inverse * by.y);
        }
    } else {
        if (first == 0) {
            slot[0] = most;
            slot[1] = sum;
        }
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            slot[2 + first + i] = o[i];
        }
    }
}

// Block (GROUP_QUERIES queries, key head, split) of 4 warps, the last tokens first: attention in f32 from f16
// queries, and keys and values in 8 bits where `bytes`, else f16, each a tile at a time in `ks` and `vs`, the weights rounded to f16 before they take the values. A key head's queries are those
// of its `heads / kv_heads` query heads, token by token, so a block may start and end between two of a token. Each
// query head of the key head attends over the rows from `split * part` on up to its token's own, `start + token`,
// those of the blocks its bits of `mask` set where there is one (as pick_mask lays it out, `mask_stride` tokens a
// tile), scaled by `scale`; tiles no token of the block picks are passed over. Unsplit, the output, gated by the
// sigmoid of its gate where there are `gates` (a head every `gate_stride` floats from `gate_offset` on), goes to its
// head of `out`; split, the block leaves each head's running maximum (in base 2), sum and output in its slot of
// `parts` for merge_groups. Where `shared_lists` is given, a block takes the queries of a unit of `per` tokens
// instead, over as many of the unit's blocks there as `counts` says, as share_blocks leaves them, unsplit. Two
// neighbouring threads take a query, each half its dims.
inline void attend_groups_block(__local ushort (*ks)[GROUP_DIM], __local ushort (*vs)[GROUP_DIM], bool bytes,
                                __global const ushort* queries, __global const uchar* keys,
                                __global const uchar* values, __global const float* gates, int gate_stride,
                                int gate_offset, Written out, int heads, int kv_heads, int tokens, int start,
                                float scale, __global float* parts, int part, __global const uchar* mask,
                                int mask_stride, __global const uint* shared_lists, __global const int* counts,
                                int most_listed, int per) {
#define D GROUP_DIM
#define T GROUP_KEYS
#define HALF_D (GROUP_DIM / 2)
    const int tid = threadIdx_x, side = tid % 2;
    // The query heads that share the key head, the block's queries and its first, and the tokens of its first and its
    // last.
    const bool shared = shared_lists != 0;
    const int group = heads / kv_heads, kv = blockIdx_y, unit = gridDim_x - 1 - blockIdx_x;
    const int taken = shared ? per * group : GROUP_QUERIES;
    const int query = unit * taken;
    const int t0 = query / group, last = min((query + taken - 1) / group, tokens - 1);
    const int begin = shared ? 0 : blockIdx_z * part;
    const int end = shared ? counts[unit] * MASK_BLOCK : min(begin + part, start + last + 1);
    if (begin >= end) {
        return;
    }
    // The blocks of the unit.
    __global const uint* const list = shared_lists + (shared ? (size_t)unit * most_listed : 0);
    // The query's token and head; one past the block's tokens sees the keys of the last.
    const int row = query + tid / 2, t = row / group, head = kv * group + row % group, seen_t = min(t, last);
    const int limit = shared ? start + seen_t : min(start + seen_t, end - 1);
    uint q[HALF_D / 2];
    {
        __global const uint* from =
            (__global const uint*)(queries + ((size_t)min(t, tokens - 1) * heads + head) * D + side * HALF_D);
        #pragma unroll
        for (int i = 0; i < HALF_D / 2; ++i) {
            q[i] = t < tokens ? from[i] : 0u;
        }
    }
    const float factor = scale * 1.4426950408889634f;
    float o[HALF_D], most = -INFINITY, sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < HALF_D; ++i) {
        o[i] = 0.0f;
    }
    for (int first = begin; first < end; first += T) {
        uint row_bits = 0xffu;
        if (mask != 0) {
            // The tile's bytes of the mask, a token's at its number.
            __global const uchar* bytes = mask + (size_t)(first / T) * mask_stride;
            ulong picked = 0;
            for (int from = t0 / MASK_TOKENS * MASK_TOKENS; from <= last; from += MASK_TOKENS) {
                const ulong of_block =
                    (~0ul << 8 * max(t0 - from, 0)) & (~0ul >> 8 * max(from + MASK_TOKENS - 1 - last, 0));
                picked |= *(__global const ulong*)(bytes + from) & of_block;
            }
            if (picked == 0) {
                continue;
            }
            row_bits = bytes[seen_t];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = tid; i < T * D / 2; i += 32 * GROUP_WARPS) {
            const int k = i / (D / 2), c = i % (D / 2), key_row = first + k;
            int at = key_row;
            bool in = key_row < end;
            if (shared) {
                const uint number = list[key_row / MASK_BLOCK] & ((1u << SHARED_TOKENS) - 1);
                at = (int)number * MASK_BLOCK + key_row % MASK_BLOCK;
                // The rows of an unfinished block past the last token are still to be written.
                in = at <= start + last;
            }
            const size_t from = (size_t)(in ? at : 0) * kv_heads + kv;
            ((__local uint*)ks[k])[c] = in ? pair_of(keys, bytes, from, c) : 0u;
            ((__local uint*)vs[k])[c] = in ? pair_of(values, bytes, from, c) : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float s[T];
        float top = most;
        for (int k = 0; k < T; ++k) {
            __local const uint* key = (__local const uint*)ks[k] + side * HALF_D / 2;
            float partial = 0.0f;
            #pragma unroll
            for (int i = 0; i < HALF_D / 2; ++i) {
                const uint a = q[i], b = key[i];
                partial = fma(from_f16((ushort)a), from_f16((ushort)b), partial);
                partial = fma(from_f16((ushort)(a >> 16)), from_f16((ushort)(b >> 16)), partial);
            }
            const float whole = partial + shfl_xor_f(partial, 1);
            int key_row = first + k;
            bool seen;
            if (shared) {
                const uint entry = list[key_row / MASK_BLOCK];
                key_row = (int)(entry & ((1u << SHARED_TOKENS) - 1)) * MASK_BLOCK + key_row % MASK_BLOCK;
                seen = (entry >> (SHARED_TOKENS + seen_t - t0) & 1u) != 0;
            } else {
                seen = (row_bits >> ((key_row % T) / MASK_BLOCK) & 1u) != 0;
            }
            seen = seen && key_row <= limit;
            s[k] = seen ? whole * factor : -INFINITY;
            top = fmax(top, s[k]);
        }
        // A row that has seen no key yet keeps nothing.
        const float base = top == -INFINITY ? 0.0f : top;
        const float fade = exp2(most - base);
        most = top;
        float added = 0.0f;
        #pragma unroll
        for (int i = 0; i < HALF_D; ++i) {
            o[i] *= fade;
        }
        for (int k = 0; k < T; ++k) {
            const float e = exp2(s[k] - base);
            added += e;
            const float weight = from_f16(f2h(e));
            __local const ushort* value = vs[k] + side * HALF_D;
            #pragma unroll
            for (int i = 0; i < HALF_D; ++i) {
                o[i] = fma(weight, from_f16(value[i]), o[i]);
            }
        }
        sum = sum * fade + added;
    }
    if (t > last || tid / 2 >= taken) {
        return;
    }
    const size_t at = (size_t)t * heads + head;
    __global float* const slot = parts != 0 ? parts + (at * gridDim_z + blockIdx_z) * (GROUP_DIM + 2) : 0;
    leave_head(o, HALF_D, side * HALF_D, most, sum, at, gates, gate_stride, gate_offset, out, slot);
#undef D
#undef T
#undef HALF_D
}

// The queries a block of attend_lists takes.
#define LIST_QUERIES 16

// Block (LIST_QUERIES queries of a token, key head, split) of 128 threads, the last tokens first: attend_groups_block
// for tokens that attend each over rows of their own, numbered in the order the token attends over them: those of the
// blocks of `block_rows` rows in its `slots` of `blocks`, as many as picks_of says, then those of the block it does not
// see whole yet: every row where it has no slots. A split is `part` rows. With `few` it is `run` of the at most
// `splits` parts in which the token alone would split its rows, one after another, and the block writes the outputs
// where one part holds them all. A quarter of the threads scores a quarter of a tile's keys, two neighbours a query,
// each half its dims; with the scores in `scores`, eight threads take a query's outputs, each 32 dims.
// TODO: time how many parts a block should take on an Arc card.
inline void attend_lists_block(__local ushort (*ks)[GROUP_DIM], __local ushort (*vs)[GROUP_DIM],
                               __local float (*scores)[GROUP_KEYS], bool few, bool bytes, __global const ushort* queries,
                               __global const uchar* keys, __global const uchar* values, __global const float* gates,
                               int gate_stride, int gate_offset, Written out, int heads, int kv_heads, int start,
                               float scale, __global float* parts, int part, int splits, int run,
                               __global const uint* blocks, __global const int* counts, int slots, int block_rows) {
#define D GROUP_DIM
#define T GROUP_KEYS
#define HALF_D (GROUP_DIM / 2)
#define KEYS_EACH (GROUP_KEYS / GROUP_WARPS)
#define DIMS_EACH (LIST_QUERIES * GROUP_DIM / (32 * GROUP_WARPS))
    const int tid = threadIdx_x, side = tid % 2;
    const int group = heads / kv_heads, kv = blockIdx_y, each = (group + LIST_QUERIES - 1) / LIST_QUERIES;
    const int unit = gridDim_x - 1 - blockIdx_x, token = unit / each, query = unit % each * LIST_QUERIES;
    const size_t nth_head = (size_t)token * heads + kv * group + query;
    const int picked = picks_of(token, start + token, counts, slots, block_rows), gathered = picked * block_rows;
    const int rows_seen = rows_of(start + token, true, picked, block_rows);
    part = few ? part_alone(rows_seen, splits) : part;
    const int begin = blockIdx_z * run * part, end = min(begin + run * part, rows_seen);
    if (begin >= end) {
        return;
    }
    __global const uint* const list = blocks + (size_t)token * slots;
    // From a row's number to itself in the unfinished block, whose rows end with the token's own.
    const int unfinished = start + token + 1 - rows_seen;
    // The query and the first key that the thread scores, and the query and the first dim that it sums.
    const int scored = tid % 32 / 2, first_key = tid / 32 * KEYS_EACH;
    const int summed = tid * DIMS_EACH / D, first_dim = tid * DIMS_EACH % D;
    uint q[HALF_D / 2];
    {
        const bool in = query + scored < group;
        __global const uint* from =
            (__global const uint*)(queries + (nth_head + (in ? scored : 0)) * D + side * HALF_D);
        #pragma unroll
        for (int i = 0; i < HALF_D / 2; ++i) {
            q[i] = in ? from[i] : 0u;
        }
    }
    const float factor = scale * 1.4426950408889634f;
    float o[DIMS_EACH], most = -INFINITY, sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < DIMS_EACH; ++i) {
        o[i] = 0.0f;
    }
    const bool in_parts = parts != 0 && (!few || part < rows_seen);
    int nth_part = blockIdx_z * run, ends = begin + part;
    for (int first = begin; first < end; first += T) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = tid; i < T * D / 2; i += 32 * GROUP_WARPS) {
            const int k = i / (D / 2), c = i % (D / 2), row = first + k;
            const bool in = row < end;
            const int block = row / block_rows;
            const int at = row + (in && row < gathered ? block_rows * ((int)list[block] - block) : unfinished);
            const size_t from = (size_t)(in ? at : 0) * kv_heads + kv;
            ((__local uint*)ks[k])[c] = in ? pair_of(keys, bytes, from, c) : 0u;
            ((__local uint*)vs[k])[c] = in ? pair_of(values, bytes, from, c) : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = first_key; k < first_key + KEYS_EACH; ++k) {
            __local const uint* key = (__local const uint*)ks[k] + side * HALF_D / 2;
            float partial = 0.0f;
            #pragma unroll
            for (int i = 0; i < HALF_D / 2; ++i) {
                const uint a = q[i], b = key[i];
                partial = fma(from_f16((ushort)a), from_f16((ushort)b), partial);
                partial = fma(from_f16((ushort)(a >> 16)), from_f16((ushort)(b >> 16)), partial);
            }
            const float whole = partial + shfl_xor_f(partial, 1);
            if (side == 0) {
                scores[scored][k] = first + k < end ? whole * factor : -INFINITY;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float top = most;
        for (int k = 0; k < T; ++k) {
            top = fmax(top, scores[summed][k]);
        }
        const float fade = exp2(most - top);
        most = top;
        float added = 0.0f;
        #pragma unroll
        for (int i = 0; i < DIMS_EACH; ++i) {
            o[i] *= fade;
        }
        for (int k = 0; k < T; ++k) {
            const float e = exp2(scores[summed][k] - top);
            added += e;
            const float weight = from_f16(f2h(e));
            __local const ushort* value = vs[k] + first_dim;
            #pragma unroll
            for (int i = 0; i < DIMS_EACH; ++i) {
                o[i] = fma(weight, from_f16(value[i]), o[i]);
            }
        }
        sum = sum * fade + added;
        if ((few && first + T == ends) || first + T >= end) {
            if (query + summed < group) {
                const size_t at = nth_head + summed;
                __global float* const slot = in_parts ? parts + (at * splits + nth_part) * (D + 2) : 0;
                leave_head(o, DIMS_EACH, first_dim, most, sum, at, gates, gate_stride, gate_offset, out, slot);
            }
            most = -INFINITY, sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < DIMS_EACH; ++i) {
                o[i] = 0.0f;
            }
            nth_part += 1, ends += part;
        }
    }
#undef D
#undef T
#undef HALF_D
#undef KEYS_EACH
#undef DIMS_EACH
}

// attend_groups_block over rows in f16, and in 8 bits.
#define ATTEND_GROUPS(name, bytes)                                                                                 \
    KERNEL_HOLDING void name(__global const ushort* queries, __global const uchar* keys,                           \
                             __global const uchar* values, __global const float* gates, int gate_stride,           \
                             int gate_offset, Written out, int heads, int kv_heads, int tokens, int start,         \
                             float scale, __global float* parts, int part, __global const uchar* mask,             \
                             int mask_stride) {                                                                    \
        /* Aligned for the wide loads that the compilers make of a row's words. */                                 \
        __local ushort ks[GROUP_KEYS][GROUP_DIM] __attribute__((aligned(16)));                                     \
        __local ushort vs[GROUP_KEYS][GROUP_DIM] __attribute__((aligned(16)));                                     \
        attend_groups_block(ks, vs, bytes, queries, keys, values, gates, gate_stride, gate_offset, out, heads,     \
                            kv_heads, tokens, start, scale, parts, part, mask, mask_stride, 0, 0, 0, 0);           \
    }

ATTEND_GROUPS(attend_groups, false)
ATTEND_GROUPS(attend_groups_bytes, true)

// attend_lists_block over rows in f16, and in 8 bits.
#define ATTEND_LISTS(name, bytes)                                                                                  \
    KERNEL_HOLDING void name(__global const ushort* queries, __global const uchar* keys,                           \
                             __global const uchar* values, __global const float* gates, int gate_stride,           \
                             int gate_offset, Written out, int heads, int kv_heads, int start, float scale,        \
                             __global float* parts, int part, __global const uint* blocks,                         \
                             __global const int* counts, int slots, int block_rows) {                              \
        /* Aligned for the wide loads that the compilers make of a row's words. */                                 \
        __local ushort ks[GROUP_KEYS][GROUP_DIM] __attribute__((aligned(16)));                                     \
        __local ushort vs[GROUP_KEYS][GROUP_DIM] __attribute__((aligned(16)));                                     \
        __local float scores[LIST_QUERIES][GROUP_KEYS];                                                            \
        attend_lists_block(ks, vs, scores, false, bytes, queries, keys, values, gates, gate_stride, gate_offset,   \
                           out, heads, kv_heads, start, scale, parts, part, gridDim_z, 1, blocks, counts, slots,   \
                           block_rows);                                                                            \
    }

ATTEND_LISTS(attend_lists, false)
ATTEND_LISTS(attend_lists_bytes, true)

// The same for passes of a few tokens.
#define ATTEND_LISTS_FEW(name, bytes)                                                                              \
    KERNEL_HOLDING void name(__global const ushort* queries, __global const uchar* keys,                           \
                             __global const uchar* values, __global const float* gates, int gate_stride,           \
                             int gate_offset, Written out, int heads, int kv_heads, int start, float scale,        \
                             __global float* parts, int run, int splits, __global const uint* blocks,              \
                             __global const int* counts, int slots, int block_rows) {                              \
        /* Aligned for the wide loads that the compilers make of a row's words. */                                 \
        __local ushort ks[GROUP_KEYS][GROUP_DIM] __attribute__((aligned(16)));                                     \
        __local ushort vs[GROUP_KEYS][GROUP_DIM] __attribute__((aligned(16)));                                     \
        __local float scores[LIST_QUERIES][GROUP_KEYS];                                                            \
        attend_lists_block(ks, vs, scores, true, bytes, queries, keys, values, gates, gate_stride, gate_offset,    \
                           out, heads, kv_heads, start, scale, parts, 0, splits, run, blocks, counts, slots,       \
                           block_rows);                                                                            \
    }

ATTEND_LISTS_FEW(attend_lists_few, false)
ATTEND_LISTS_FEW(attend_lists_few_bytes, true)

// attend_groups_block over the blocks that units of tokens share, in f16, and in 8 bits.
#define ATTEND_SHARED(name, bytes)                                                                                 \
    KERNEL_HOLDING void name(__global const ushort* queries, __global const uchar* keys,                           \
                             __global const uchar* values, __global const float* gates, int gate_stride,           \
                             int gate_offset, Written out, int heads, int kv_heads, int tokens, int start,         \
                             float scale, __global const uint* lists, __global const int* counts, int most,        \
                             int per) {                                                                            \
        /* Aligned for the wide loads that the compilers make of a row's words. */                                 \
        __local ushort ks[GROUP_KEYS][GROUP_DIM] __attribute__((aligned(16)));                                     \
        __local ushort vs[GROUP_KEYS][GROUP_DIM] __attribute__((aligned(16)));                                     \
        attend_groups_block(ks, vs, bytes, queries, keys, values, gates, gate_stride, gate_offset, out, heads,     \
                            kv_heads, tokens, start, scale, 0, 0, 0, 0, lists, counts, most, per);                 \
    }

ATTEND_SHARED(attend_shared, false)
ATTEND_SHARED(attend_shared_bytes, true)

// The most parts of a head that merge_groups takes, and those whose outputs a thread loads at once.
#define MOST_PARTS 512
#define PARTS_AHEAD 8

// Block (token, head), a thread a dim: merges the parts that attend_groups or attend_lists left of the head, `splits`
// slots of up to `part` rows each, over the rows that the token at `start + token` attends over, every one up to its
// own where it has no `slots`; the output, gated as attend_groups gates it, goes to its head of `out`. Where `part` is
// 0 the parts are as attend_lists_few says, and `out` holds the outputs of a token of one part. With `rows` they also
// go there, a token an int8 row.
KERNEL void merge_groups(__global const float* restrict parts, __global const float* restrict gates, int gate_stride,
                         int gate_offset, Written out, __global uchar* restrict rows, int heads, int splits, int part,
                         int start, __global const int* restrict counts, int slots, int block_rows) {
    const int SLOT = GROUP_DIM + 2;
    const int token = blockIdx_x, head = blockIdx_y, d = threadIdx_x;
    const int picked = picks_of(token, start + token, counts, slots, block_rows);
    const int seen = rows_of(start + token, slots > 0, picked, block_rows);
    const bool alone = part == 0;
    part = alone ? part_alone(seen, splits) : part;
    const int used = (seen + part - 1) / part;
    const size_t at = (size_t)token * heads + head, to = at * GROUP_DIM + d;
    __global const float* slot = parts + at * splits * SLOT;
    const bool done = alone && used == 1;
    // The maximum and the sum of each part, which every thread needs: a thread loads one of them.
    __local float2 of_part[MOST_PARTS];
    for (int z = d; z < used && !done; z += GROUP_DIM) {
        of_part[z] = (float2)(slot[z * SLOT], slot[z * SLOT + 1]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float value;
    if (done) {
        if (rows == 0) {
            return;
        }
        value = ((__global const float*)out.at)[to];
    } else {
        float top = -INFINITY;
        for (int z = 0; z < used; z++) {
            top = fmax(top, of_part[z].x);
        }
        float total = 0.0f, sum = 0.0f;
        for (int first = 0; first < used; first += PARTS_AHEAD) {
            float outputs[PARTS_AHEAD];
            #pragma unroll
            for (int i = 0; i < PARTS_AHEAD; i++) {
                outputs[i] = first + i < used ? slot[(first + i) * SLOT + 2 + d] : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < PARTS_AHEAD; i++) {
                if (first + i < used) {
                    const float weight = exp2(of_part[first + i].x - top);
                    total += weight * of_part[first + i].y;
                    sum += weight * outputs[i];
                }
            }
        }
        value = sum / total * (gates != 0 ? sigmoid(gates[at * gate_stride + gate_offset + d]) : 1.0f);
        put(out, to, value);
    }
    if (rows != 0) {
        const int cols = heads * GROUP_DIM;
        round_group(value, rows + token * int8_row_bytes(cols), cols, head * (GROUP_DIM / 32) + d / 32, LANE);
    }
}
