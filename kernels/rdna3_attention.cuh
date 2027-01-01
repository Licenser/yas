// Attention over grouped heads by WMMA, in the place of `attend_groups_block` and `attend_lists_block`.

#pragma once

#include "attention.cuh"
#include "rdna3_heads.cuh"

// `N` chunks of 8 values of heads on their way from the card's memory, zeros where a chunk is none.
template <typename Heads, int N>
struct ComingHeads;

template <int N>
struct ComingHeads<HalfHeads, N> {
    Words4 chunks[N];
    bool in[N];
    HIP_DEVICE void ask(int k, const HalfHeads& heads, size_t head, int c, bool there) {
        chunks[k] = load<Words4>(heads.at + head * GROUP_DIM + 8 * c);
        in[k] = there;
    }
    HIP_DEVICE Words4 halves(int k) const { return in[k] ? chunks[k] : Words4{0, 0, 0, 0}; }
};

template <int N>
struct ComingHeads<ByteHeads, N> {
    Words2 levels[N];
    __half scales[N];
    bool in[N];
    HIP_DEVICE void ask(int k, const ByteHeads& heads, size_t head, int c, bool there) {
        const uint8_t* from = heads.at + head * head_bytes(GROUP_DIM);
        levels[k] = load<Words2>(from + 8 * c);
        scales[k] = reinterpret_cast<const __half*>(from + GROUP_DIM)[8 * c / SCALED];
        in[k] = there;
    }
    // The levels times their scale, as `ByteHeads::copy` rounds them.
    HIP_DEVICE Words4 halves(int k) const {
        const _Float16 scale = hip_cast<_Float16>(in[k] ? scales[k] : __ushort_as_half(0));
        Words4 raised;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Each byte, 128 up, is the low byte of a half from 1024 on.
            const uint32_t two = (levels[k][i / 2] ^ 0x80808080u) >> (16 * (i % 2));
            raised[i] = (two & 0xFFu) | (two & 0xFF00u) << 8 | 0x64006400u;
        }
        return (Words4)(((Halves8)raised - static_cast<_Float16>(1152)) * scale);
    }
};

// The scores of a wave's 16 queries with 16 keys over the 16 * SLICES dims from `16 * first` on, the keys `more` halves
// after the lane's of `keys`.
template <int SLICES, typename Queries>
HIP_DEVICE void add_scores(Floats8& sums, const Queries& queries, const RowOf<GROUP_DIM>& keys, int more,
                           int first) {
#pragma unroll
    for (int s = first; s < first + SLICES; ++s) {
        sums = wmma(queries.slice(s), keys.slice(s, more), sums);
        if (s % SETTLED == SETTLED - 1) {
            settle(sums);
        }
    }
}

// The halves that a score adds up apart, each over half of the dims, in every engine here.
constexpr int SCORE_PARTS = 2, PART_SLICES = GROUP_DIM / 16 / SCORE_PARTS;

// A lane's row of `D` halves in registers: each half of the wave holds 8 of every 16 and gives them the other as they are
// multiplied.
template <int D>
struct HeldRow {
    Words4 own[D / 16];
    // The row at `from`, zeros where it is none.
    HIP_DEVICE void fetch(const __half* from, bool in) {
        const int first = threadIdx.x % 32 / 16 * 8;
#pragma unroll
        for (int s = 0; s < D / 16; ++s) {
            const Words4 values = load<Words4>(from + 16 * s + first);
            own[s] = in ? values : Words4{0, 0, 0, 0};
        }
    }
    HIP_DEVICE Halves16 slice(int s) const { return joined_halves(own[s]); }
};

// `attend_groups_block`, its queries in shared memory or HELD in registers, which leaves room for more blocks: these wait
// for each other's loads, so that a lane HELD has no registers for a tile ahead. Else a tile's values are asked for before its scores and placed
// after them, the next tile's keys before the outputs and placed after those; the weights lie where the keys were.
template <WholeRows Arch, typename Heads, bool SHARED, bool HELD>
__device__ __forceinline__ void attend_groups_block(int group, const __half* queries, Heads keys, Heads values,
                                                    const float* gates, int gate_stride,
                                                    int gate_offset, Written out, int heads, int kv_heads, int tokens,
                                                    int start, float scale, float* parts, int part, const uint8_t* mask,
                                                    int mask_stride, SharedBlocks shared) {
    constexpr int D = GROUP_DIM, T = SHARED ? SHARED_KEYS : GROUP_KEYS, M = GROUP_QUERIES, CHUNKS = D / 8;
    constexpr int THREADS = 32 * GROUP_WARPS, COPIES = T * CHUNKS / THREADS;
    extern __shared__ __align__(16) uint16_t group_tiles[];
    uint16_t* qs = group_tiles;              // [M][D] the queries, unless HELD
    uint16_t* ks = qs + (HELD ? 0 : M * D);  // [T][D] a tile of keys, then the waves' weights over it
    uint16_t* vs = ks + T * D;               // [D][T] a tile of values, by column
    const int tid = threadIdx.x, warp = uniform(tid >> 5), lane = tid & 31, g = lane >> 2, tq = lane & 3;
    static_assert(GROUP_WARPS * WaveWeights<T>::BYTES <= T * D * 2, "the weights take the keys' place");
    const WaveWeights<T> weights{ks + warp * (WaveWeights<T>::BYTES / 2)};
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
    HeldRow<HELD ? D : 16> held;
    if constexpr (HELD) {
        bool in;
        const __half* from = query_at(16 * warp + row_given(lane), in);
        held.fetch(from, in);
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
    // Asks for the tile of rows from `first` of `rows`, those of `entries` where SHARED, zeros past the last token's.
    const auto ask_chunk = [&](auto& into, int slot, int k, const Heads& rows, int first, const uint4& entries) {
        const ChunkOf<T, THREADS> of(k);
        const int row = first + of.row;
        bool in = row < end;
        int at = row;
        if constexpr (SHARED) {
            const int nth = of.row / MASK_BLOCK;
            const unsigned entry = nth == 0 ? entries.x : nth == 1 ? entries.y : nth == 2 ? entries.z : entries.w;
            at = static_cast<int>(entry & ((1u << SHARED_TOKENS) - 1)) * MASK_BLOCK + of.row % MASK_BLOCK;
            // The rows of an unfinished block past the last token are still to be written.
            in = at <= start + last;
        }
        into.ask(slot, rows, static_cast<size_t>(in ? at : 0) * kv_heads + kv, of.chunk, in);
    };
    ComingHeads<Heads, COPIES> coming;
    const auto ask = [&](const Heads& rows, int first, const uint4& entries) {
#pragma unroll
        for (int k = 0; k < COPIES; k++) {
            ask_chunk(coming, k, k, rows, first, entries);
        }
    };
    const auto place_key = [&](unsigned thread, int k, const Words4& halves) {
        const ChunkOf<T, THREADS> of(k, thread);
        stage(ks + chunk_at(of.row, of.chunk), halves);
    };
    const auto place_value = [&](unsigned thread, int k, const Words4& halves) {
        const ChunkOf<T, THREADS> of(k, thread);
        stage_by_column<T>(vs, of.row, of.chunk, halves);
    };
    const auto place_keys = [&] {
        const unsigned thread = anew(tid);
#pragma unroll
        for (int k = 0; k < COPIES; k++) {
            place_key(thread, k, coming.halves(k));
        }
    };
    const auto place_values = [&] {
        const unsigned thread = anew(tid);
#pragma unroll
        for (int k = 0; k < COPIES; k++) {
            place_value(thread, k, coming.halves(k));
        }
    };
    // Asks for a tile of rows and gives each chunk to `place` before the next is loaded.
    const auto bring = [&](const Heads& rows, int first, const uint4& entries, const auto& place) {
#pragma unroll
        for (int k = 0; k < COPIES; k++) {
            ComingHeads<Heads, 1> one;
            ask_chunk(one, 0, k, rows, first, entries);
            place(anew(tid), k, one.halves(0));
            asm volatile("" ::: "memory");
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
        if constexpr (HELD) {
            bring(keys, first, entries, place_key);
        } else {
            ask(keys, first, entries);
            place_keys();
            ask(values, first, entries);
        }
    }
    // The lane's two rows of a fragment are queries `own_query` and the eighth after it: each one's token, the last
    // for a row past the tokens, and the keys it sees, up to its own position.
    const int own_query = query + 16 * warp + g;
    int token[2], limit[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        token[i] = min((own_query + 8 * i) / group, last);
        limit[i] = SHARED ? start + token[i] : min(start + token[i], end - 1);
    }
    const float factor = scale * 1.4426950408889634f;
    Floats8 o[D / 16] = {};
    float most[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
#pragma unroll 1
    while (first < end) {
        const int following = picked(first + T);
        unsigned row_bits[2] = {0xffu, 0xffu};
        if (!SHARED && mask != nullptr) {
            row_bits[0] = *bytes_at(first, token[0]);
            row_bits[1] = *bytes_at(first, token[1]);
        }
        __syncthreads();
        float s[T / 8][4];
        const RowOf<D> own_queries(qs + 16 * warp * D, anew(row_given(lane))), own_keys(ks, anew(column_given(lane)));
#pragma unroll
        for (int n = 0; n < T / 16; n++) {
            Floats8 sums[SCORE_PARTS] = {};
#pragma unroll
            for (int half = 0; half < SCORE_PARTS; half++) {
                if constexpr (HELD) {
                    add_scores<PART_SLICES>(sums[half], held, own_keys, 16 * n * D, half * PART_SLICES);
                } else {
                    add_scores<PART_SLICES>(sums[half], own_queries, own_keys, 16 * n * D, half * PART_SLICES);
                }
            }
            as_scores(sums[0] + sums[1], s + 2 * n);
        }
        if constexpr (HELD) {
            bring(values, first, entries, place_value);
        } else {
            place_values();
        }
        uint4 ahead{};
        if (following < end) {
            ahead = entries_at(following);
            if constexpr (!HELD) {
                ask(keys, following, ahead);
            }
        }
        __syncthreads();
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
        float added[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
            float e[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                e[k] = exp2f(s[n][k] - base[k >> 1]);
                added[k >> 1] += e[k];
            }
            weights.put(n, e);
        }
        weights.put_factors(fade);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] = sum[i] * fade[i] + added[i];
        }
        const Floats8 fades = weights.own_factors();
#pragma unroll
        for (int j = 0; j < D / 16; j++) {
            o[j] *= fades;
        }
        add_outputs(o, weights, vs, 0);
        __syncthreads();
        if (following < end) {
            if constexpr (HELD) {
                bring(keys, following, ahead, place_key);
            } else {
                place_keys();
                ask(values, following, ahead);
            }
        }
        first = following;
        entries = ahead;
    }
    float left[D / 8][4];
#pragma unroll
    for (int j = 0; j < D / 16; j++) {
        as_scores(o[j], left + 2 * j);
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
        leave_head(left, i, 0, most[i], sum[i], at, gates, gate_stride, gate_offset, out, slot);
    }
}

// `attend_lists_block` by WMMA, whose operands are 16 keys: each wave scores half of a tile's keys over half of the dims,
// so that the waves score all of them together and a wave holds its half of the queries in registers. A tile's values
// are asked for before its scores and placed after them, the next tile's keys before the outputs and placed after those.
template <WholeRows Arch, typename Heads, bool FEW, bool TOGETHER = false>
__device__ __forceinline__ void attend_lists_block(const __half* queries, Heads keys, Heads values, const float* gates,
                                                   int gate_stride, int gate_offset, Written out, int heads,
                                                   int kv_heads, int start, float scale, float* parts, int part,
                                                   int splits, int run, const unsigned* blocks, const int* counts,
                                                   int slots, int block_rows) {
    constexpr int D = GROUP_DIM, T = GROUP_KEYS, WARPS = GROUP_WARPS, COLUMNS = D / 8 / WARPS, THREADS = 32 * WARPS;
    constexpr int COPIES = T * (D / 8) / THREADS;
    static_assert(T == 32 && WARPS == 2 * SCORE_PARTS, "a lane a row, and 16 keys a wave");
    static_assert(fit_beside<Arch>(3, 2 * T), "three blocks beside each other with a tile of each");
    extern __shared__ __align__(16) uint16_t list_tiles[];
    uint16_t* ks = list_tiles;   // [T][D] a tile of keys
    uint16_t* vs = ks + T * D;   // [D][T] a tile of values, by column
    // What the waves score for each other, and each one's weights: 5 KiB beside the launch's shared memory.
    __shared__ __align__(16) float4 passed[WARPS][2][32];
    __shared__ __align__(16) uint16_t weighed[WARPS][WaveWeights<T>::BYTES / 2];
    const int tid = threadIdx.x, warp = uniform(tid >> 5), lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const WaveWeights<T> weights{weighed[warp]};
    // The keys and the dims of the wave's scores.
    const int scored = warp % 2 * 16, first_slice = warp / 2 * PART_SLICES;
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
    // The wave's half of the queries as operands of the products, zeros past the group's.
    Halves16 q[PART_SLICES];
    {
        const int r = row_given(lane);
        const bool in = query + r < group;
        const __half* from = queries + (nth_head + (in ? r : 0)) * D + 16 * first_slice;
#pragma unroll
        for (int s = 0; s < PART_SLICES; s++) {
            const Halves16 slice = halves_of(load<Words4>(from + 16 * s), load<Words4>(from + 16 * s + 8));
            q[s] = in ? slice : Halves16(0);
        }
    }
    const unsigned* const list = blocks + static_cast<size_t>(token) * slots;
    // From a row's number to itself in the unfinished block, whose rows end with the token's own.
    const int unfinished = start + token + 1 - rows_seen;
    // Asks for the lane's row of `rows` in the tile from `first`, zeros past the last.
    ComingHeads<Heads, COPIES> coming;
    const auto ask = [&](const Heads& rows, int first) {
        const int row = first + lane;
        // The usual blocks divide by a constant, a shift, and single rows by none.
        const int block = block_rows == MASK_BLOCK ? row / MASK_BLOCK : block_rows == 1 ? row : row / block_rows;
        const bool in = row < end;
        const int found = row + (in && row < gathered ? block_rows * (static_cast<int>(list[block]) - block) : unfinished);
        const size_t head = static_cast<size_t>(in ? found : 0) * kv_heads + blockIdx.y;
#pragma unroll
        for (int k = 0; k < COPIES; k++) {
            coming.ask(k, rows, head, ChunkOf<T, THREADS>(k).chunk, in);
        }
    };
    const auto place_keys = [&] {
        const unsigned thread = anew(tid);
#pragma unroll
        for (int k = 0; k < COPIES; k++) {
            const ChunkOf<T, THREADS> of(k, thread);
            stage(ks + chunk_at(of.row, of.chunk), coming.halves(k));
        }
    };
    const auto place_values = [&] {
        const unsigned thread = anew(tid);
#pragma unroll
        for (int k = 0; k < COPIES; k++) {
            const ChunkOf<T, THREADS> of(k, thread);
            stage_by_column<T>(vs, of.row, of.chunk, coming.halves(k));
        }
    };
    ask(keys, begin);
    place_keys();
    ask(values, begin);
    const float factor = scale * 1.4426950408889634f;
    float* const parts_of = !alone || part < rows_seen ? parts : nullptr;
    int nth_part = split * run;
    [[maybe_unused]] int ends = begin + part;
    Floats8 o[COLUMNS / 2] = {};
    float most[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    // Leaves the part the wave has summed.
    const auto leave = [&]() {
        float left[COLUMNS][4];
#pragma unroll
        for (int j = 0; j < COLUMNS / 2; j++) {
            as_scores(o[j], left + 2 * j);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
            const int r = g + 8 * i;
            if (query + r < group) {
                const size_t at = nth_head + r, own = nth_part - split * run;
                const size_t slot = TOGETHER ? own * LIST_QUERIES + r : at * splits + nth_part;
                leave_head(left, i, COLUMNS * warp, most[i], sum[i], at, gates, gate_stride, gate_offset, out,
                           parts_of != nullptr ? parts_of + slot * (GROUP_DIM + 2) : nullptr);
            }
        }
    };
#pragma unroll 1
    for (int first = begin; first < end; first += T) {
        __syncthreads();
        Floats8 half = 0.0f;
        const RowOf<D> own_keys(ks + scored * D + 16 * first_slice, anew(column_given(lane)));
#pragma unroll
        for (int s = 0; s < PART_SLICES; s++) {
            half = wmma(q[s], own_keys.slice(s), half);
            if (s % SETTLED == SETTLED - 1) {
                settle(half);
            }
        }
        float own[2][4];
        as_scores(half, own);
#pragma unroll
        for (int n = 0; n < 2; n++) {
            passed[warp][n][lane] = make_float4(own[n][0], own[n][1], own[n][2], own[n][3]);
        }
        place_values();
        const bool more = first + T < end;
        if (more) {
            ask(keys, first + T);
        }
        __syncthreads();
        float s[T / 8][4], top[2] = {most[0], most[1]};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
            // The halves of the dims add up as in `attend_groups_block`.
            const float4 low = passed[n / 2][n % 2][lane], high = passed[n / 2 + 2][n % 2][lane];
            const float scores[4] = {low.x + high.x, low.y + high.y, low.z + high.z, low.w + high.w};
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
        float added[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < T / 8; n++) {
            float e[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                e[k] = exp2f(s[n][k] - top[k >> 1]);
                added[k >> 1] += e[k];
            }
            weights.put(n, e);
        }
        weights.put_factors(fade);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] = sum[i] * fade[i] + added[i];
        }
        const Floats8 fades = weights.own_factors();
#pragma unroll
        for (int j = 0; j < COLUMNS / 2; j++) {
            o[j] *= fades;
        }
        add_outputs(o, weights, vs, 8 * COLUMNS * warp);
        // Every wave has scored the tile, so the next one's keys may take its place.
        if (more) {
            place_keys();
            ask(values, first + T);
        }
        if constexpr (FEW) {
            if (first + T == ends || !more) {
                leave();
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    most[i] = -INFINITY, sum[i] = 0.0f;
                }
#pragma unroll
                for (int j = 0; j < COLUMNS / 2; j++) {
                    o[j] = 0.0f;
                }
                nth_part += 1, ends += part;
            }
        }
    }
    if constexpr (!FEW) {
        leave();
    }
}
