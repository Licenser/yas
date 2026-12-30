// Attention over keys that all heads of a token share, each with its value inside, on the tensor cores, and the merge of
// the parts that split keys leave.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "architecture.cuh"
#include "halves.cuh"
#include "int8.cuh"
#include "reduce.cuh"

// The pair `a`, `b` turned by `cos` and `sin`, back when `direction` is -1, as the host turns it.
__device__ __forceinline__ float2 turn(float a, float b, float cos, float sin, float direction) {
    sin *= direction;
    return make_float2(__fsub_rn(__fmul_rn(a, cos), __fmul_rn(b, sin)),
                       __fadd_rn(__fmul_rn(a, sin), __fmul_rn(b, cos)));
}

// `value`, one of a block of 32 held one a lane, rounded to e4m3 by the power of two that fits the
// block's largest magnitude under 448.
// TODO: multiply by the scale's inverse, as the tiles do, and time that on each architecture.
template <E4m3Conversions E4m3>
__device__ __forceinline__ float fp8(float value) {
    const float scale = pow2_ceil(fmaxf(warp_max(fabsf(value)), 1e-4f) * (1.0f / FP8_MAX));
    return E4m3::nearest(E4m3::within(value / scale)) * scale;
}

// The bytes of a row of `dim` values in 4 bits: `attention::fours` tells how they lie.
__device__ __forceinline__ size_t fours_bytes(int dim) { return (dim / 2 + dim / 16 + 3) & ~3; }

// Floats a part leaves for a head: its running maximum, its total weight at that maximum, and its
// weighted sum of `head_dim` values.
__device__ __forceinline__ size_t part_floats(int head_dim) { return static_cast<size_t>(head_dim) + 2; }

// Where attend_tiles writes the heads: in groups of `heads`, each group's tokens in rows of their own, of f16 where
// `half`, else of floats.
struct HeadGroups {
    void* at[8];
    int heads;
    int half;

    // Where the row of head `head` of token `t` starts in its group's values.
    __device__ __forceinline__ size_t start(int t, int head, int dims) const {
        return (static_cast<size_t>(t) * heads + head % heads) * dims;
    }

    // Writes `value` to dim `d` of head `head` of token `t`.
    __device__ __forceinline__ void put(int t, int head, int dims, int d, float value) const {
        Written{at[head / heads], half}.put(start(t, head, dims) + d, value);
    }

    // Writes `low` and `high` to the even dim `d` and the one after it of head `head` of token `t`.
    __device__ __forceinline__ void put_pair(int t, int head, int dims, int d, float low, float high) const {
        Written{at[head / heads], half}.put_pair(start(t, head, dims) + d, low, high);
    }
};

// Block (token, eight heads, 32 dims), a warp a head: the softmax of the head's sink and its parts in order, turned
// back and, when `round`, rounded to e4m3, into `out` where it has an address and, given `rows`, into plain int8 rows of
// `cols` values. `counts` gives a token's keys, and `sinks` a head's sink.
// TODO: let merge_groups in attention.cuh write int8 rows too, in place of a launch that rounds after it.
template <Architecture Arch, typename Counts, typename Sinks>
__device__ __forceinline__ void attend_merge_block(const HeadGroups& out, const float* parts, const Counts& counts,
                                                   int part, int most_parts, const Sinks& sinks,
                                                   const float* rotations, int heads, int head_dim, int rope,
                                                   int round, uint8_t* rows, int cols) {
    constexpr int AHEAD = 16;
    const int token = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int head = blockIdx.y * 8 + warp, d = 32 * blockIdx.z + lane;
    if (head >= heads) {
        return;
    }
    const float* slots = parts + (static_cast<size_t>(token) * heads + head) * most_parts * part_floats(head_dim);
    const auto slot = [&](int p) { return slots + p * part_floats(head_dim); };
    // Several parts load at once, the first of them beside the token's count, then add up in order.
    float most[AHEAD], sum[AHEAD], ahead[AHEAD];
    const auto load = [&](int first) {
#pragma unroll
        for (int k = 0; k < AHEAD; ++k) {
            const bool in = first + k < most_parts;
            const float* from = slot(in ? first + k : 0);
            most[k] = from[0];
            sum[k] = from[1];
            ahead[k] = from[2 + d];
        }
    };
    load(0);
    const float sink = sinks(head), own = slot(lane < most_parts ? lane : 0)[0];
    const int tail = head_dim - rope;
    const float* rotation = rotations + static_cast<size_t>(token) * rope;
    const float2 by = d >= tail ? reinterpret_cast<const float2*>(rotation)[(d - tail) / 2] : make_float2(1.0f, 0.0f);
    const int used = (counts(token) + part - 1) / part;
    // The largest maximum first, so that every part's weight is known before its sums are added.
    float top = lane < used ? fmaxf(sink, own) : sink;
    for (int p = lane + 32; p < used; p += 32) {
        top = fmaxf(top, slot(p)[0]);
    }
    top = warp_max(top);
    // The sink starts the softmax: its weight is one at its own score.
    float total = expf(sink - top), acc = 0.0f;
    for (int first = 0; first < used; first += AHEAD) {
        if (first > 0) {
            load(first);
        }
#pragma unroll
        for (int k = 0; k < AHEAD; ++k) {
            if (first + k < used) {
                const float take = expf(most[k] - top);
                total += sum[k] * take;
                acc += ahead[k] * take;
            }
        }
    }
    float value = acc / total;
    // A rotated pair sits in neighbouring lanes, its first value in the even one.
    const float partner = __shfl_xor_sync(0xffffffffu, value, 1);
    if (d >= tail) {
        const float2 turned =
            lane % 2 == 0 ? turn(value, partner, by.x, by.y, -1.0f) : turn(partner, value, by.x, by.y, -1.0f);
        value = lane % 2 == 0 ? turned.x : turned.y;
    }
    if (round) {
        value = fp8<typename Arch::E4m3>(value);
    }
    if (out.at[0] != nullptr) {
        out.put(token, head, head_dim, d, value);
    }
    if (rows != nullptr) {
        const size_t at = (static_cast<size_t>(token) * heads + head) * head_dim + d;
        round_group(value, rows + at / cols * int8_row_bytes(cols), cols, static_cast<int>(at % cols) / 32, lane);
    }
}

// The shared memory (BYTES) of attention over keys that the heads share, and a thread's place in its block of a warp for
// 4 of its HEADS heads, 32 or 16. The first D of the KEY dims of a key, 512 or 576, are its value.
template <Architecture Arch, int HEADS, int KEY = 512>
struct TileAttention {
    // The dims of a value, the keys of a tile, and the tiles of keys in shared memory: with copies that land later a
    // ring of three or of the two wider ones that fit, else the one tile that fits beside the softmax in 64 KB.
    static constexpr int D = 512, T = 32, TILES = Arch::STAGES > 2 ? (KEY > D ? 2 : 3) : 1;
    // The halves of 16 heads, the keys of a tile a thread copies its share of, and the dims a warp sums.
    static constexpr int HALVES = HEADS / 16, EACH = T / HEADS, DIMS = D / (HEADS / 4);
    static constexpr int BYTES = TILES * T * KEY * 2 + 32 * T * 2 + 4 * 32 * 4 + 32 * 4;
    uint16_t* ks;  // [TILES][T][KEY] tiles of keys, 16-byte chunks swizzled by row; the queries before the first
    uint16_t* ps;  // [32][T] the softmax of a tile, swizzled likewise
    float* red;    // [4][32] each quarter of the tile's maxima of the scores, at the end of the sums
    float* al;     // [32] the factors of the sums so far
    int tid, warp, lane;
    int g, tq;     // the lane's row of 8 and pair of columns of 4 in an mma
    int half;      // the 16 heads whose scores the warp has
    int quarter;   // the 8 keys of a tile whose scores the warp has
    int r8, c8;    // the row and the chunk of 8 the lane names for ldmatrix_x4

    __device__ __forceinline__ TileAttention(float* sm) {
        ks = reinterpret_cast<uint16_t*>(sm);
        ps = ks + TILES * T * KEY;
        red = reinterpret_cast<float*>(ps + 32 * T);
        al = red + 4 * 32;
        tid = threadIdx.x;
        warp = tid >> 5;
        lane = tid & 31;
        g = lane >> 2;
        tq = lane & 3;
        half = warp % HALVES;
        quarter = warp / HALVES;
        r8 = (lane & 7) + 8 * ((lane >> 3) & 1);
        c8 = lane >> 4;
    }
    // Chunk c of 8 halves of row r of a tile, swizzled so that 8 rows at one chunk fall in distinct banks.
    __device__ __forceinline__ static int at(int r, int c) { return r * KEY + 8 * (c ^ (r & 7)); }
    // Chunk c of row r of the softmax.
    __device__ __forceinline__ static int at_p(int r, int c) { return r * T + 8 * (c ^ ((r >> 1) & 3)); }
    // Four dims of a query's each run of 32.
    using Query = float4[KEY / 32];
    // The operands of the mma for 16 queries.
    using Queries = uint32_t[KEY / 16][4];
    // The thread's v of its query, dims 4 (tid & 7) on of each run, times scale as f16 into qs, then the warp's 16 heads
    // into registers as mma operands.
    __device__ __forceinline__ void hold_queries(const Query& v, float scale, uint16_t* qs, Queries& q) {
#pragma unroll
        for (int i = 0; i < KEY / 32; i++) {
            const float4 a = v[i];
            *reinterpret_cast<ushort4*>(qs + at(tid >> 3, 4 * i + (tid & 7) / 2) + 4 * (tid & 1)) =
                make_ushort4(f2h(a.x * scale), f2h(a.y * scale), f2h(a.z * scale), f2h(a.w * scale));
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < KEY / 16; s++) {
            Arch::ldmatrix_x4(q[s], qs + at(16 * half + r8, 2 * s + c8));
        }
    }
    // Holds the queries x, their last `rope` dims, at most 64, turned by the token's `rotation`.
    __device__ __forceinline__ void load_queries(const float* x, const float* rotation, int rope, float scale,
                                                 uint16_t* qs, Queries& q) {
        static_assert(KEY == D);
        constexpr int ROPED = 64;
        const int row = tid >> 3, tail = D - rope;
        Query v;
        float2 by[ROPED / 16];
#pragma unroll
        for (int i = 0; i < 16; i++) {
            v[i] = *reinterpret_cast<const float4*>(x + row * D + 32 * i + 4 * (tid & 7));
        }
        // The thread's four dims of each of the last ROPED / 32 runs of 32 are two pairs.
#pragma unroll
        for (int i = 0; i < ROPED / 16; i++) {
            const int d = D - ROPED + 32 * (i / 2) + 4 * (tid & 7) + 2 * (i % 2);
            by[i] = d >= tail ? *reinterpret_cast<const float2*>(rotation + d - tail) : make_float2(1.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < ROPED / 16; i++) {
            const int d = D - ROPED + 32 * (i / 2) + 4 * (tid & 7) + 2 * (i % 2);
            float4& four = v[16 - ROPED / 32 + i / 2];
            float &first = i % 2 == 0 ? four.x : four.z, &second = i % 2 == 0 ? four.y : four.w;
            if (d >= tail) {
                const float2 turned = turn(first, second, by[i].x, by[i].y, 1.0f);
                first = turned.x;
                second = turned.y;
            }
        }
        hold_queries(v, scale, qs, q);
    }
    // The rows of the thread's keys in the tile of the list sel, which has room for n more.
    struct Rows {
        unsigned at[EACH];
    };
    __device__ __forceinline__ Rows key_rows(const unsigned* sel, int n) const {
        Rows rows;
#pragma unroll
        for (int e = 0; e < EACH; e++) {
            const int j = (tid >> 3) + HEADS * e;
            rows.at[e] = j < n ? sel[j] : 0u;
        }
        return rows;
    }
    // Starts to copy the thread's share of row j of a tile from the f16 of a key, zeros where it is not `in`.
    __device__ __forceinline__ void copy_key(uint16_t* to, int j, const uint16_t* from, bool in) const {
#pragma unroll
        for (int i = 0; i < KEY / 64; i++) {
            Arch::copy_16(to + at(j, 8 * i + (tid & 7)), from + 64 * i, in ? 16 : 0);
        }
    }
    // The thread's 64 values of each of its compressed rows in a tile, in 4 bits, with their scales.
    struct Fours {
        uint4 values[EACH][2];
        uint32_t scales[EACH];
        bool in[EACH];
    };
    // Starts to copy a tile of keys, the thread's the rows `rows`, of which n are left, where they are of the `own`
    // rows of `keys`; those of `compressed` after them start on their way to registers, for `store_fours`.
    __device__ __forceinline__ Fours load_keys(uint16_t* to, const uint16_t* keys, const uint8_t* compressed,
                                               unsigned own, const Rows& rows, int n) {
        Fours fours;
#pragma unroll
        for (int e = 0; e < EACH; e++) {
            const int j = (tid >> 3) + HEADS * e;
            const bool in = j < n;
            const unsigned row = in ? rows.at[e] : 0u;
            fours.in[e] = row >= own;
            if (fours.in[e]) {
                const uint8_t* from = compressed + (row - own) * fours_bytes(D);
                fours.values[e][0] = reinterpret_cast<const uint4*>(from)[2 * (tid & 7)];
                fours.values[e][1] = reinterpret_cast<const uint4*>(from)[2 * (tid & 7) + 1];
                fours.scales[e] = reinterpret_cast<const uint32_t*>(from + D / 2)[tid & 7];
            } else {
                copy_key(to, j, keys + static_cast<size_t>(row) * D + 8 * (tid & 7), in);
            }
        }
        return fours;
    }
    // Two of the f16 whose high bytes `high` holds, those that `pick` names, times `scale`; their low bytes are 0.
    __device__ __forceinline__ static uint32_t scaled_pair(uint32_t high, uint32_t pick, __half2 scale) {
        const uint32_t bits = __byte_perm(high, 0, pick);
        const __half2 pair = __hmul2(*reinterpret_cast<const __half2*>(&bits), scale);
        return *reinterpret_cast<const uint32_t*>(&pair);
    }
    // Four values in the lowest 16 bits of `codes`, times `scale`, as f16.
    __device__ __forceinline__ static uint2 four_fours(uint32_t codes, __half2 scale) {
        // The high bytes of the magnitudes' f16, 0 0.5 1 1.5 and 2 3 4 6, then those of the signs.
        const uint32_t high = __byte_perm(0x3E3C3800, 0x46444240, codes) | __byte_perm(0x8000, 0, codes >> 3 & 0x1111);
        return make_uint2(scaled_pair(high, 0x1404, scale), scaled_pair(high, 0x3424, scale));
    }
    // Writes the compressed rows of the tile that `fours` holds as f16. A row's threads each write another of 8
    // neighbouring chunks at a time, which lie in distinct banks: chunk i ^ u of thread u's 8 as its i-th.
    __device__ __forceinline__ void store_fours(uint16_t* to, const Fours& fours) {
        const int u = tid & 7;
#pragma unroll
        for (int e = 0; e < EACH; e++) {
            if (!fours.in[e]) {
                continue;
            }
            const int j = (tid >> 3) + HEADS * e;
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const uint4 four = u & 4 ? fours.values[e][1 - half] : fours.values[e][half];
                const uint4 pairs = u & 2 ? make_uint4(four.z, four.w, four.x, four.y) : four;
                const uint4 words = u & 1 ? make_uint4(pairs.y, pairs.x, pairs.w, pairs.z) : pairs;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int chunk = (4 * half + k) ^ u;
                    const uint32_t word = k == 0 ? words.x : k == 1 ? words.y : k == 2 ? words.z : words.w;
                    const __half2 scale = __half2half2(Arch::E4m3::half((fours.scales[e] >> (8 * (chunk / 2))) & 0xff));
                    const uint2 low = four_fours(word, scale), high = four_fours(word >> 16, scale);
                    *reinterpret_cast<uint4*>(to + at(j, 8 * u + chunk)) = make_uint4(low.x, low.y, high.x, high.y);
                }
            }
        }
    }
    // The scores of the warp's 16 heads and 8 keys over all dims, Q K^T, with those past n at minus infinity;
    // their maxima by head go to red.
    __device__ __forceinline__ void score(const uint16_t* keys, const Queries& q, int n, float (&s)[4]) {
        float c[2][4] = {};
        const int row = 8 * quarter + (lane & 7);
#pragma unroll
        for (int k = 0; k < KEY / 16; k += 2) {
            uint32_t b[4];
            Arch::ldmatrix_x4(b, keys + at(row, 2 * k + (lane >> 3)));
            Arch::mma_f16(c[0], q[k], b[0], b[1]);
            Arch::mma_f16(c[1], q[k + 1], b[2], b[3]);
        }
        const int key = 8 * quarter + 2 * tq;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            s[e] = key + (e & 1) < n ? c[0][e] + c[1][e] : -INFINITY;
        }
        float m[2] = {fmaxf(s[0], s[1]), fmaxf(s[2], s[3])};
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], o));
            }
        }
        if (tq == 0) {
            red[32 * quarter + 16 * half + g] = m[0];
            red[32 * quarter + 16 * half + g + 8] = m[1];
        }
    }
    // The softmax of the scores into ps, with the maxima mx so far and the lane's share of the sums.
    __device__ __forceinline__ void softmax(const float (&s)[4], float (&mx)[2], float (&sum)[2]) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int h = 16 * half + g + 8 * i;
            const float top = fmaxf(fmaxf(mx[i], fmaxf(red[h], red[32 + h])), fmaxf(red[64 + h], red[96 + h]));
            // The fast exponent errs far less than the f16 the softmax is rounded to.
            const float a = __expf(mx[i] - top);
            const float p0 = __expf(s[2 * i] - top), p1 = __expf(s[2 * i + 1] - top);
            mx[i] = top;
            sum[i] = sum[i] * a + (p0 + p1);
            *reinterpret_cast<uint32_t*>(ps + at_p(h, quarter) + 2 * tq) = pack_halves(p0, p1);
            if (quarter == 0 && tq == 0) {
                al[h] = a;
            }
        }
    }
    // Adds the lanes' shares of the softmax's sums, by quarter into red.
    __device__ __forceinline__ void gather_sums(float (&sum)[2]) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
        }
        if (tq == 0) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                red[32 * quarter + 16 * half + g + 8 * i] = sum[i];
            }
        }
    }
    // Sums a thread keeps: of its halves' heads, by 8 of the warp's dims.
    using Sums = float[HALVES][DIMS / 8][4];
    // acc = acc rescaled + P V. A warp has the block's heads and DIMS dims.
    __device__ __forceinline__ void add_values(const uint16_t* values, Sums& acc) {
#pragma unroll
        for (int h = 0; h < HALVES; h++) {
            const float lo = al[16 * h + g], hi = al[16 * h + g + 8];
#pragma unroll
            for (int j = 0; j < DIMS / 8; j++) {
                acc[h][j][0] *= lo;
                acc[h][j][1] *= lo;
                acc[h][j][2] *= hi;
                acc[h][j][3] *= hi;
            }
        }
#pragma unroll
        for (int k = 0; k < T; k += 16) {
            uint32_t pa[HALVES][4];
#pragma unroll
            for (int h = 0; h < HALVES; h++) {
                Arch::ldmatrix_x4(pa[h], ps + at_p(16 * h + r8, k / 8 + c8));
            }
#pragma unroll
            for (int j = 0; j < DIMS / 8; j += 2) {
                uint32_t v[4];
                Arch::ldmatrix_x4_trans(v, values + at(k + r8, DIMS / 8 * warp + j + c8));
#pragma unroll
                for (int h = 0; h < HALVES; h++) {
                    Arch::mma_f16(acc[h][j], pa[h], v[0], v[1]);
                    Arch::mma_f16(acc[h][j + 1], pa[h], v[2], v[3]);
                }
            }
        }
    }
    // Leaves the running maxima mx, the sums of the softmax and acc, not yet divided by them, in the block's slot of
    // each of its heads in `parts`, as attend_part does.
    __device__ __forceinline__ void store_part(float* parts, int t, int h0, int heads, int most_parts,
                                               const float (&mx)[2], const Sums& acc) {
        const auto slot = [&](int head) {
            return parts + ((static_cast<size_t>(t) * heads + h0 + head) * most_parts + blockIdx.y) * (D + 2);
        };
#pragma unroll
        for (int h = 0; h < HALVES; h++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float* to = slot(16 * h + g + 8 * r) + 2;
#pragma unroll
                for (int j = 0; j < DIMS / 8; j++) {
                    *reinterpret_cast<float2*>(to + DIMS * warp + 8 * j + 2 * tq) =
                        make_float2(acc[h][j][2 * r], acc[h][j][2 * r + 1]);
                }
            }
        }
        if (quarter == 0 && tq == 0) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int head = 16 * half + g + 8 * r;
                float* to = slot(head);
                to[0] = mx[r];
                to[1] = (red[head] + red[32 + head]) + (red[64 + head] + red[96 + head]);
            }
        }
    }
    // Stores acc over the sums of the softmax to out, turned back by the cosines and sines cs of the dims from
    // `off`, and when `round` rounded to e4m3 in blocks of 32 dims of a head: the 8 values each of its row's 4 lanes.
    __device__ __forceinline__ void store(const HeadGroups& out, int t, int h0, const float* cs, int off, bool round,
                                          const Sums& acc) {
#pragma unroll
        for (int h = 0; h < HALVES; h++) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int head = 16 * h + g + 8 * r;
                const float f = 1.f / ((red[head] + red[32 + head]) + (red[64 + head] + red[96 + head]));
#pragma unroll
                for (int b = 0; b < DIMS / 32; b++) {
                    float o[4][2];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int d = DIMS * warp + 32 * b + 8 * j + 2 * tq;
                        const float v0 = acc[h][4 * b + j][2 * r] * f, v1 = acc[h][4 * b + j][2 * r + 1] * f;
                        const float2 u =
                            d >= off ? *reinterpret_cast<const float2*>(cs + d - off) : make_float2(1.f, 0.f);
                        o[j][0] = v0 * u.x + v1 * u.y;
                        o[j][1] = v1 * u.x - v0 * u.y;
                    }
                    if (round) {
                        float amax = 0.0f;
#pragma unroll
                        for (int k = 0; k < 8; k++) {
                            amax = fmaxf(amax, fabsf(o[k / 2][k % 2]));
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        // A power of two, so that multiplying by its inverse divides exactly.
                        const float scale = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / FP8_MAX));
                        Arch::E4m3::round_eight(o, scale, pow2_inverse(scale));
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        out.put_pair(t, h0 + head, D, DIMS * warp + 32 * b + 8 * j + 2 * tq, o[j][0], o[j][1]);
                    }
                }
            }
        }
    }
};
