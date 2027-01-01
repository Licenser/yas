// Attention over keys that a token's heads share by WMMA: `TileAttention` in the operands and sums of whole rows.

#pragma once

#include "key_tiles.cuh"
#include "rdna3_heads.cuh"

// The struct it is made of holds the shared memory, the keys on their way there, the softmax and the outputs in a warp's
// fragments. WMMA takes 16 keys: each wave scores 16 of a tile's keys over every other 16 dims, and the two waves with the
// same keys add up each other's scores of 8, so a wave holds half of its queries' dims in registers.
template <WholeRows Arch, int HEADS, int KEY>
struct TileAttention<Arch, HEADS, KEY> : TileAttention<AsWarps<Arch>, HEADS, KEY> {
    using Base = TileAttention<AsWarps<Arch>, HEADS, KEY>;
    using Base::D, Base::T, Base::HALVES, Base::DIMS;
    using typename Base::Queries, typename Base::Query;
    // The sums of a wave's heads by 16 of its dims, those of 8 heads a lane.
    using Sums = Floats8[HALVES][DIMS / 16];
    // TODO: time queries held once for both halves of a wave: RDNA 3 holds them twice, and 576 dims spill.
    static_assert(Base::TILES == 1 && DIMS % 16 == 0);

    HIP_DEVICE TileAttention(float* sm) : Base(sm) {}

    // The wave's half of the dims of its 16 heads' queries from shared memory at `qs`: slice `2 * k + quarter % 2` of 16
    // dims as `q[2 * k]` and `q[2 * k + 1]`.
    HIP_DEVICE void hold(const uint16_t* qs, Queries& q) const {
        const int row = 16 * this->half + row_given(this->lane), part = this->quarter % 2;
#pragma unroll
        for (int k = 0; k < KEY / 16; ++k) {
            const Words4 words = load_staged<Words4>(qs + Base::at(row, 2 * (k / 2 * 2 + part) + k % 2));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q[k][i] = words[i];
            }
        }
    }
    HIP_DEVICE void hold_queries(const Query& v, float scale, uint16_t* qs, Queries& q) {
        Queries fragments;
        Base::hold_queries(v, scale, qs, fragments);
        hold(qs, q);
    }
    HIP_DEVICE void load_queries(const float* x, const float* rotation, int rope, float scale, uint16_t* qs, Queries& q) {
        Queries fragments;
        Base::load_queries(x, rotation, rope, scale, qs, fragments);
        hold(qs, q);
    }

    // The scores of the wave's 16 heads and 8 keys over all dims, with those past n at minus infinity; their maxima by
    // head go to red. A barrier lies between the wave's own products and its partner's.
    HIP_DEVICE void score(const uint16_t* keys, const Queries& q, int n, float (&s)[4]) {
        __shared__ __align__(16) float4 passed[HEADS / 4][32];
        this->tid = anew(this->tid), this->lane = anew(this->lane), this->g = anew(this->g), this->tq = anew(this->tq);
        const int lane = this->lane, quarter = this->quarter, half = this->half, g = this->g, tq = this->tq;
        const int part = quarter % 2, row = 16 * (quarter / 2) + column_given(lane);
        Floats8 sums = 0.0f;
#pragma unroll
        for (int k = 0; k < KEY / 16; k += 2) {
            const Halves16 a = halves_of(Words4{q[k][0], q[k][1], q[k][2], q[k][3]},
                                         Words4{q[k + 1][0], q[k + 1][1], q[k + 1][2], q[k + 1][3]});
            const uint16_t* slice = keys + Base::at(row, 2 * (k + part));
            sums = wmma(a, staged_halves(slice, keys + Base::at(row, 2 * (k + part) + 1)), sums);
            if (k / 2 % SETTLED == SETTLED - 1) {
                settle(sums);
            }
        }
        float of[2][4];
        as_fragments(sums, of[0], of[1]);
        const auto fragment = [&](int n, int e) { return n == 0 ? of[0][e] : of[1][e]; };
        passed[this->warp][lane] = make_float4(fragment(1 - part, 0), fragment(1 - part, 1), fragment(1 - part, 2),
                                               fragment(1 - part, 3));
        __syncthreads();
        const float4 other = passed[half + HALVES * (quarter ^ 1)][lane];
        const float others[4] = {other.x, other.y, other.z, other.w};
        const int key = 8 * quarter + 2 * tq;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            s[e] = key + (e & 1) < n ? fragment(part, e) + others[e] : -INFINITY;
        }
        float m[2] = {fmaxf(s[0], s[1]), fmaxf(s[2], s[3])};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], 1));
            m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], 2));
        }
        if (tq == 0) {
            this->red[32 * quarter + 16 * half + g] = m[0];
            this->red[32 * quarter + 16 * half + g + 8] = m[1];
        }
    }

    // acc = acc rescaled + P V. A wave has the block's heads and DIMS dims.
    // TODO: time values that each wave turns in place to lie by column, in the place of 16 loads an operand.
    HIP_DEVICE void add_values(const uint16_t* values, Sums& acc) {
        const int lane = anew(this->lane);
#pragma unroll
        for (int h = 0; h < HALVES; h++) {
            const Floats8 factors = of_rows(this->al + 16 * h);
#pragma unroll
            for (int j = 0; j < DIMS / 16; j++) {
                acc[h][j] *= factors;
            }
        }
#pragma unroll
        for (int k = 0; k < T; k += 16) {
            Halves16 weights[HALVES];
#pragma unroll
            for (int h = 0; h < HALVES; h++) {
                const int row = 16 * h + row_given(lane);
                weights[h] =
                    staged_halves(this->ps + Base::at_p(row, k / 8), this->ps + Base::at_p(row, k / 8 + 1));
            }
#pragma unroll
            for (int j = 0; j < DIMS / 16; j++) {
                const int d = DIMS * this->warp + 16 * j + column_given(lane);
                Halves16 column;
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    column[i] = load_staged<_Float16>(values + Base::at(k + i, d / 8) + d % 8);
                }
#pragma unroll
                for (int h = 0; h < HALVES; h++) {
                    acc[h][j] = wmma(weights[h], column, acc[h][j]);
                }
                settle(acc[HALVES - 1][j]);
            }
        }
    }

    // The sums as a warp's fragments, and those left or stored.
    HIP_DEVICE static void turn_sums(const Sums& acc, typename Base::Sums& fragments) {
#pragma unroll
        for (int h = 0; h < HALVES; h++) {
#pragma unroll
            for (int j = 0; j < DIMS / 16; j++) {
                as_fragments(acc[h][j], fragments[h][2 * j], fragments[h][2 * j + 1]);
            }
        }
    }
    HIP_DEVICE void store_part(float* parts, int t, int h0, int heads, int most_parts, const float (&mx)[2],
                               const Sums& acc) {
        typename Base::Sums fragments;
        turn_sums(acc, fragments);
        Base::store_part(parts, t, h0, heads, most_parts, mx, fragments);
    }
    HIP_DEVICE void store(const HeadGroups& out, int t, int h0, const float* cs, int off, bool round, const Sums& acc) {
        typename Base::Sums fragments;
        turn_sums(acc, fragments);
        Base::store(out, t, h0, cs, off, round, fragments);
    }
};
