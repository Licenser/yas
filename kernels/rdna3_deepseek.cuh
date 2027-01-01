// DeepSeek-V4.1's attention by WMMA: its tiles by `rdna3_key_tiles.cuh`, and the sums of its values here.

#pragma once

#include "deepseek.cuh"
#include "rdna3_key_tiles.cuh"

// `TileSums` with its tiles of values by column, as WMMA's operand B takes them. While it adds, the four floats of
// `acc[2 * j]` and of `acc[2 * j + 1]` are a lane's sums of 8 heads with a column of 16 dims.
template <WholeRows Arch>
struct TileSums<Arch> : TileSums<AsWarps<Arch>> {
    using Base = TileSums<AsWarps<Arch>>;
    using A = TileAttention<AsWarps<Arch>, 16>;
    using Base::D, Base::T;
    using typename Base::Values;

    HIP_DEVICE explicit TileSums(float* sm) : Base(sm) {}

    // Copies the thread's share of tile j, where it is of a row in f16.
    // TODO: hold the next tile's f16 rows in registers too, as its codes are, so that no wave waits for them here.
    HIP_DEVICE void copy(int j, const uint16_t* keys, const Values& v, bool in, int from) const {
        if (v.fours) {
            return;
        }
        const int row = anew(this->row), u = anew(this->u);
        const uint16_t* row_at = keys + static_cast<size_t>(v.at) * D + from + 8 * this->u;
        Words4 chunks[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            chunks[i] = load<Words4>(row_at + 32 * i);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            stage_by_column<T>(this->tile(j), row, 4 * i + u, in ? chunks[i] : Words4{0, 0, 0, 0});
        }
    }
    // Writes the thread's share of tile j, where it is of a compressed row, as f16.
    HIP_DEVICE void store(int j, const Values& v) const {
        if (!v.fours) {
            return;
        }
        const int row = anew(this->row), u = anew(this->u);
        const uint32_t codes[4] = {v.codes.x, v.codes.y, v.codes.z, v.codes.w};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const __half code = __ushort_as_half(((v.scales >> (8 * (k / 2))) & 0xff) << 7);
            const __half2 scale = __half2half2(__hmul(code, __ushort_as_half(0x5C00)));
            const uint2 low = A::four_fours(codes[k], scale), high = A::four_fours(codes[k] >> 16, scale);
            stage_by_column<T>(this->tile(j), row, 4 * u + k, Words4{low.x, low.y, high.x, high.y});
        }
    }

    // acc = acc rescaled + P V of tile j, the wave's 32 dims, in the order of `TileAttention::add_values`.
    HIP_DEVICE void add_values(int j, float (&acc)[4][4]) const {
        const Floats8 factors = of_rows(this->al + 16 * j);
        Floats8 sums[2];
#pragma unroll
        for (int e = 0; e < 8; e++) {
            sums[0][e] = acc[e / 4][e % 4] * factors[e];
            sums[1][e] = acc[2 + e / 4][e % 4] * factors[e];
        }
        const int lane = anew(this->lane), row = row_given(lane);
        const uint16_t *weights = this->ps + j * 16 * T, *values = this->tile(j);
#pragma unroll
        for (int k = 0; k < T; k += 16) {
            const Halves16 a = staged_halves(weights + A::at_p(row, k / 8), weights + A::at_p(row, k / 8 + 1));
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int d = 32 * this->warp + 16 * c + column_given(lane);
                sums[c] = wmma(a, staged_halves(values + spread_at<T>(d, k / 8), values + spread_at<T>(d, k / 8 + 1)),
                               sums[c]);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; e++) {
            acc[e / 4][e % 4] = sums[0][e];
            acc[2 + e / 4][e % 4] = sums[1][e];
        }
    }

    // Brings the sums, once all are added, to a warp's fragments.
    HIP_DEVICE void as_warp(float (&acc)[4][4]) const {
        Floats8 sums[2];
#pragma unroll
        for (int e = 0; e < 8; e++) {
            sums[0][e] = acc[e / 4][e % 4];
            sums[1][e] = acc[2 + e / 4][e % 4];
        }
        as_fragments(sums[0], acc[0], acc[1]);
        as_fragments(sums[1], acc[2], acc[3]);
    }
};
