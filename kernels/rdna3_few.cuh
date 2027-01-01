// The products of a prompt's experts with up to 32 tokens on RDNA, a lane a row, in the place of `few_warps`.

#pragma once

#include "experts_few.cuh"
#include "rdna3_tiles.cuh"

// A row's 64 columns as `Decoder` gives them, asked for ahead where it takes them from `Levels` that part the two.
template <typename Decoder>
struct ComingOf {
    const uint8_t* w;
    uint32_t row, chunk;
    HIP_DEVICE void ask(const uint8_t* from, uint32_t at, uint32_t number) { w = from, row = at, chunk = number; }
    HIP_DEVICE void levels(uint32_t positive, uint32_t (&q)[16], float (&d)[Decoder::SCALES],
                           float (&m)[Decoder::SCALES]) const {
        Decoder::levels(w, row, chunk, positive, q, d, m);
    }
};

template <typename Levels>
struct ComingOf<FromLevels<Levels>> {
    Coming<Levels> coming;
    HIP_DEVICE void ask(const uint8_t* from, uint32_t at, uint32_t number) {
        coming.ask(reinterpret_cast<const typename Levels::Block*>(from + at), 64 * number);
    }
    HIP_DEVICE void levels(uint32_t, uint32_t (&q)[16], float (&d)[64 / Levels::SCALE],
                           float (&m)[64 / Levels::SCALE]) const {
        coming.decode(reinterpret_cast<int(&)[16]>(q), d, m);
    }
};

// Block of a wave to 32 rows, a lane a row: all lanes take the same columns, so the tokens' levels are in scalar registers
// and `v_dot4_i32_iu8` multiplies each word of a row with each token's. That instruction and WMMA do as many products a
// clock, and a WMMA's columns past the last token would be empty. The sums add up in the order of `int8_products`.
// TODO: launch half the blocks: the host counts 16 rows a wave, and the waves past the last row return at once.
template <WholeRows Arch, typename Decoder, int MOST, int CHUNKS>
__device__ __forceinline__ void few_warps(const FewTile& tile, const unsigned* x_rows, float* out, int rows, int cols) {
    using Of = typename Decoder::Of;
    constexpr int SCALES = 64 / Of::SCALE;
    const uint8_t* const w = load_shared<const uint8_t*>(&tile.w);
    const uint8_t* const x = load_shared<const uint8_t*>(&tile.x);
    const uint32_t to = load_shared<uint32_t>(&tile.to), named = load_shared<uint32_t>(&tile.first);
    const int count = static_cast<int>(load_shared<uint32_t>(&tile.count)), chunks = cols / 64;
    const int first_row = 32 * (blockIdx.x * (blockDim.x / 32) + uniform(threadIdx.x / 32));
    const int row = first_row + threadIdx.x % 32;
    const size_t bytes = int8_row_bytes(cols);
    const uint32_t totals_at = Decoder::TABLES, positive_at = totals_at + count * chunks * 16;

    // The tokens' rows of `x`, in a scalar register each.
    unsigned at_row[MOST];
#pragma unroll
    for (int n = 0; n < MOST; ++n) {
        at_row[n] = n < count ? load_shared<unsigned>(x_rows + named + n) : 0u;
    }
    fill_tables<Decoder>();
    if (Decoder::WORDS > 0 && threadIdx.x == 0) {
        shared_at<uint32_t>(positive_at) = Decoder::POSITIVE;
    }
    if constexpr (ADDED<Of>) {
        // The sums of a token's 16 levels each times their scale.
        const int sums = cols / 16;
        for (int i = threadIdx.x; i < count * sums; i += blockDim.x) {
            const int n = i / sums, h = i % sums;
            const uint8_t* token = x + x_rows[named + n] * bytes;
            const Words4 four = load<Words4>(token + 16 * h);
            int total = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                total = __dp4a(static_cast<int>(four[k]), 0x01010101, total);
            }
            shared_at<float>(totals_at + 4 * i) = static_cast<float>(total) * load<float>(token + cols + 4 * (h / 2));
        }
    }
    __syncthreads();
    if (first_row >= rows) {
        return;
    }
    const uint32_t positive = Decoder::WORDS > 0 ? shared_at<uint32_t>(positive_at) : 0;
    const uint32_t at = min(row, rows - 1) * Decoder::row_bytes(cols);

    float sums[MOST] = {};
    ComingOf<Decoder> coming;
    coming.ask(w, at, 0);
#pragma unroll 1
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const ComingOf<Decoder> now = coming;
        if (chunk + 1 < chunks) {
            coming.ask(w, at, chunk + 1);
        }
        uint32_t q[16];
        float d[SCALES], m[SCALES];
        now.levels(positive, q, d, m);
#pragma unroll
        for (int n = 0; n < MOST; ++n) {
            if (n >= count) {
                break;
            }
            const uint8_t* token = x + at_row[n] * bytes;
            const Words8 low = load_shared<Words8>(token + 64 * chunk), high = load_shared<Words8>(token + 64 * chunk + 32);
            const Floats2 scales = load_shared<Floats2>(token + cols + 8 * chunk);
            Floats4 totals = 0.0f;
            if constexpr (SUMMED<Of>) {
                totals.lo = load_shared<Floats2>(token + cols + cols / 8 + 8 * chunk);
            } else if constexpr (ADDED<Of>) {
                totals = shared_at<Floats4>(totals_at + 16 * (n * chunks + chunk));
            }
#pragma unroll
            for (int h = 0; h < SCALES; ++h) {
                int dot = 0;
#pragma unroll
                for (int k = h * (16 / SCALES); k < (h + 1) * (16 / SCALES); ++k) {
                    dot = hip_dots<true, true>(q[k], k < 8 ? low[k] : high[k - 8], dot);
                }
                sums[n] = fmaf(static_cast<float>(dot) * scales[2 * h / SCALES], d[h], sums[n]);
                if constexpr (Of::MINIMUMS) {
                    sums[n] = fmaf(-totals[h], m[h], sums[n]);
                }
            }
        }
    }
    if (row < rows) {
#pragma unroll
        for (int n = 0; n < MOST; ++n) {
            if (n >= count) {
                break;
            }
            out[static_cast<size_t>(to + n) * rows + row] = sums[n];
        }
    }
}
