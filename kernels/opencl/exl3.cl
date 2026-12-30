// Products of matrices in EXL3 with tokens, by the steps of those in STQ: only their tiles and codebook are EXL3's. A
// tile of 16 x 16 weights is 256 windows of 16 bits, one a weight. The format and its codebook are ExLlamaV3's, under
// its MIT licence in `third_party/exllamav3/`.

#include "tiles.h"

// The weights of two windows, before ExLlamaV3 rounds them to f16.
inline float2 exl3_weights(uint first, uint second) {
    const uchar4 a = as_uchar4(first * 0x83DCD12Du), b = as_uchar4(second * 0x83DCD12Du);
    const int2 levels = (int2)(a.x + a.y + a.z + a.w, b.x + b.y + b.z + b.w);
    return convert_float2(levels) * 0.00676727294921875f - 3.453125f;
}

// A chunk is four tiles of a row of them, then four of the row below.
#define CHUNK_WORDS 512
#define CHUNK_START(two_rows, at, across, quads) (2 * (size_t)(two_rows) * (across) + (at)) * ((quads) / 2)
#define CHUNK_PLACE(k, across, quads) ((k) < (quads) / 2 ? (k) : (k) + ((across) - 1) * ((quads) / 2))
#define CHUNK_TILE(h, s) (4 * (h) + (s))

// Each pair of windows starts in one word of a tile and ends there or in the next; the first two start in the last.
#define TILE_WINDOWS(lane, words)                                                            \
    const int bits_of_two = words / 4, apart = (bits_of_two + 1) / 2;                        \
    int low[4], high[4], down[4];                                                            \
    for (int j = 0; j < 4; ++j) {                                                            \
        const int start = (4 * lane + j + 1) * bits_of_two + 16 - apart, word = start / 32;  \
        low[j] = word == words ? 0 : word;                                                   \
        high[j] = word == 0 ? words - 1 : word - 1;                                          \
        down[j] = 48 - start % 32;                                                           \
    }

// The second window of a pair ends `apart` bits after the first.
#define EXL3_PAIR(tile, j)                                                                       \
    exl3_weights((uint)(((ulong)tile[high[j]] << 32 | tile[low[j]]) >> down[j]) & 0xFFFFu,       \
                 (uint)(((ulong)tile[high[j]] << 32 | tile[low[j]]) >> (down[j] - apart)) & 0xFFFFu)
#define TILE_WEIGHTS(weights, piece, tile, r) \
    const float4 weights = (float4)(EXL3_PAIR(tile, 2 * r), EXL3_PAIR(tile, 2 * r + 1));

#include "tile_sums.h"

PIECE_SUMS(exl3_few)
PIECE_SUMS(exl3_many)
PICKED_SUMS(exl3_few_picked)
