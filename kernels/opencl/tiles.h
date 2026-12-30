// A matrix in tiles, its tokens, and the picks that name one of many.

#pragma once

// TODO: time these kernels on an Arc card.
#include "common.h"

// Rows a work-group multiplies, two of tiles, and the columns whose tiles it holds at once.
#define STQ_ROWS 32
#define STQ_CHUNK 64

// Row `row` of the tokens or of the products, and the address of the f16 that scale its values.
typedef struct {
    ulong scales;
    uint row;
} StqRow;

// A matrix and its tokens, rows `first` to `first + count` of the prepared ones and of the products.
typedef struct {
    // The address of its tiles: two rows of them at a time, column by column, the upper tile before the lower.
    ulong tiles;
    uint first, count;
    // 32-bit words of a tile. A window's product with `factor` holds two f16 under the first mask, whose sum is its
    // first weight, and after a turn to the left two under the second mask, whose sum is the other.
    uint words, factor, turn, masks[2];
} StqPiece;

// `values` times their f16 at the address `scales`, from the one of value `at` on.
inline float4 stq_scaled(float4 values, ulong scales, int at) {
    return values * vload_half4(0, (__global const half*)scales + at);
}

// The piece of pick `pick`, a token's of its own: each run of `count` picks takes from the next `span` matrices of
// `table`, pieces of a token each, or of none where there is no matrix, those that `ids` names.
inline StqPiece stq_picked(__global const StqPiece* table, __global const uint* ids, uint pick, int count, int span) {
    StqPiece piece = table[pick / count * span + ids[pick % count]];
    piece.first = pick;
    return piece;
}
