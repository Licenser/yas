// Products of matrices in STQ with tokens, each scaled, rotated and halved for its matrix. A tile of 16 x 16 weights
// is 128 windows of 16 bits, each two neighbouring weights: a lane decodes four and multiplies them as f32.

#include "tiles.h"

// The address of the f16 that scale the columns of the piece's matrix, before those that scale its rows.
inline ulong stq_scales(const StqPiece* piece, int rows, int cols) {
    return piece->tiles + (ulong)rows * cols / 64 * piece->words;
}

// Puts a thread's scaled and rotated `values`, from column `at` on, into row `row` of `out` as f16. Of each 32 columns
// those that a lane multiplies in two tiles lie together: 0, 1, 8, 9, 16, 17, 24, 25, 2 ...
inline void stq_put(__global ushort* out, uint row, int cols, int at, float4 values) {
    __global ushort* to = out + (size_t)row * cols + at / 32 * 32;
    for (int i = 0; i < 2; ++i) {
        const int pair = at % 32 / 2 + i;
        const float2 two = i == 0 ? values.xy : values.zw;
        vstore2((ushort2)(f2h(two.x), f2h(two.y)), pair % 4 * 4 + pair / 8 * 2 + pair / 4 % 2, to);
    }
}

// Block (y: 1,024 values), a warp 128 of them: the token `from`, scaled and rotated, into row `row` of `out`.
inline void stq_prepare_row(__global ushort* out, uint row, __global const float* x, StqRow from, int cols) {
    const int at = (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
    if (at - LANE * NEIGHBOURS >= cols) {
        return;
    }
    const float4 values = load_neighbours(x + (size_t)from.row * cols, cols, at);
    stq_put(out, row, cols, at, rotate_run(stq_scaled(values, from.scales, at), LANE));
}

// Block (token of the piece, 1,024 values, piece): the row of `x` that `listed` names for the token's row, or that
// row where null.
KERNEL void stq_prepare(__global ushort* out, __global const float* x, __global const StqPiece* pieces,
                        __global const uint* listed, int rows, int cols) {
    const StqPiece piece = pieces[blockIdx_z];
    if (blockIdx_x < piece.count) {
        const uint row = piece.first + blockIdx_x;
        const StqRow from = {stq_scales(&piece, rows, cols), listed != 0 ? listed[row] : row};
        stq_prepare_row(out, row, x, from, cols);
    }
}

// The tokens of the picks that have a matrix, `per_row` picks in turn the same one's.
KERNEL void stq_prepare_picked(__global ushort* out, __global const float* x, __global const StqPiece* table,
                               __global const uint* ids, int rows, int cols, int per_row, int count, int span) {
    const StqPiece piece = stq_picked(table, ids, blockIdx_x, count, span);
    if (piece.count > 0) {
        const StqRow from = {stq_scales(&piece, rows, cols), blockIdx_x % count / per_row};
        stq_prepare_row(out, blockIdx_x, x, from, cols);
    }
}

// A thread's values of row `row` of `sums`, `width` wide, from value `at` on: its `parts` parts `stride` floats apart
// added up, rotated, and scaled by the f16 at the address `scales`.
inline float4 stq_summed(__global const float* sums, uint row, ulong scales, int width, int at, int parts,
                         ulong stride) {
    float4 values = (float4)(0.0f);
    for (int p = 0; p < parts; ++p) {
        values += load_neighbours(sums + p * stride + (size_t)row * width, width, at);
    }
    return stq_scaled(rotate_run(values, LANE), scales, at);
}

// Block (y: 1,024 values), a warp 128 of them: row `to` of `sums` as stq_summed gives it into the same row of `out`,
// zeros where `to` has no scales.
inline void stq_finish_row(__global float* out, __global const float* sums, StqRow to, int width, int parts,
                           ulong stride) {
    const int at = (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
    if (at - LANE * NEIGHBOURS >= width) {
        return;
    }
    float4 values = (float4)(0.0f);
    if (to.scales != 0) {
        values = stq_summed(sums, to.row, to.scales, width, at, parts, stride);
    }
    vstore4(values, 0, out + (size_t)to.row * width + at);
}

// Block (token of the piece, 1,024 values, piece): into the token's row of `out`.
KERNEL void stq_finish(__global float* out, __global const float* sums, __global const StqPiece* pieces, int width,
                       int cols, int parts, ulong stride) {
    const StqPiece piece = pieces[blockIdx_z];
    if (blockIdx_x < piece.count) {
        const StqRow to = {stq_scales(&piece, width, cols) + 2 * cols, piece.first + blockIdx_x};
        stq_finish_row(out, sums, to, width, parts, stride);
    }
}

// Some of an expert's tokens, picks `first` to `first + count`, and the addresses of the f16 that scale the products of
// its gate and of its up, and those of its down: of the columns, then of the rows.
typedef struct {
    ulong gate, up, down;
    uint first, count;
} StqTurn;

// Block (pick of the turn, 1,024 values, turn): from the sums of the gates, a row a pick, and of the ups, `picks` rows
// on, the pick's activations times its weight, scaled and rotated for its down, into its row of `out`; `owners` gets
// its turn.
KERNEL void stq_turn(__global ushort* out, __global uint* owners, __global const float* sums,
                     __global const StqTurn* turns, __global const float* weights, int picks, int hidden, int parts,
                     ulong stride, float limit) {
    const StqTurn turn = turns[blockIdx_z];
    const int at = (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
    if (blockIdx_x >= turn.count || at - LANE * NEIGHBOURS >= hidden) {
        return;
    }
    const uint pick = turn.first + blockIdx_x;
    if (at == 0) {
        owners[pick] = blockIdx_z;
    }
    const float4 gates = stq_summed(sums, pick, turn.gate, hidden, at, parts, stride);
    const float4 ups = stq_summed(sums, picks + pick, turn.up, hidden, at, parts, stride);
    const float4 values = gate_neighbours(gates, ups, weights[pick], limit);
    stq_put(out, pick, hidden, at, rotate_run(stq_scaled(values, turn.down, at), LANE));
}

// Block (token, 1,024 values): adds to the token's row of `out` its picks' rows of the downs' `sums`, as stq_summed
// gives them, in the order of its `per_token` entries of `order`; one past `picks` ends them.
KERNEL void stq_add(__global float* out, __global const float* sums, __global const StqTurn* turns,
                    __global const uint* owners, __global const uint* order, int per_token, int picks, int width,
                    int hidden, int parts, ulong stride) {
    const int at = (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
    if (at - LANE * NEIGHBOURS >= width) {
        return;
    }
    __global float* to = out + (size_t)blockIdx_x * width + at;
    float4 total = vload4(0, to);
    for (int k = 0; k < per_token; ++k) {
        const uint pick = order[(size_t)blockIdx_x * per_token + k];
        if (pick >= (uint)picks) {
            break;
        }
        const ulong scales = turns[owners[pick]].down + 2 * hidden;
        total += stq_summed(sums, pick, scales, width, at, parts, stride);
    }
    vstore4(total, 0, to);
}

// Into a row of `out` for each pick, zeros for one that has no matrix.
KERNEL void stq_finish_picked(__global float* out, __global const float* sums, __global const StqPiece* table,
                              __global const uint* ids, int width, int cols, int parts, ulong stride, int count,
                              int span) {
    const StqPiece piece = stq_picked(table, ids, blockIdx_x, count, span);
    const StqRow to = {piece.count > 0 ? stq_scales(&piece, width, cols) + 2 * cols : 0, blockIdx_x};
    stq_finish_row(out, sums, to, width, parts, stride);
}

// The two weights of `window`.
inline float2 stq_weights(const StqPiece* piece, uint window) {
    const uint product = window * piece->factor;
    const uint halves[2] = {product & piece->masks[0], rotate(product, piece->turn) & piece->masks[1]};
    const float4 values = vload_half4(0, (const __private half*)halves);
    return (values.xz + values.yw) * 4096.0f;
}

// A chunk's tiles lie one after another, column by column.
#define CHUNK_WORDS 256
#define CHUNK_START(two_rows, at, across, quads) ((size_t)two_rows * (across) + at) * quads
#define CHUNK_PLACE(k, across, quads) k
#define CHUNK_TILE(h, s) (2 * s + h)

// Two windows at a time end in one word of a tile or start in the word before, which for the first is the last.
#define TILE_WINDOWS(lane, words)                                                                               \
    int low[2], high[2], down[4];                                                                               \
    for (int j = 0; j < 4; ++j) {                                                                               \
        const int end = (4 * lane + j + 1) * words / 4, last = ((4 * lane + (j | 1) + 1) * words / 4 - 1) / 32; \
        low[j / 2] = last;                                                                                      \
        high[j / 2] = last == 0 ? words - 1 : last - 1;                                                         \
        down[j] = 32 * (last + 1) - end;                                                                        \
    }

#define TILE_WEIGHTS(weights, piece, tile, r)                                                    \
    const ulong bits = (ulong)tile[high[r]] << 32 | tile[low[r]];                                \
    const float4 weights = (float4)(stq_weights(piece, (uint)(bits >> down[2 * r]) & 0xFFFFu),   \
                                    stq_weights(piece, (uint)(bits >> down[2 * r + 1]) & 0xFFFFu));

#include "tile_sums.h"

PIECE_SUMS(stq_few)
PIECE_SUMS(stq_many)
PICKED_SUMS(stq_few_picked)
