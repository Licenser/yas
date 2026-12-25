// Products of matrices in STQ with tokens, each scaled, rotated and halved for its matrix. A tile of 16 x 16 weights
// is 128 windows of 16 bits, each two neighbouring weights: a lane decodes four and multiplies them as f32.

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

// Work-group (32 rows, part of the columns, piece): the sums of the rows' stored weights with up to 8 of the piece's
// tokens, from its `eight` on, over every `parts`-th chunk of columns, a part's `stride` floats after another's.
inline void stq_sums(const StqPiece* piece, uint eight, __global const ushort* x, __global float* out, int rows,
                     int cols, int parts, ulong stride, __local uint* chunk) {
    const int part = blockIdx_x % parts, two_rows = blockIdx_x / parts, lane = threadIdx_x, g = lane / 4, t = lane % 4;
    const int words = piece->words, count = min(piece->count - eight, 8u);
    const size_t first = (size_t)piece->first + eight;
    __global const uint4* tiles = (__global const uint4*)piece->tiles;
    // Two windows at a time end in one word of a tile or start in the word before, which for the first is the last.
    int low[2], high[2], down[4];
    for (int j = 0; j < 4; ++j) {
        const int end = (4 * lane + j + 1) * words / 4, last = ((4 * lane + (j | 1) + 1) * words / 4 - 1) / 32;
        low[j / 2] = last;
        high[j / 2] = last == 0 ? words - 1 : last - 1;
        down[j] = 32 * (last + 1) - end;
    }
    // Of rows g, g + 8, g + 16 and g + 24.
    float sums[4][8] = {{0.0f}};
    for (int col = part * STQ_CHUNK; col < cols; col += parts * STQ_CHUNK) {
        // The 16 bytes of a chunk's tiles, as many as a tile has halves of words.
        const int quads = 2 * words;
        __global const uint4* from = tiles + ((size_t)two_rows * (cols / STQ_CHUNK) + col / STQ_CHUNK) * quads;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = lane; k < quads; k += 32) {
            vstore4(from[k], k, chunk);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 0; s < STQ_CHUNK / 16; ++s) {
            // Each token's inputs of columns 2 t, 2 t + 1, 2 t + 8 and 2 t + 9 of the tile.
            float4 inputs[8];
            for (int token = 0; token < 8; ++token) {
                __global const half* row = (__global const half*)(x + (first + min(token, count - 1)) * cols);
                inputs[token] = vload_half4(0, row + col + s / 2 * 32 + 8 * t + s % 2 * 4);
            }
            for (int h = 0; h < 2; ++h) {
                __local const uint* tile = chunk + (2 * s + h) * words;
                for (int r = 0; r < 2; ++r) {
                    const ulong bits = (ulong)tile[high[r]] << 32 | tile[low[r]];
                    const float4 weights = (float4)(stq_weights(piece, (uint)(bits >> down[2 * r]) & 0xFFFFu),
                                                    stq_weights(piece, (uint)(bits >> down[2 * r + 1]) & 0xFFFFu));
                    for (int token = 0; token < 8; ++token) {
                        sums[2 * h + r][token] += dot(weights, inputs[token]);
                    }
                }
            }
        }
    }
    __global float* to = out + part * stride + two_rows * STQ_ROWS + g;
    for (int token = 0; token < 8; ++token) {
        for (int r = 0; r < 4; ++r) {
            float sum = sums[r][token];
            sum += shfl_xor_f(sum, 1);
            sum += shfl_xor_f(sum, 2);
            if (token / 2 == t && token < count) {
                to[(first + token) * rows + 8 * r] = sum;
            }
        }
    }
}

// The sums of pieces of up to 32 tokens, whatever their rates, eight at a time. `ahead` is read by the CUDA kernels.
#define STQ_SUMS(name)                                                                                                 \
    KERNEL_HOLDING void name(__global const StqPiece* pieces, __global const ushort* x, __global float* out, int rows, \
                             int cols, int parts, ulong stride, int ahead) {                                           \
        __local uint chunk[256];                                                                                       \
        const StqPiece piece = pieces[blockIdx_y];                                                                     \
        for (uint eight = 0; eight < piece.count; eight += 8) {                                                        \
            stq_sums(&piece, eight, x, out, rows, cols, parts, stride, chunk);                                         \
        }                                                                                                              \
    }

STQ_SUMS(stq_few)
STQ_SUMS(stq_many)

// The sums of the picks that have a matrix.
KERNEL_HOLDING void stq_few_picked(__global const StqPiece* table, __global const uint* ids, __global const ushort* x,
                                   __global float* out, int rows, int cols, int parts, ulong stride, int count,
                                   int span, int ahead) {
    __local uint chunk[256];
    const StqPiece piece = stq_picked(table, ids, blockIdx_y, count, span);
    if (piece.count > 0) {
        stq_sums(&piece, 0, x, out, rows, cols, parts, stride, chunk);
    }
}
