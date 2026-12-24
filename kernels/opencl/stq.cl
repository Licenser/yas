// Products of matrices in STQ with tokens, each scaled, rotated and halved for its matrix. A tile of 16 x 16 weights
// is 128 windows of 16 bits, each two neighbouring weights: a lane decodes four and multiplies them as f32.

#include "common.h"

// Rows a work-group multiplies, two of tiles, and the columns whose tiles it holds at once.
#define STQ_ROWS 32
#define STQ_CHUNK 64

// Row `row` of the tokens or of the products, and the address of the f16 that scale its values.
typedef struct {
    ulong scales;
    uint row;
} StqRow;

// A matrix and its tokens, rows `first` to `first + count` of the prepared ones and of the sums.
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

// Block (row of `out`, 1,024 values), a warp 128 of them: the tokens that `rows` names, scaled and rotated, as f16. Of
// each 32 columns those that a lane multiplies in two tiles lie together: 0, 1, 8, 9, 16, 17, 24, 25, 2 ...
KERNEL void stq_prepare(__global ushort* out, __global const float* x, __global const StqRow* rows, int cols) {
    const int at = (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
    if (at - LANE * NEIGHBOURS >= cols) {
        return;
    }
    const StqRow from = rows[blockIdx_x];
    float4 values = load_neighbours(x + (size_t)from.row * cols, cols, at);
    values = rotate_run(stq_scaled(values, from.scales, at), LANE);
    __global ushort* to = out + (size_t)blockIdx_x * cols + at / 32 * 32;
    for (int i = 0; i < 2; ++i) {
        const int pair = at % 32 / 2 + i;
        const float2 two = i == 0 ? values.xy : values.zw;
        vstore2((ushort2)(f2h(two.x), f2h(two.y)), pair % 4 * 4 + pair / 8 * 2 + pair / 4 % 2, to);
    }
}

// Block (row of `sums`, 1,024 values), a warp 128 of them: the row, in `parts` parts `stride` floats apart, added up,
// rotated and scaled into the row of `out` that `rows` names.
KERNEL void stq_finish(__global float* out, __global const float* sums, __global const StqRow* rows, int width,
                       int parts, ulong stride) {
    const int at = (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
    if (at - LANE * NEIGHBOURS >= width) {
        return;
    }
    const StqRow to = rows[blockIdx_x];
    float4 values = (float4)(0.0f);
    for (int p = 0; p < parts; ++p) {
        values += load_neighbours(sums + p * stride + (size_t)blockIdx_x * width, width, at);
    }
    vstore4(stq_scaled(rotate_run(values, LANE), to.scales, at), 0, out + (size_t)to.row * width + at);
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

// The sums of pieces of up to 32 tokens, whatever their rates, eight at a time.
#define STQ_SUMS(name)                                                                                                 \
    KERNEL_HOLDING void name(__global const StqPiece* pieces, __global const ushort* x, __global float* out, int rows, \
                             int cols, int parts, ulong stride) {                                                      \
        __local uint chunk[256];                                                                                       \
        const StqPiece piece = pieces[blockIdx_y];                                                                     \
        for (uint eight = 0; eight < piece.count; eight += 8) {                                                        \
            stq_sums(&piece, eight, x, out, rows, cols, parts, stride, chunk);                                         \
        }                                                                                                              \
    }

STQ_SUMS(stq_few)
STQ_SUMS(stq_many)
