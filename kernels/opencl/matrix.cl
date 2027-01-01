// Products of a matrix with tokens: a warp per row, each lane taking every 32nd column, in f32 from the
// matrix's values; in int8 from its levels, a token and a few at a time, and in tiles of 128 rows by the
// kernels' dot products of four bytes.

#include "common.h"
#include "iq.h"

// Tokens a warp multiplies its row with at once, each value decoded once for all of them.
#define TOKENS 8

// The row this warp computes.
inline int warp_row(void) { return blockIdx_x * (blockDim_x / 32) + threadIdx_x / 32; }

// This block's row tile and, in `token_tile`, its token tile, in a launch with a row tile in the grid's x and a
// token tile in its y: groups of `group` token tiles pass over every row tile one after another.
inline int block_tiles(int group, int* token_tile) {
    const int row_tiles = gridDim_x, block = blockIdx_y * row_tiles + blockIdx_x;
    const int index = block / (group * row_tiles), within = block - index * group * row_tiles;
    const int first = index * group, here = min(group, gridDim_y - first);
    *token_tile = first + within % here;
    return within / here;
}

// Adds the products of a run of decoded values with a token's inputs at the same columns to `sum`.
inline float accumulate(float sum, const float* w, int run, __global const float* inputs) {
    if (run % 4 == 0) {
        // A run starts at a multiple of its length, so its inputs are 16-byte aligned.
        __global const float4* quads = (__global const float4*)inputs;
        for (int k = 0; k < run / 4; ++k) {
            const float4 in = quads[k];
            sum = fma(w[4 * k], in.x, sum);
            sum = fma(w[4 * k + 1], in.y, sum);
            sum = fma(w[4 * k + 2], in.z, sum);
            sum = fma(w[4 * k + 3], in.w, sum);
        }
    } else {
        for (int k = 0; k < run; ++k) {
            sum = fma(w[k], inputs[k], sum);
        }
    }
    return sum;
}

// Defines `matrix_name`: each token's product with a warp's row into `out`, a token's outputs after another's;
// `run_name(blocks, col, w)` decodes the `RUN` values of the row from column `col`, which `cols` holds whole,
// a row being `cols / PER_BLOCK` of its blocks. The blocks along the grid's second dimension share the tokens,
// whole groups of `TOKENS` each, or a token each where there are as many blocks as tokens.
#define MATRIX_KERNEL(name, Block, PER_BLOCK, RUN)                                                                   \
    KERNEL void matrix_##name(__global const Block* w, __global const float* x, __global float* out, int rows,      \
                              int cols, int tokens) {                                                              \
        const int row = warp_row(), lane = LANE;                                                                   \
        if (row >= rows) {                                                                                         \
            return;                                                                                                \
        }                                                                                                          \
        __global const Block* blocks = w + (size_t)row * (cols / PER_BLOCK);                                       \
        int begin = blockIdx_y, end = begin + 1;                                                                   \
        if (gridDim_y != tokens) {                                                                                 \
            const int groups = (tokens + TOKENS - 1) / TOKENS;                                                     \
            const int share = (groups + gridDim_y - 1) / gridDim_y * TOKENS;                                       \
            begin = blockIdx_y * share;                                                                            \
            end = min(tokens, begin + share);                                                                      \
        }                                                                                                          \
        for (int first = begin; first < end; first += TOKENS) {                                                    \
            const int count = min(TOKENS, end - first);                                                            \
            __global const float* inputs = x + (size_t)first * cols;                                               \
            float sums[TOKENS];                                                                                    \
            for (int t = 0; t < TOKENS; ++t) {                                                                     \
                sums[t] = 0.0f;                                                                                    \
            }                                                                                                      \
            for (int col = RUN * lane; col < cols; col += 32 * RUN) {                                              \
                float run[RUN];                                                                                    \
                run_##name(blocks, col, run);                                                                      \
                for (int t = 0; t < TOKENS; ++t) {                                                                 \
                    if (t < count) {                                                                               \
                        sums[t] = accumulate(sums[t], run, RUN, inputs + (size_t)t * cols + col);                  \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            for (int t = 0; t < TOKENS; ++t) {                                                                     \
                if (t < count) {                                                                                   \
                    const float sum = warp_sum(sums[t]);                                                           \
                    if (lane == 0) {                                                                               \
                        out[(size_t)(first + t) * rows + row] = sum;                                               \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

inline void run_f32(__global const float* values, int col, float* run) { run[0] = values[col]; }
inline void run_f16(__global const ushort* values, int col, float* run) { run[0] = from_f16(values[col]); }
inline void run_bf16(__global const ushort* values, int col, float* run) { run[0] = from_bf16(values[col]); }

// The value of an E4M3 code: its bits as an f16 are 2^-8 times it, as an f16's exponent is 15 above its own, a code's 7.
// This follows Aether's `ggml_cpu_dots.c`, Basalt's file, under the MIT licences in `third_party/`.
inline float e4m3(uint code) { return from_f16((ushort)((code & 0x80) << 8 | (code & 0x7F) << 7)) * 256.0f; }

// Whether one of four E4M3 codes stands for no number.
inline bool e4m3_none(uint codes) { return (((codes & 0x7F7F7F7F) + 0x01010101) & 0x80808080) != 0; }

// The power of two of an MXFP8 scale, 127 above its own; no number where `none`, as a row's products are with one
// such value.
inline float mxfp8_scale(uint scale, bool none) {
    return as_float(none ? 0x7FC00000u : max(scale << 23, 0x00400000u));
}

// What a lane loads for four values of a row from column `col`, codes or levels and their scale; and the values.
inline uint2 loaded_mxfp8(__global const Block_mxfp8* blocks, int col) {
    __global const Block_mxfp8* block = blocks + col / 128;
    return (uint2)(*(__global const uint*)(block->codes + col % 128), block->scales[col % 128 / 32]);
}
inline void values_mxfp8(uint2 loaded, float* run) {
    const float scale = mxfp8_scale(loaded.y, e4m3_none(loaded.x));
    for (int k = 0; k < 4; ++k) {
        run[k] = e4m3(loaded.x >> (8 * k)) * scale;
    }
}

inline uint2 loaded_hc8(__global const Block_hc8* blocks, int col) {
    __global const Block_hc8* block = blocks + col / 64;
    return (uint2)(*(__global const uint*)(block->levels + col % 64), block->scales[col % 64 / 32]);
}
inline void values_hc8(uint2 loaded, float* run) {
    const float4 values = from_f16((ushort)loaded.y) * convert_float4(as_char4(loaded.x));
    run[0] = values.x, run[1] = values.y, run[2] = values.z, run[3] = values.w;
}

inline void run_mxfp8(__global const Block_mxfp8* blocks, int col, float* run) {
    values_mxfp8(loaded_mxfp8(blocks, col), run);
}
inline void run_hc8(__global const Block_hc8* blocks, int col, float* run) {
    values_hc8(loaded_hc8(blocks, col), run);
}

MATRIX_KERNEL(f32, float, 1, 1)
MATRIX_KERNEL(f16, ushort, 1, 1)
MATRIX_KERNEL(bf16, ushort, 1, 1)
MATRIX_KERNEL(mxfp8, Block_mxfp8, 128, 4)
MATRIX_KERNEL(hc8, Block_hc8, 64, 4)

// Tokens each block along the grid's second dimension takes: an even share, a multiple of `group` where it exceeds it.
inline int token_share(int tokens, int group) {
    const int share = (tokens + gridDim_y - 1) / gridDim_y;
    return share > group ? (share + group - 1) / group * group : share;
}

// TODO: load several steps of a row of floats before their sums for 2 to 8 tokens too, as CUDA's `add_steps` does, timed on OpenCL.
// Defines `matrix_name_few`: `matrix_name` for up to `TOKENS` tokens, each block taking `token_share` of them.
#define FEW_KERNEL(name, T, PER_BLOCK, RUN)                                                                        \
    KERNEL void matrix_##name##_few(__global const T* w, __global const float* x, __global float* out, int rows,   \
                                    int cols, int tokens) {                                                        \
        const int row = warp_row(), lane = LANE;                                                                   \
        if (row >= rows) {                                                                                         \
            return;                                                                                                \
        }                                                                                                          \
        __global const T* values = w + (size_t)row * (cols / PER_BLOCK);                                           \
        int begin = blockIdx_y, end = begin + 1;                                                                   \
        if (gridDim_y != tokens) {                                                                                 \
            const int share = token_share(tokens, TOKENS);                                                         \
            begin = blockIdx_y * share;                                                                            \
            end = min(tokens, begin + share);                                                                      \
        }                                                                                                          \
        for (int first = begin; first < end; first += TOKENS) {                                                    \
            const int count = min(TOKENS, end - first);                                                            \
            __global const float* inputs = x + (size_t)first * cols;                                               \
            float sums[TOKENS];                                                                                    \
            for (int t = 0; t < TOKENS; ++t) {                                                                     \
                sums[t] = 0.0f;                                                                                    \
            }                                                                                                      \
            for (int col = RUN * lane; col < cols; col += 32 * RUN) {                                              \
                float run[RUN];                                                                                    \
                run_##name(values, col, run);                                                                      \
                for (int t = 0; t < TOKENS; ++t) {                                                                 \
                    if (t < count) {                                                                               \
                        sums[t] = accumulate(sums[t], run, RUN, inputs + (size_t)t * cols + col);                  \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            for (int t = 0; t < TOKENS; ++t) {                                                                     \
                if (t < count) {                                                                                   \
                    const float sum = warp_sum(sums[t]);                                                           \
                    if (lane == 0) {                                                                               \
                        out[(size_t)(first + t) * rows + row] = sum;                                               \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

FEW_KERNEL(f32, float, 1, 1)
FEW_KERNEL(f16, ushort, 1, 1)
FEW_KERNEL(bf16, ushort, 1, 1)
FEW_KERNEL(mxfp8, Block_mxfp8, 128, 4)
FEW_KERNEL(hc8, Block_hc8, 64, 4)

// Steps of its row and token that a lane loads at once in `matrix_name_ahead`, before their products.
#define AHEAD 32

// Defines `matrix_name_ahead`: `matrix_name_few` for a token a block, a lane loading `AHEAD` steps at once.
#define AHEAD_KERNEL(name, T, from)                                                                                \
    KERNEL void matrix_##name##_ahead(__global const T* w, __global const float* x, __global float* out, int rows, \
                                      int cols, int tokens) {                                                      \
        const int row = warp_row(), lane = LANE;                                                                   \
        if (row >= rows) {                                                                                         \
            return;                                                                                                \
        }                                                                                                          \
        __global const T* values = w + (size_t)row * cols;                                                         \
        __global const float* inputs = x + (size_t)blockIdx_y * cols;                                              \
        float sum = 0.0f;                                                                                          \
        for (int col = lane; col < cols; col += 32 * AHEAD) {                                                      \
            T raw[AHEAD];                                                                                          \
            float in[AHEAD];                                                                                       \
            for (int s = 0; s < AHEAD; ++s) {                                                                      \
                if (col + 32 * s < cols) {                                                                         \
                    raw[s] = values[col + 32 * s];                                                                 \
                    in[s] = inputs[col + 32 * s];                                                                  \
                }                                                                                                  \
            }                                                                                                      \
            for (int s = 0; s < AHEAD; ++s) {                                                                      \
                if (col + 32 * s < cols) {                                                                         \
                    sum = fma((float)from(raw[s]), in[s], sum);                                                    \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        sum = warp_sum(sum);                                                                                       \
        if (lane == 0) {                                                                                           \
            out[(size_t)blockIdx_y * rows + row] = sum;                                                            \
        }                                                                                                          \
    }

AHEAD_KERNEL(f32, float, )
AHEAD_KERNEL(f16, ushort, from_f16)
AHEAD_KERNEL(bf16, ushort, from_bf16)

// Rows of a block of the tiled kernels, and the columns they take a step.
#define TILE_ROWS 64
#define TILE_COLS 32

// 8, 4 and 2 floats from `at` in local memory into `v`.
#define TILE_FLOATS_8(v, at)                                                                                       \
    {                                                                                                              \
        const float4 f0 = vload4(0, at), f1 = vload4(1, at);                                                       \
        v[0] = f0.x, v[1] = f0.y, v[2] = f0.z, v[3] = f0.w, v[4] = f1.x, v[5] = f1.y, v[6] = f1.z, v[7] = f1.w;    \
    }
#define TILE_FLOATS_4(v, at)                                                                                       \
    {                                                                                                              \
        const float4 f0 = vload4(0, at);                                                                           \
        v[0] = f0.x, v[1] = f0.y, v[2] = f0.z, v[3] = f0.w;                                                        \
    }
#define TILE_FLOATS_2(v, at)                                                                                       \
    {                                                                                                              \
        const float2 f0 = vload2(0, at);                                                                           \
        v[0] = f0.x, v[1] = f0.y;                                                                                  \
    }

// Defines `tiled_name` with `SIZE` after it: the products of 64 rows with 16 `A` tokens, 256 threads each taking `A`
// tokens of 4 rows; `load_name(w, row, col, cols, v)` decodes 8 values of a row, from a column that is a multiple of 8.
#define TILED_KERNEL(name, SIZE, A, T)                                                                             \
    KERNEL void tiled_##name##SIZE(__global const T* w, __global const float* x, __global float* out, int rows,    \
                                   int cols, int tokens) {                                                         \
        /* A step's columns of the tokens and the rows, transposed; the padding spreads the stores' banks. */      \
        __local float xs[TILE_COLS][16 * A + 4], ws[TILE_COLS][TILE_ROWS + 4];                                     \
        const int first_row = blockIdx_x * TILE_ROWS, first_token = blockIdx_y * 16 * A;                           \
        const int tid = threadIdx_x, ty = tid / 16, tx = tid % 16;                                                 \
        float acc[A][4];                                                                                           \
        for (int i = 0; i < A; ++i) {                                                                              \
            for (int j = 0; j < 4; ++j) {                                                                          \
                acc[i][j] = 0.0f;                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        for (int k0 = 0; k0 < cols; k0 += TILE_COLS) {                                                             \
            for (int i = 0; i < A / 2; ++i) {                                                                      \
                const int t = tid / 8 + 32 * i, c = (tid % 8) * 4;                                                 \
                float4 v = (float4)(0.0f);                                                                         \
                if (first_token + t < tokens) {                                                                    \
                    v = *(__global const float4*)(x + (size_t)(first_token + t) * cols + k0 + c);                  \
                }                                                                                                  \
                xs[c][t] = v.x;                                                                                    \
                xs[c + 1][t] = v.y;                                                                                \
                xs[c + 2][t] = v.z;                                                                                \
                xs[c + 3][t] = v.w;                                                                                \
            }                                                                                                      \
            {                                                                                                      \
                const int r = tid / 4, c = (tid % 4) * 8;                                                          \
                float v[8];                                                                                        \
                /* A row past the matrix loads its last row, and its products are never written. */                \
                load_##name(w, min(first_row + r, rows - 1), k0 + c, cols, v);                                     \
                for (int j = 0; j < 8; ++j) {                                                                      \
                    ws[c + j][r] = v[j];                                                                           \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            /* A sum of its own for each step keeps each chain of roundings as short as a warp's. */               \
            float part[A][4];                                                                                      \
            for (int i = 0; i < A; ++i) {                                                                          \
                for (int j = 0; j < 4; ++j) {                                                                      \
                    part[i][j] = 0.0f;                                                                             \
                }                                                                                                  \
            }                                                                                                      \
            for (int k = 0; k < TILE_COLS; ++k) {                                                                  \
                float a[A];                                                                                        \
                TILE_FLOATS_##A(a, &xs[k][ty * A])                                                                 \
                const float4 b = vload4(0, &ws[k][tx * 4]);                                                        \
                const float wv[4] = {b.x, b.y, b.z, b.w};                                                          \
                for (int i = 0; i < A; ++i) {                                                                      \
                    for (int j = 0; j < 4; ++j) {                                                                  \
                        part[i][j] = fma(a[i], wv[j], part[i][j]);                                                 \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            for (int i = 0; i < A; ++i) {                                                                          \
                for (int j = 0; j < 4; ++j) {                                                                      \
                    acc[i][j] += part[i][j];                                                                       \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
        }                                                                                                          \
        for (int i = 0; i < A; ++i) {                                                                              \
            const int token = first_token + ty * A + i;                                                            \
            for (int j = 0; j < 4; ++j) {                                                                          \
                const int row = first_row + tx * 4 + j;                                                            \
                if (token < tokens && row < rows) {                                                                \
                    out[(size_t)token * rows + row] = acc[i][j];                                                   \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

// The tiled kernels of a type: tiles of 128 tokens, and of 64 and of 32 for launches of few tiles.
#define TILED_KERNELS(name, T)                                                                                     \
    TILED_KERNEL(name, , 8, T)                                                                                     \
    TILED_KERNEL(name, _64, 4, T)                                                                                  \
    TILED_KERNEL(name, _32, 2, T)

inline void load_f32(__global const float* w, int row, int col, int cols, float* v) {
    __global const float4* at = (__global const float4*)(w + (size_t)row * cols + col);
    const float4 a = at[0], b = at[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
inline void load_f16(__global const ushort* w, int row, int col, int cols, float* v) {
    const uint4 q = *(__global const uint4*)(w + (size_t)row * cols + col);
    const uint pairs[4] = {q.x, q.y, q.z, q.w};
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = from_f16((ushort)pairs[i]);
        v[2 * i + 1] = from_f16((ushort)(pairs[i] >> 16));
    }
}
inline void load_bf16(__global const ushort* w, int row, int col, int cols, float* v) {
    const uint4 q = *(__global const uint4*)(w + (size_t)row * cols + col);
    const uint pairs[4] = {q.x, q.y, q.z, q.w};
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = as_float(pairs[i] << 16);
        v[2 * i + 1] = as_float(pairs[i] & 0xFFFF0000u);
    }
}

inline void load_mxfp8(__global const Block_mxfp8* w, int row, int col, int cols, float* v) {
    __global const Block_mxfp8* block = w + (size_t)row * (cols / 128) + col / 128;
    __global const uint* codes = (__global const uint*)(block->codes + col % 128);
    const uint low = codes[0], high = codes[1];
    const float scale = mxfp8_scale(block->scales[col % 128 / 32], e4m3_none(low) || e4m3_none(high));
    for (int i = 0; i < 4; ++i) {
        v[i] = e4m3(low >> (8 * i)) * scale;
        v[i + 4] = e4m3(high >> (8 * i)) * scale;
    }
}

inline void load_hc8(__global const Block_hc8* w, int row, int col, int cols, float* v) {
    __global const Block_hc8* blocks = w + (size_t)row * (cols / 64);
    run_hc8(blocks, col, v);
    run_hc8(blocks, col + 4, v + 4);
}

TILED_KERNELS(f32, float)
TILED_KERNELS(f16, ushort)
TILED_KERNELS(bf16, ushort)
TILED_KERNELS(mxfp8, Block_mxfp8)
TILED_KERNELS(hc8, Block_hc8)

inline void run_q8_0(__global const Block_q8_0* blocks, int col, float* run) {
    __global const Block_q8_0* block = blocks + col / 32;
    uchar levels[8];
    eight_bytes((__global const uchar*)block->qs + col % 32, levels);
    const float d = from_f16(block->d);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * (char)levels[k];
    }
}

// Values `v` to `v + 7` of a Q5_K block: sub-blocks pair up, the first taking low nibbles, the second high.
inline void run_q5_k(__global const Block_q5_k* blocks, int col, float* run) {
    __global const Block_q5_k* block = blocks + col / 256;
    const int v = col % 256, pair = v / 64, high = (v / 32) % 2, l = v % 32;
    uchar lows[8], fifths[8];
    eight_bytes(block->qs + 32 * pair + l, lows);
    eight_bytes(block->qh + l, fifths);
    int scale, min;
    scale_min_k4(2 * pair + high, block->scales, &scale, &min);
    const float d = from_f16(block->d) * scale, m = from_f16(block->dmin) * min;
    for (int k = 0; k < 8; ++k) {
        const int fifth = (fifths[k] >> (2 * pair + high)) & 1;
        const int level = (high ? lows[k] >> 4 : lows[k] & 0xF) + 16 * fifth;
        run[k] = d * level - m;
    }
}

// Values `v` to `v + 7` of a Q2_K block, which share a scale and a minimum.
inline void run_q2_k(__global const Block_q2_k* blocks, int col, float* run) {
    __global const Block_q2_k* block = blocks + col / 256;
    const int v = col % 256, quarter = (v % 128) / 32;
    __global const uint* bytes = (__global const uint*)(block->qs + 32 * (v / 128) + v % 32);
    const float d = from_f16(block->d) * (block->scales[v / 16] & 0xF);
    const float m = from_f16(block->dmin) * (block->scales[v / 16] >> 4);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * (int)(bytes[k / 4] >> (8 * (k % 4) + 2 * quarter) & 3) - m;
    }
}

// Values `v` to `v + 7` of a Q3_K block, which share a scale.
inline void run_q3_k(__global const Block_q3_k* blocks, int col, float* run) {
    __global const Block_q3_k* block = blocks + col / 256;
    const int v = col % 256, sub = v / 16, quarter = (v % 128) / 32;
    uchar lows[8], thirds[8];
    eight_bytes(block->qs + 32 * (v / 128) + v % 32, lows);
    eight_bytes(block->hmask + v % 32, thirds);
    const int nibble = block->scales[sub % 8] >> (4 * (sub / 8)) & 0xF;
    const int top = block->scales[8 + sub % 4] >> (2 * (sub / 4)) & 3;
    const float d = from_f16(block->d) * ((nibble | top << 4) - 32);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * ((lows[k] >> (2 * quarter) & 3 | (thirds[k] >> (v / 32) & 1) << 2) - 4);
    }
}

// Values `v` to `v + 7` of a Q4_K block, paired as Q5_K's: 16-aligned blocks make the eight bytes one load.
inline void run_q4_k(__global const Block_q4_k* blocks, int col, float* run) {
    __global const Block_q4_k* block = blocks + col / 256;
    const int v = col % 256, pair = v / 64, high = (v / 32) % 2, l = v % 32;
    const uint2 nibbles = *(__global const uint2*)(block->qs + 32 * pair + l);
    int scale, min;
    scale_min_k4(2 * pair + high, block->scales, &scale, &min);
    const float d = from_f16(block->d) * scale, m = from_f16(block->dmin) * min;
    for (int k = 0; k < 8; ++k) {
        const uint word = (k < 4 ? nibbles.x : nibbles.y) >> (8 * (k % 4) + 4 * high);
        run[k] = d * (int)(word & 0xF) - m;
    }
}

// Values `v` to `v + 7` of a Q6_K block: each half's four quarters share bytes of low and high bits, and the
// eight share a scale.
inline void run_q6_k(__global const Block_q6_k* blocks, int col, float* run) {
    __global const Block_q6_k* block = blocks + col / 256;
    const int v = col % 256, side = v / 128, quarter = (v % 128) / 32, l = v % 32;
    uchar lows[8], highs[8];
    eight_bytes(block->ql + 64 * side + 32 * (quarter % 2) + l, lows);
    eight_bytes(block->qh + 32 * side + l, highs);
    const float d = from_f16(block->d) * block->scales[8 * side + l / 16 + 2 * quarter];
    for (int k = 0; k < 8; ++k) {
        const int high = (highs[k] >> (2 * quarter)) & 3;
        const int level = ((quarter < 2 ? lows[k] & 0xF : lows[k] >> 4) | (high << 4)) - 32;
        run[k] = d * level;
    }
}

// Eight grid magnitudes times `scale`, each negated where its bit of `signs` is set.
inline void signed_grid(float scale, ulong grid, uchar signs, float* run) {
    for (int k = 0; k < 8; ++k) {
        const float magnitude = scale * (float)((grid >> (8 * k)) & 0xFF);
        run[k] = (signs >> k) & 1 ? -magnitude : magnitude;
    }
}

inline void run_iq2_xxs(__global const Block_iq2_xxs* blocks, int col, float* run) {
    __global const Block_iq2_xxs* block = blocks + col / 256;
    const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
    __global const ushort* q = block->qs + 4 * sub;
    const uint signs = q[2] | (uint)q[3] << 16;
    const float scale = from_f16(block->d) * (0.5f + (signs >> 28)) * 0.25f;
    const uchar index = (q[eighth / 2] >> (8 * (eighth % 2))) & 0xFF;
    signed_grid(scale, iq2xxs_grid[index], ksigns_iq2xs[(signs >> (7 * eighth)) & 127], run);
}

inline void run_iq2_xs(__global const Block_iq2_xs* blocks, int col, float* run) {
    __global const Block_iq2_xs* block = blocks + col / 256;
    const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
    const uchar scales = block->scales[sub];
    const int nibble = eighth < 2 ? scales & 0xF : scales >> 4;
    const float scale = from_f16(block->d) * (0.5f + nibble) * 0.25f;
    const ushort q = block->qs[4 * sub + eighth];
    signed_grid(scale, iq2xs_grid[q & 511], ksigns_iq2xs[q >> 9], run);
}

inline void run_iq1_m(__global const Block_iq1_m* blocks, int col, float* run) {
    __global const Block_iq1_m* block = blocks + col / 256;
    const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
    __global const ushort* sc = block->scales;
    const ushort bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = from_f16(bits);
    const int s = sc[sub / 2] >> (6 * (sub % 2));
    const float scale = d * (2 * ((s >> (3 * (eighth / 2))) & 7) + 1);
    const uchar high = block->qh[2 * sub + eighth / 2];
    const int shift = eighth % 2 ? 4 : 8;
    const int index = block->qs[4 * sub + eighth] | ((high << shift) & 0x700);
    const float delta = high & (eighth % 2 ? 0x80 : 0x08) ? -0.125f : 0.125f;
    const ulong grid = iq1s_grid[index];
    for (int k = 0; k < 8; ++k) {
        run[k] = scale * ((char)((grid >> (8 * k)) & 0xFF) + delta);
    }
}

// MXFP4's level of the 4-bit `code`: twice an E2M1 value, the sign in bit 3.
inline int mxfp4_level(uint code) {
    const int magnitude = (int)(byte_perm(0x03020100u, 0x0C080604u, code) & 0xFF);
    return code & 8 ? -magnitude : magnitude;
}

inline void run_mxfp4(__global const Block_mxfp4* blocks, int col, float* run) {
    __global const Block_mxfp4* block = blocks + col / 32;
    const int v = col % 32, shift = v < 16 ? 0 : 4;
    const float d = e8m0_half(block->e);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * mxfp4_level((block->qs[v % 16 + k] >> shift) & 0xF);
    }
}

// IQ4_NL's level of the 4-bit `code`.
inline int iq4_nl_level(uint code) {
    const uint four = code & 8 ? byte_perm(IQ4_NL_8, IQ4_NL_12, code) : byte_perm(IQ4_NL_0, IQ4_NL_4, code);
    return (char)(four & 0xFF);
}

inline void run_iq4_nl(__global const Block_iq4_nl* blocks, int col, float* run) {
    __global const Block_iq4_nl* block = blocks + col / 32;
    const int v = col % 32, shift = v < 16 ? 0 : 4;
    uchar codes[8];
    eight_bytes(block->qs + v % 16, codes);
    const float d = from_f16(block->d);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * iq4_nl_level((codes[k] >> shift) & 0xF);
    }
}

inline void run_iq4_xs(__global const Block_iq4_xs* blocks, int col, float* run) {
    __global const Block_iq4_xs* block = blocks + col / 256;
    const int v = col % 256, sub = v / 32, shift = v % 32 < 16 ? 0 : 4;
    const uint2 codes = *(__global const uint2*)(block->qs + 16 * sub + v % 16);
    const float d = from_f16(block->d) * iq4_xs_scale(block->scales_h, block->scales_l, sub);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * iq4_nl_level((k < 4 ? codes.x : codes.y) >> (8 * (k % 4) + shift) & 0xF);
    }
}

// The 4-bit level of value `v + k`, `k` less than 8, of a block of 32 with the `codes` of value `v`'s byte and on.
inline int nibble_level(const uchar* codes, int v, int k) { return codes[k] >> (v < 16 ? 0 : 4) & 0xF; }

inline void run_q4_0(__global const Block_q4_0* blocks, int col, float* run) {
    __global const Block_q4_0* block = blocks + col / 32;
    uchar codes[8];
    eight_bytes(block->qs + col % 16, codes);
    const float d = from_f16(block->d);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * (nibble_level(codes, col % 32, k) - 8);
    }
}

inline void run_q4_1(__global const Block_q4_1* blocks, int col, float* run) {
    __global const Block_q4_1* block = blocks + col / 32;
    uchar codes[8];
    eight_bytes(block->qs + col % 16, codes);
    const float d = from_f16(block->d), m = from_f16(block->m);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * nibble_level(codes, col % 32, k) + m;
    }
}

// nibble_level's under the value's bit of the fifth bits `qh`.
inline int topped_level(__global const ushort* qh, const uchar* codes, int v, int k) {
    return nibble_level(codes, v, k) | (qh[v / 16] >> (v % 16 + k) & 1) << 4;
}

inline void run_q5_0(__global const Block_q5_0* blocks, int col, float* run) {
    __global const Block_q5_0* block = blocks + col / 32;
    uchar codes[8];
    eight_bytes(block->qs + col % 16, codes);
    const float d = from_f16(block->d);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * (topped_level(block->qh, codes, col % 32, k) - 16);
    }
}

inline void run_q5_1(__global const Block_q5_1* blocks, int col, float* run) {
    __global const Block_q5_1* block = blocks + col / 32;
    uchar codes[8];
    eight_bytes(block->qs + col % 16, codes);
    const float d = from_f16(block->d), m = from_f16(block->m);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * topped_level(block->qh, codes, col % 32, k) + m;
    }
}

inline void run_q2_0(__global const Block_q2_0* blocks, int col, float* run) {
    __global const Block_q2_0* block = blocks + col / 64;
    const int codes = block->qs[col % 64 / 8];
    const float d = from_f16(block->d);
    for (int k = 0; k < 8; ++k) {
        run[k] = d * ((codes >> (2 * k) & 3) - 1);
    }
}

inline void run_iq3_xxs(__global const Block_iq3_xxs* blocks, int col, float* run) {
    __global const Block_iq3_xxs* block = blocks + col / 256;
    const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
    const uint signs = block->signs[2 * sub] | (uint)block->signs[2 * sub + 1] << 16;
    const float scale = from_f16(block->d) * (0.5f + (signs >> 28)) * 0.5f;
    __global const uchar* q = block->qs + 8 * sub + 2 * eighth;
    const ulong grid = iq3xxs_grid[q[0]] | (ulong)iq3xxs_grid[q[1]] << 32;
    signed_grid(scale, grid, ksigns_iq2xs[(signs >> (7 * eighth)) & 127], run);
}

inline void run_iq1_s(__global const Block_iq1_s* blocks, int col, float* run) {
    __global const Block_iq1_s* block = blocks + col / 256;
    const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
    const ushort qh = block->qh[sub];
    const float scale = from_f16(block->d) * (2 * ((qh >> 12) & 7) + 1);
    const int index = block->qs[4 * sub + eighth] | (((qh >> (3 * eighth)) & 7) << 8);
    const float delta = qh & 0x8000 ? -0.125f : 0.125f;
    const ulong grid = iq1s_grid[index];
    for (int k = 0; k < 8; ++k) {
        run[k] = scale * ((char)((grid >> (8 * k)) & 0xFF) + delta);
    }
}

inline void run_iq3_s(__global const Block_iq3_s* blocks, int col, float* run) {
    __global const Block_iq3_s* block = blocks + col / 256;
    const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
    const int nibble = (block->scales[sub / 2] >> (4 * (sub % 2))) & 0xF;
    const float scale = from_f16(block->d) * (2 * nibble + 1);
    const uint high = block->qh[sub] >> (2 * eighth);
    __global const uchar* q = block->qs + 8 * sub + 2 * eighth;
    const ulong grid = iq3s_grid[q[0] | (high & 1) << 8] | (ulong)iq3s_grid[q[1] | (high & 2) << 7] << 32;
    signed_grid(scale, grid, block->signs[4 * sub + eighth], run);
}

inline void run_iq2_s(__global const Block_iq2_s* blocks, int col, float* run) {
    __global const Block_iq2_s* block = blocks + col / 256;
    const int v = col % 256, sub = v / 32, eighth = (v % 32) / 8;
    const uchar scales = block->scales[sub];
    const int nibble = eighth < 2 ? scales & 0xF : scales >> 4;
    const float scale = from_f16(block->d) * (0.5f + nibble) * 0.25f;
    const int index = block->qs[4 * sub + eighth] | ((block->qh[sub] << (8 - 2 * eighth)) & 0x300);
    signed_grid(scale, iq2s_grid[index], block->signs[4 * sub + eighth], run);
}

MATRIX_KERNEL(q8_0, Block_q8_0, 32, 8)
MATRIX_KERNEL(q5_k, Block_q5_k, 256, 8)
MATRIX_KERNEL(q2_k, Block_q2_k, 256, 8)
MATRIX_KERNEL(q3_k, Block_q3_k, 256, 8)
MATRIX_KERNEL(q4_k, Block_q4_k, 256, 8)
MATRIX_KERNEL(q6_k, Block_q6_k, 256, 8)
MATRIX_KERNEL(iq2_xxs, Block_iq2_xxs, 256, 8)
MATRIX_KERNEL(iq2_xs, Block_iq2_xs, 256, 8)
MATRIX_KERNEL(iq1_m, Block_iq1_m, 256, 8)
MATRIX_KERNEL(mxfp4, Block_mxfp4, 32, 8)
MATRIX_KERNEL(iq4_nl, Block_iq4_nl, 32, 8)
MATRIX_KERNEL(iq4_xs, Block_iq4_xs, 256, 8)
MATRIX_KERNEL(q4_0, Block_q4_0, 32, 8)
MATRIX_KERNEL(q4_1, Block_q4_1, 32, 8)
MATRIX_KERNEL(q5_0, Block_q5_0, 32, 8)
MATRIX_KERNEL(q5_1, Block_q5_1, 32, 8)
MATRIX_KERNEL(q2_0, Block_q2_0, 64, 8)
MATRIX_KERNEL(iq3_xxs, Block_iq3_xxs, 256, 8)
MATRIX_KERNEL(iq1_s, Block_iq1_s, 256, 8)
MATRIX_KERNEL(iq3_s, Block_iq3_s, 256, 8)
MATRIX_KERNEL(iq2_s, Block_iq2_s, 256, 8)

// Thread a float: sums the `count` parts of the products, `n` floats apart in `parts`, into `out`, in order.
KERNEL void sum_parts(__global const float* restrict parts, __global float* restrict out, int n, int count) {
    const int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i < n) {
        float sum = 0.0f;
        for (int p = 0; p < count; ++p) {
            sum += parts[(size_t)p * n + i];
        }
        out[i] = sum;
    }
}

// Block (token, 1,024 values), a warp 128 of them: rounds the token's row of `cols` floats in `x` to
// int8 levels, each group scaled so its largest magnitude is 127, into its row of `out`, with each group's scale
// and the sum of the values its levels stand for.
KERNEL void round_to_int8(__global uchar* out, __global const float* x, int cols) {
    const int at = (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
    const size_t token = blockIdx_x;
    const float4 values = load_neighbours(x + token * cols, cols, at);
    round_groups(values, out + token * int8_row_bytes(cols), cols, at, LANE);
}

// As `round_to_int8` for the rows rotated, each run of 128 values of its own; `cols` are whole runs.
KERNEL void round_to_int8_rotated(__global uchar* out, __global const float* x, int cols) {
    const int at = (blockIdx_y * blockDim_x + threadIdx_x) * NEIGHBOURS;
    const size_t token = blockIdx_x;
    const float4 values = load_neighbours(x + token * cols, cols, at);
    round_groups(rotate_run(values, LANE), out + token * int8_row_bytes(cols), cols, at, LANE);
}

// Copies the `count` rows of `from` that `rows` names, `width` bytes each, into `to` in the list's order. A
// thread a byte.
KERNEL void gather_row_bytes(__global const uchar* from, __global const uint* rows, __global uchar* to, int count,
                             int width) {
    const size_t i = (size_t)blockIdx_x * blockDim_x + threadIdx_x;
    if (i < (size_t)count * width) {
        to[i] = from[(size_t)rows[i / width] * width + i % width];
    }
}

// Block of 256 threads: each thread converts eight floats of `x` to f16, `n` of them in all.
KERNEL void to_half(__global ushort* out, __global const float* x, ulong n) {
    const size_t i = ((size_t)blockIdx_x * blockDim_x + threadIdx_x) * 8;
    for (size_t k = i; k < min(i + 8, (size_t)n); ++k) {
        out[k] = f2h(x[k]);
    }
}

// The matrices of a launch of the grouped single-token kernels, taken by value: vectors, which a variable index
// reads in registers, where it puts arrays in memory.
typedef struct {
    ulong8 at;
} Matrices;

// Defines `matrix_name_grouped<suffix>`, CUDA's `grouped_products` of up to `MOST` tokens, by `STEP` steps a load.
// TODO: time the steps, and longer ones in threads of twice the registers as CUDA's `_grouped_long`, on an Arc card.
#define GROUPED_FLOATS(name, suffix, PER_BLOCK, MOST, STEP)                                                        \
    KERNEL void matrix_##name##_grouped##suffix(Matrices matrices, __global const float* x, __global float* out,   \
                                                int rows, int cols, int count, int tokens) {                       \
        const int at = warp_row(), lane = LANE;                                                                    \
        if (at >= count * rows) {                                                                                  \
            return;                                                                                                \
        }                                                                                                          \
        const int m = at / rows, row = at % rows;                                                                  \
        const size_t stride = (size_t)count * cols;                                                                \
        __global const Block_##name* w =                                                                           \
            (__global const Block_##name*)matrices.at[m] + (size_t)row * (cols / PER_BLOCK);                       \
        __global const float* inputs = x + (size_t)m * cols;                                                       \
        float sums[MOST];                                                                                          \
        for (int t = 0; t < MOST; ++t) {                                                                           \
            sums[t] = 0.0f;                                                                                        \
        }                                                                                                          \
        for (int col = 4 * lane; col < cols; col += 128 * STEP) {                                                  \
            uint2 loaded[STEP];                                                                                    \
            float4 in[STEP][MOST];                                                                                 \
            for (int s = 0; s < STEP; ++s) {                                                                       \
                const int from = col + 128 * s;                                                                    \
                if (from < cols) {                                                                                 \
                    loaded[s] = loaded_##name(w, from);                                                            \
                    for (int t = 0; t < MOST; ++t) {                                                               \
                        if (t < tokens) {                                                                          \
                            in[s][t] = *(__global const float4*)(inputs + t * stride + from);                      \
                        }                                                                                          \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            for (int s = 0; s < STEP; ++s) {                                                                       \
                if (col + 128 * s < cols) {                                                                        \
                    float run[4];                                                                                  \
                    values_##name(loaded[s], run);                                                                 \
                    for (int t = 0; t < MOST; ++t) {                                                               \
                        if (t < tokens) {                                                                          \
                            sums[t] = fma(run[0], in[s][t].x, sums[t]);                                            \
                            sums[t] = fma(run[1], in[s][t].y, sums[t]);                                            \
                            sums[t] = fma(run[2], in[s][t].z, sums[t]);                                            \
                            sums[t] = fma(run[3], in[s][t].w, sums[t]);                                            \
                        }                                                                                          \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        for (int t = 0; t < MOST; ++t) {                                                                           \
            if (t < tokens) {                                                                                      \
                const float sum = warp_sum(sums[t]);                                                               \
                if (lane == 0) {                                                                                   \
                    out[(size_t)t * count * rows + at] = sum;                                                      \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }
#define GROUPED_FLOAT_KERNELS(name, PER_BLOCK)                                                                     \
    GROUPED_FLOATS(name, , PER_BLOCK, 1, 4)                                                                        \
    GROUPED_FLOATS(name, _3, PER_BLOCK, 3, 2)                                                                      \
    GROUPED_FLOATS(name, _8, PER_BLOCK, 8, 2)

GROUPED_FLOAT_KERNELS(mxfp8, 128)
GROUPED_FLOAT_KERNELS(hc8, 64)

// The matrices of a launch of the single-token kernels that read one int8 row, each into its own floats, taken
// by value: matrix `m` takes the blocks from `first[m]` on, an unused one none.
typedef struct {
    ulong8 at;
    ulong8 out;
    int8 rows;
    int8 first;
} OneRow;

// The matrix of `matrices` that block `block` of a one-row launch takes, its outputs and rows, and the block's
// place in it.
inline int one_row(const OneRow* matrices, int block, ulong* w, __global float** out, int* rows) {
    int m = 0;
    for (int i = 1; i < 8; ++i) {
        m = block >= matrices->first[i] ? i : m;
    }
    *w = matrices->at[m];
    *out = (__global float*)matrices->out[m];
    *rows = matrices->rows[m];
    return block - matrices->first[m];
}

// The int8 rows of `count` tokens from `x`, `stride` bytes apart, the last repeated past them.
inline void token_rows(__global const uchar* x, size_t stride, int count, __global const uchar** tokens) {
    for (int t = 0; t < FEW_TOKENS; ++t) {
        tokens[t] = x + (size_t)min(t, count - 1) * stride;
    }
}

// The few-token products in `sums` of the row `row` into token `t`'s outputs at `out + t * stride`.
inline void write_few(const float* sums, int count, int lanes, int row, int rows, __global float* out,
                      size_t stride) {
    if (threadIdx_x % lanes == 0 && row < rows) {
        for (int t = 0; t < FEW_TOKENS; ++t) {
            if (t < count) {
                out[t * stride + row] = sums[t];
            }
        }
    }
}

// The single-token kernels: the grouped one multiplies matrix `blockIdx.y` with the int8 row `blockIdx.y *
// x_stride` bytes into `x`, into its `rows` floats of `out`, a matrix's after another's; the picked one goes over
// its `count` picks once a run of `span` matrices of `table`, pick `p` of run `r` taking the matrix `picks[p]`
// names in its run and the int8 row `p / per_row * x_stride` bytes into `x`; the one-row ones multiply each
// matrix of `matrices` with the int8 row `x`, or with each of `tokens` int8 rows from `x` on, a matrix's outputs a
// token after another's.
#define SINGLE_PRODUCTS(name, NAME)                                                                                \
    KERNEL_OF(NAME##_ROWS * 32)                                                                                    \
    void int8_##name##_1(__global const Block_##name* w, __global const uchar* x, __global float* out, int rows,   \
                         int cols) {                                                                               \
        __local int4 staged[NAME##_DOTS ? STAGED_COLS / 16 : 1];                                                   \
        int row;                                                                                                   \
        const float sum = single_product_##name(w, x, rows, cols, blockIdx_x, &row, staged);                       \
        if (threadIdx_x % single_lanes(cols) == 0 && row < rows) {                                                 \
            out[row] = sum;                                                                                        \
        }                                                                                                          \
    }                                                                                                              \
    KERNEL_OF(NAME##_ROWS * 32)                                                                                    \
    void int8_grouped_##name##_1(Matrices matrices, __global const uchar* x, __global float* out, int rows,        \
                                 int cols, int x_stride) {                                                         \
        __local int4 staged[NAME##_DOTS ? STAGED_COLS / 16 : 1];                                                   \
        const int m = blockIdx_y;                                                                                  \
        __global const Block_##name* w = (__global const Block_##name*)matrices.at[m];                             \
        int row;                                                                                                   \
        const float sum = single_product_##name(w, x + (size_t)m * x_stride, rows, cols, blockIdx_x, &row, staged);\
        if (threadIdx_x % single_lanes(cols) == 0 && row < rows) {                                                 \
            out[(size_t)m * rows + row] = sum;                                                                     \
        }                                                                                                          \
    }                                                                                                              \
    KERNEL_OF(NAME##_ROWS * 32)                                                                                    \
    void int8_picked_##name##_1(__global const ulong* table, __global const uint* picks, __global const uchar* x,  \
                                __global float* out, int rows, int cols, int x_stride, int per_row, int count,     \
                                int span) {                                                                        \
        __local int4 staged[NAME##_DOTS ? STAGED_COLS / 16 : 1];                                                   \
        const int m = blockIdx_y, pick = m % count;                                                                \
        __global const uchar* token = x + (size_t)(pick / per_row) * x_stride;                                     \
        __global const Block_##name* w = (__global const Block_##name*)table[m / count * span + picks[pick]];      \
        if (w == 0) {                                                                                              \
            return;                                                                                                \
        }                                                                                                          \
        int row;                                                                                                   \
        const float sum = single_product_##name(w, token, rows, cols, blockIdx_x, &row, staged);                   \
        if (threadIdx_x % single_lanes(cols) == 0 && row < rows) {                                                 \
            out[(size_t)m * rows + row] = sum;                                                                     \
        }                                                                                                          \
    }                                                                                                              \
    KERNEL_OF(NAME##_ROWS * 32)                                                                                    \
    void int8_one_row_##name##_1(OneRow matrices, __global const uchar* x, int cols) {                             \
        __local int4 staged[NAME##_DOTS ? STAGED_COLS / 16 : 1];                                                   \
        ulong at;                                                                                                  \
        __global float* out;                                                                                       \
        int rows, row;                                                                                             \
        const int block = one_row(&matrices, blockIdx_x, &at, &out, &rows);                                        \
        const float sum =                                                                                          \
            single_product_##name((__global const Block_##name*)at, x, rows, cols, block, &row, staged);           \
        if (threadIdx_x % single_lanes(cols) == 0 && row < rows) {                                                 \
            out[row] = sum;                                                                                        \
        }                                                                                                          \
    }                                                                                                              \
    KERNEL_OF(NAME##_ROWS * 32)                                                                                    \
    void int8_one_row_##name##_8(OneRow matrices, __global const uchar* x, int cols, int tokens) {                 \
        ulong at;                                                                                                  \
        __global float* out;                                                                                       \
        int rows, row;                                                                                             \
        const int block = one_row(&matrices, blockIdx_x, &at, &out, &rows);                                        \
        __global const uchar* rows_of[FEW_TOKENS];                                                                 \
        token_rows(x, int8_row_bytes(cols), tokens, rows_of);                                                      \
        float sums[FEW_TOKENS];                                                                                    \
        few_product_##name((__global const Block_##name*)at, rows_of, rows, cols, block, tokens, &row, sums);      \
        write_few(sums, tokens, single_lanes(cols), row, rows, out, rows);                                         \
    }

// Tokens whose products a packed block adds up at once.
#define PACKED_TOKENS 4

// Which of the `count` picks name the matrix that pick `pick` does, in order, into `same`, and how many do, at most
// FEW_TOKENS; none where one before `pick` does.
inline int same_picks(__global const uint* picks, int count, int pick, int* same) {
    const uint named = picks[pick];
    int found = 0;
    for (int t = 0; t < FEW_TOKENS; ++t) {
        same[t] = pick;
    }
    for (int i = 0; i < count; ++i) {
        if (picks[i] != named) {
            continue;
        }
        if (i < pick) {
            return 0;
        }
        for (int t = 0; t < FEW_TOKENS; ++t) {
            same[t] = t == found ? i : same[t];
        }
        found = min(found + 1, FEW_TOKENS);
    }
    return found;
}

// Defines `table_products_name_TOKENS`: the products of the block's rows of `w`, matrix `at` of `all`, with the rows of
// `x` for it of TOKENS tokens from `first`.
#define TABLE_PRODUCTS(name, NAME, TOKENS)                                                                         \
    STEP_PRODUCT(name, NAME, TOKENS)                                                                               \
    inline void table_products_##name##_##TOKENS(__global const Block_##name* w, int at, int all, int first,       \
                                                 __global const uchar* x, __global float* out, int rows, int cols, \
                                                 int x_stride, int lanes) {                                        \
        __global const uchar* tokens[TOKENS];                                                                      \
        for (int t = 0; t < TOKENS; ++t) {                                                                         \
            tokens[t] = x + ((size_t)(first + t) * all + at) * x_stride;                                           \
        }                                                                                                          \
        int row;                                                                                                   \
        float sums[TOKENS];                                                                                        \
        step_product_##name##_##TOKENS(w, tokens, rows, cols, blockIdx_x, lanes, &row, sums);                      \
        if (threadIdx_x % lanes == 0 && row < rows) {                                                              \
            for (int t = 0; t < TOKENS; ++t) {                                                                     \
                out[((size_t)(first + t) * all + at) * rows + row] = sums[t];                                      \
            }                                                                                                      \
        }                                                                                                          \
    }

// The few-token kernels: `tokens` rows of `x`, at most FEW_TOKENS; the grouped one multiplies matrix
// `blockIdx.y` with each token's int8 row for it, a token's rows, `x_stride` bytes apart, and its outputs after
// another's. The spans one takes tiles as the grouped int8 kernels do, of at most FEW_TOKENS tokens. In the picked one,
// `lanes` threads to a row, the first of the picks that name a matrix takes all of those; the packed one of one token
// takes picks that each name a matrix of their own. `shared_products` multiplies `w` with the int8 rows of the `naming`
// picks `same`, at most FEW_TOKENS, its rows decoded once for each four.
// `int8_table_name_8` takes picks by which each token picks all of the table's matrices in their order.
// TODO: time the packed ones' blocks of 128 threads against 256 on an Intel card.
// TODO: time Q6_K, S8_K and IQ4_NL there with their words loaded 16 bytes at a time, as `kernels/quads.cuh` does.
#define FEW_PRODUCTS(name, NAME)                                                                                   \
    PACKED_PRODUCT(name, NAME, 1)                                                                                  \
    PACKED_PRODUCT(name, NAME, 2)                                                                                  \
    PACKED_PRODUCT(name, NAME, 4)                                                                                  \
    TABLE_PRODUCTS(name, NAME, 1)                                                                                  \
    TABLE_PRODUCTS(name, NAME, 2)                                                                                  \
    TABLE_PRODUCTS(name, NAME, 3)                                                                                  \
    TABLE_PRODUCTS(name, NAME, 4)                                                                                  \
    inline void shared_products_##name(__global const Block_##name* w, const int* same, int naming,                \
                                       __global const uchar* x, __global float* out, int rows, int cols,           \
                                       int x_stride, int per_row, int lanes) {                                     \
        for (int first = 0; first < naming; first += PACKED_TOKENS) {                                              \
            const int left = naming - first;                                                                       \
            __global const uchar* tokens[PACKED_TOKENS];                                                           \
            int four[PACKED_TOKENS], row = rows;                                                                   \
            float sums[PACKED_TOKENS];                                                                             \
            for (int t = 0; t < PACKED_TOKENS; ++t) {                                                              \
                four[t] = first == 0 ? same[t] : same[PACKED_TOKENS + t];                                          \
                tokens[t] = x + (size_t)(four[t] / per_row) * x_stride;                                            \
            }                                                                                                      \
            if (left == 1) {                                                                                       \
                packed_product_##name##_1(w, tokens, rows, cols, blockIdx_x, 1, lanes, &row, sums);                \
            } else if (left == 2) {                                                                                \
                packed_product_##name##_2(w, tokens, rows, cols, blockIdx_x, 2, lanes, &row, sums);                \
            } else {                                                                                               \
                packed_product_##name##_4(w, tokens, rows, cols, blockIdx_x, min(left, PACKED_TOKENS), lanes, &row,\
                                          sums);                                                                   \
            }                                                                                                      \
            if (threadIdx_x % lanes == 0 && row < rows) {                                                          \
                for (int t = 0; t < PACKED_TOKENS; ++t) {                                                          \
                    if (t < left) {                                                                                \
                        out[(size_t)four[t] * rows + row] = sums[t];                                               \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }                                                                                                              \
    KERNEL_OF(NAME##_ROWS * 32)                                                                                    \
    void int8_##name##_8(__global const Block_##name* w, __global const uchar* x, __global float* out, int rows,   \
                         int cols, int tokens) {                                                                   \
        const int row = blockIdx_x * NAME##_ROWS + threadIdx_x / 32, lane = LANE;                                  \
        if (row >= rows) {                                                                                         \
            return;                                                                                                \
        }                                                                                                          \
        __global const Block_##name* blocks = w + (size_t)row * (cols / NAME##_VALUES);                            \
        const size_t row_bytes = int8_row_bytes(cols);                                                             \
        float sums[FEW_TOKENS];                                                                                    \
        for (int t = 0; t < FEW_TOKENS; ++t) {                                                                     \
            sums[t] = 0.0f;                                                                                        \
        }                                                                                                          \
        for (int col = 64 * lane; col < cols; col += 64 * 32) {                                                    \
            int q[16];                                                                                             \
            float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                      \
            decode_##name(blocks, col, q, d, m);                                                                   \
            for (int t = 0; t < FEW_TOKENS; ++t) {                                                                 \
                if (t < tokens) {                                                                                  \
                    __global const uchar* token = x + t * row_bytes;                                               \
                    __global const float* x_scales = (__global const float*)(token + cols);                        \
                    int levels[16], dots[64 / NAME##_SCALE];                                                       \
                    token_levels(token, 0, false, col, levels);                                                    \
                    decoded_dots(q, levels, NAME##_SCALE, dots);                                                   \
                    sums[t] = add_dots(dots, d, m, NAME##_SCALE, SUMMED(NAME), col, x_scales,                      \
                                       x_scales + cols / 32, sums[t]);                                             \
                    if (ADDED(NAME)) {                                                                             \
                        sums[t] = less_minimums(levels, m, x_scales[col / 32], x_scales[col / 32 + 1], sums[t]);   \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        for (int t = 0; t < FEW_TOKENS; ++t) {                                                                     \
            if (t < tokens) {                                                                                      \
                const float sum = warp_sum(sums[t]);                                                               \
                if (lane == 0) {                                                                                   \
                    out[(size_t)t * rows + row] = sum;                                                             \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }                                                                                                              \
    KERNEL_OF(NAME##_ROWS * 32)                                                                                    \
    void int8_grouped_##name##_8(Matrices matrices, __global const uchar* x, __global float* out, int rows,        \
                                 int cols, int x_stride, int tokens) {                                             \
        const int m = blockIdx_y, count = gridDim_y;                                                               \
        __global const Block_##name* w = (__global const Block_##name*)matrices.at[m];                             \
        __global const uchar* rows_of[FEW_TOKENS];                                                                 \
        token_rows(x + (size_t)m * x_stride, (size_t)count * x_stride, tokens, rows_of);                           \
        int row;                                                                                                   \
        float sums[FEW_TOKENS];                                                                                    \
        few_product_##name(w, rows_of, rows, cols, blockIdx_x, tokens, &row, sums);                                \
        write_few(sums, tokens, single_lanes(cols), row, rows, out + (size_t)m * rows, (size_t)count * rows);      \
    }                                                                                                              \
    KERNEL_OF(NAME##_ROWS * 32)                                                                                    \
    void int8_spans_##name##_8(__global const ulong* matrices, __global const int* tiles, __global const uchar* x, \
                               __global const uint* x_rows, __global float* out, int rows, int cols) {             \
        __local int4 staged[NAME##_DOTS ? STAGED_COLS / 16 : 1];                                                   \
        __global const int* tile = tiles + 3 * blockIdx_y;                                                         \
        __global const Block_##name* w = (__global const Block_##name*)matrices[tile[0]];                          \
        const int first = tile[1], count = tile[2];                                                                \
        __global float* to = out + (size_t)first * rows;                                                           \
        __global const uchar* rows_of[FEW_TOKENS];                                                                 \
        for (int t = 0; t < FEW_TOKENS; ++t) {                                                                     \
            const int token = first + min(t, count - 1);                                                           \
            rows_of[t] = x + (x_rows != 0 ? (size_t)x_rows[token] : (size_t)token) * int8_row_bytes(cols);         \
        }                                                                                                          \
        int row;                                                                                                   \
        /* One token's products take the single-token kernel's quicker steps. */                                   \
        if (count == 1) {                                                                                          \
            const float sum = single_product_##name(w, rows_of[0], rows, cols, blockIdx_x, &row, staged);          \
            if (threadIdx_x % single_lanes(cols) == 0 && row < rows) {                                             \
                to[row] = sum;                                                                                     \
            }                                                                                                      \
            return;                                                                                                \
        }                                                                                                          \
        float sums[FEW_TOKENS];                                                                                    \
        few_product_##name(w, rows_of, rows, cols, blockIdx_x, count, &row, sums);                                 \
        write_few(sums, count, single_lanes(cols), row, rows, to, rows);                                           \
    }                                                                                                              \
    KERNEL_OF(128)                                                                                                 \
    void int8_picked_##name##_8(__global const ulong* table, __global const uint* picks, __global const uchar* x,  \
                                __global float* out, int rows, int cols, int x_stride, int per_row, int count,     \
                                int span, int lanes) {                                                             \
        const int m = blockIdx_y, pick = m % count;                                                                \
        int same[FEW_TOKENS];                                                                                      \
        const int naming = same_picks(picks, count, pick, same);                                                   \
        __global const Block_##name* w = (__global const Block_##name*)table[m / count * span + picks[pick]];      \
        if (w == 0) {                                                                                              \
            return;                                                                                                \
        }                                                                                                          \
        shared_products_##name(w, same, naming, x, out + (size_t)(m - pick) * rows, rows, cols, x_stride, per_row, \
                               lanes);                                                                             \
    }                                                                                                              \
    KERNEL_OF(128)                                                                                                 \
    void int8_picked_##name##_packed_1(__global const ulong* table, __global const uint* picks,                    \
                                       __global const uchar* x, __global float* out, int rows, int cols,           \
                                       int x_stride, int per_row, int count, int span, int lanes) {                \
        const int m = blockIdx_y, pick = m % count;                                                                \
        __global const Block_##name* w = (__global const Block_##name*)table[m / count * span + picks[pick]];      \
        if (w == 0) {                                                                                              \
            return;                                                                                                \
        }                                                                                                          \
        __global const uchar* tokens[1] = {x + (size_t)(pick / per_row) * x_stride};                               \
        int row = rows;                                                                                            \
        float sums[1];                                                                                             \
        packed_product_##name##_1(w, tokens, rows, cols, blockIdx_x, 1, lanes, &row, sums);                        \
        if (threadIdx_x % lanes == 0 && row < rows) {                                                              \
            out[(size_t)m * rows + row] = sums[0];                                                                 \
        }                                                                                                          \
    }                                                                                                              \
    KERNEL_OF(128)                                                                                                 \
    void int8_table_##name##_8(__global const ulong* table, __global const uint* picks, __global const uchar* x,   \
                               __global float* out, int rows, int cols, int x_stride, int per_row, int count,      \
                               int span, int lanes) {                                                              \
        const int at = blockIdx_y, all = gridDim_y, tokens = count / all;                                          \
        __global const Block_##name* w = (__global const Block_##name*)table[at];                                  \
        if (w == 0) {                                                                                              \
            return;                                                                                                \
        }                                                                                                          \
        for (int first = 0; first < tokens; first += PACKED_TOKENS) {                                              \
            switch (min(tokens - first, PACKED_TOKENS)) {                                                          \
                case 1:                                                                                            \
                    table_products_##name##_1(w, at, all, first, x, out, rows, cols, x_stride, lanes);             \
                    break;                                                                                         \
                case 2:                                                                                            \
                    table_products_##name##_2(w, at, all, first, x, out, rows, cols, x_stride, lanes);             \
                    break;                                                                                         \
                case 3:                                                                                            \
                    table_products_##name##_3(w, at, all, first, x, out, rows, cols, x_stride, lanes);             \
                    break;                                                                                         \
                default:                                                                                           \
                    table_products_##name##_4(w, at, all, first, x, out, rows, cols, x_stride, lanes);             \
            }                                                                                                      \
        }                                                                                                          \
    }

// Bytes between rows of 128 levels in local memory: the padding spreads the reads over the banks.
#define TILE_STRIDE 144

// Block (128 rows, `tokens` tokens, 32 or 128) of 256 threads: the products of the matrix's rows with the
// tokens' int8 rows in `x`, the rows `x_rows` names when given, over the steps of 128 columns from `first_step`
// to `last_step`, into `out`, a token's outputs after another's. Each pair of threads decodes a row's 128 levels
// of the step; each thread then takes `tokens / 16` tokens of 8 rows, a scale's worth of dot products at a time,
// and adds each product times its scales. With `summed` parts in `out`, 0 or more, the block adds its sums to
// theirs as `sum_parts` does.
#define INT8_TILES(name, NAME)                                                                                     \
    inline void int8_tile_##name(__global const Block_##name* w, __global const uchar* x,                          \
                                 __global const uint* x_rows, __global float* out, int rows, int cols,             \
                                 int first_row, int first_token, int count, int first_step, int last_step,         \
                                 int summed, int tokens, __local uchar* xq, __local uchar* wq,                     \
                                 __local float* x_scales, __local float* x_sums, __local float* w_scales,          \
                                 __local float* w_minimums) {                                                      \
        const int SCALE = NAME##_SCALE, SCALES = 128 / NAME##_SCALE;                                               \
        const int tid = threadIdx_x, ty = tid / 16, tx = tid % 16;                                                 \
        const int per = tokens / 16;                                                                               \
        const size_t row_bytes = int8_row_bytes(cols);                                                             \
        const int decoded_row = tid / 2, side = tid % 2;                                                           \
        __global const Block_##name* blocks =                                                                      \
            w + (size_t)min(first_row + decoded_row, rows - 1) * (cols / NAME##_VALUES);                           \
        float acc[8][8];                                                                                           \
        for (int i = 0; i < 8; ++i) {                                                                              \
            for (int j = 0; j < 8; ++j) {                                                                          \
                acc[i][j] = 0.0f;                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        for (int step = first_step; step < last_step; ++step) {                                                    \
            for (int i = tid; i < tokens * 8; i += blockDim_x) {                                                   \
                const int r = i / 8, chunk = i % 8;                                                                \
                int4 values = (int4)(0);                                                                           \
                if (r < count) {                                                                                   \
                    const int token = first_token + r;                                                             \
                    __global const uchar* row = x + (x_rows != 0 ? (size_t)x_rows[token] : (size_t)token) * row_bytes; \
                    values = *(__global const int4*)(row + step * 128 + chunk * 16);                               \
                }                                                                                                  \
                *(__local int4*)(xq + r * TILE_STRIDE + chunk * 16) = values;                                      \
            }                                                                                                      \
            for (int r = tid; r < tokens; r += blockDim_x) {                                                       \
                const int token = first_token + min(r, count - 1);                                                 \
                __global const uchar* row = x + (x_rows != 0 ? (size_t)x_rows[token] : (size_t)token) * row_bytes; \
                __global const float* scales = (__global const float*)(row + cols);                                \
                for (int k = 0; k < 4; ++k) {                                                                      \
                    x_scales[r * 4 + k] = scales[step * 4 + k];                                                    \
                    if (SUMMED(NAME)) {                                                                            \
                        x_sums[r * 4 + k] = scales[cols / 32 + step * 4 + k];                                      \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            {                                                                                                      \
                int q[16];                                                                                         \
                float d[64 / NAME##_SCALE], m[64 / NAME##_SCALE];                                                  \
                decode_##name(blocks, step * 128 + side * 64, q, d, m);                                            \
                for (int i = 0; i < 4; ++i) {                                                                      \
                    *(__local int4*)(wq + decoded_row * TILE_STRIDE + side * 64 + 16 * i) =                        \
                        (int4)(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]);                                \
                }                                                                                                  \
                for (int i = 0; i < 64 / NAME##_SCALE; ++i) {                                                      \
                    w_scales[(side * (64 / NAME##_SCALE) + i) * 128 + decoded_row] = d[i];                         \
                    if (NAME##_MINIMUMS) {                                                                         \
                        w_minimums[(side * (64 / NAME##_SCALE) + i) * 128 + decoded_row] = m[i];                   \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            for (int h = 0; h < SCALES; ++h) {                                                                     \
                /* `totals`: each token's levels under the scale, which a minimum of 16 columns multiplies. */     \
                int dots[8][8], totals[8];                                                                         \
                for (int i = 0; i < 8; ++i) {                                                                      \
                    totals[i] = 0;                                                                                 \
                    for (int j = 0; j < 8; ++j) {                                                                  \
                        dots[i][j] = 0;                                                                            \
                    }                                                                                              \
                }                                                                                                  \
                for (int k = 0; k < SCALE / 4; ++k) {                                                              \
                    int b[8];                                                                                      \
                    for (int j = 0; j < 8; ++j) {                                                                  \
                        b[j] = *(__local const int*)(wq + (tx + 16 * j) * TILE_STRIDE + h * SCALE + 4 * k);        \
                    }                                                                                              \
                    for (int i = 0; i < per; ++i) {                                                                \
                        const int a = *(__local const int*)(xq + (ty + 16 * i) * TILE_STRIDE + h * SCALE + 4 * k); \
                        for (int j = 0; j < 8; ++j) {                                                              \
                            dots[i][j] = dp4a(a, b[j], dots[i][j]);                                                \
                        }                                                                                          \
                        if (ADDED(NAME)) {                                                                         \
                            totals[i] = dp4a(a, 0x01010101, totals[i]);                                            \
                        }                                                                                          \
                    }                                                                                              \
                }                                                                                                  \
                for (int i = 0; i < per; ++i) {                                                                    \
                    const int r = ty + 16 * i;                                                                     \
                    const float xd = x_scales[r * 4 + h * SCALE / 32];                                             \
                    const float xs = SUMMED(NAME)  ? x_sums[r * 4 + h * SCALE / 32]                                \
                                     : ADDED(NAME) ? (float)totals[i] * xd                                         \
                                                   : 0.0f;                                                         \
                    for (int j = 0; j < 8; ++j) {                                                                  \
                        const int n = tx + 16 * j;                                                                 \
                        acc[i][j] = fma((float)dots[i][j] * xd, w_scales[h * 128 + n], acc[i][j]);                 \
                        if (NAME##_MINIMUMS) {                                                                     \
                            acc[i][j] = fma(-xs, w_minimums[h * 128 + n], acc[i][j]);                              \
                        }                                                                                          \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
        }                                                                                                          \
        for (int i = 0; i < per; ++i) {                                                                            \
            const int r = ty + 16 * i;                                                                             \
            for (int j = 0; j < 8; ++j) {                                                                          \
                const int n = first_row + tx + 16 * j;                                                             \
                if (r < count && n < rows) {                                                                       \
                    __global float* to = out + (size_t)(first_token + r) * rows + n;                               \
                    *to = summed < 0 ? acc[i][j] : (summed == 0 ? 0.0f : *to) + acc[i][j];                         \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

// The local memory of a tile of `TOKENS` tokens, 32 or 128, for `int8_tile`.
#define TILE_SHARED(NAME, TOKENS)                                                                                  \
    __local int4 xq[TOKENS * TILE_STRIDE / 16], wq[128 * TILE_STRIDE / 16];                                        \
    __local float x_scales[TOKENS * 4], x_sums[SUMMED(NAME) ? TOKENS * 4 : 1];                                     \
    __local float w_scales[128 / NAME##_SCALE * 128], w_minimums[NAME##_MINIMUMS ? 128 / NAME##_SCALE * 128 : 1];

#define TILE_LOCALS (__local uchar*)xq, (__local uchar*)wq, x_scales, x_sums, w_scales, w_minimums

#if XE2
// The int8 kernels of several tokens in tiles on Xe2's matrix engine, as the portable ones below take them: 16
// subgroups of 16 a block of 128 rows, subgroup `s` taking the 16 rows from `16 (s % 8)` and half the tokens.
// Each work-item decodes a row of its own, and DPAS multiplies 8 tokens' levels with the 16 rows', 32 columns at
// a time; the products and their scales add up in the order of the portable kernels', so the sums are theirs.
#define XE2_TILE(name, NAME, TOKENS)                                                                               \
    inline void xe2_tile_##name##_##TOKENS(__global const Block_##name* w, __global const uchar* x,               \
                                           __global const uint* x_rows, __global float* out, int rows, int cols,  \
                                           int first_row, int first_token, int count, int first_step,              \
                                           int last_step, int summed) {                                            \
        const int lane = lane_16(), sub = threadIdx_x / 16;                                                        \
        const int row = first_row + 16 * (sub % 8) + lane, first = sub / 8 * (TOKENS / 2);                         \
        const size_t row_bytes = int8_row_bytes(cols);                                                             \
        __global const Block_##name* blocks = w + (size_t)min(row, rows - 1) * (cols / NAME##_VALUES);            \
        float acc[TOKENS / 16][8];                                                                                 \
        _Pragma("unroll") for (int g = 0; g < TOKENS / 16; ++g) {                                                  \
            _Pragma("unroll") for (int t = 0; t < 8; ++t) {                                                        \
                acc[g][t] = 0.0f;                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        for (int step = first_step; step < last_step; ++step) {                                                    \
            int q[2][16];                                                                                          \
            float d[2][64 / NAME##_SCALE], m[2][64 / NAME##_SCALE];                                                \
            decode_##name(blocks, step * 128, q[0], d[0], m[0]);                                                   \
            decode_##name(blocks, step * 128 + 64, q[1], d[1], m[1]);                                              \
            _Pragma("unroll") for (int g = 0; g < TOKENS / 16; ++g) {                                              \
                /* Lane `t` holds token `t % 8`'s row; a token past the tile reads its last, never written. */     \
                const int token = first_token + min(first + 8 * g + lane % 8, count - 1);                          \
                const ulong at = (x_rows != 0 ? (ulong)x_rows[token] : (ulong)token) * row_bytes;                  \
                __global const float* x_scales = (__global const float*)(x + at + cols);                           \
                _Pragma("unroll") for (int c = 0; c < 4; ++c) {                                                    \
                    const int group = step * 4 + c;                                                                \
                    const float x_scale = x_scales[group];                                                         \
                    const float x_sum = SUMMED(NAME) ? x_scales[cols / 32 + group] : 0.0f;                         \
                    short levels[8];                                                                               \
                    _Pragma("unroll") for (int t = 0; t < 8; ++t) {                                                \
                        const ulong from = shuffle_16_ul(at, t) + step * 128 + 32 * c;                             \
                        levels[t] = ((__global const short*)(x + from))[lane];                                     \
                    }                                                                                              \
                    const short8 a = vload8(0, levels);                                                            \
                    const int* b = q[c / 2] + 8 * (c % 2);                                                         \
                    /* Lane `l` sums each token's levels under half `l % 2` of the 32, its minimum's 16. */        \
                    float totals[8];                                                                               \
                    if (ADDED(NAME)) {                                                                             \
                        const int4 ones = (int4)(0x01010101);                                                      \
                        const int8 under = lane % 2 == 0 ? (int8)(ones, (int4)(0)) : (int8)((int4)(0), ones);      \
                        int summed[8];                                                                             \
                        vstore8(dpas_i8(a, under, (int8)(0)), 0, summed);                                          \
                        _Pragma("unroll") for (int t = 0; t < 8; ++t) {                                            \
                            totals[t] = (float)summed[t];                                                          \
                        }                                                                                          \
                    }                                                                                              \
                    _Pragma("unroll") for (int h = 0; h < 32 / NAME##_SCALE; ++h) {                                \
                        /* A scale of 16 levels takes its half of the 32, the other half zero. */                  \
                        const int8 column = NAME##_SCALE == 32                                                     \
                            ? vload8(0, b)                                                                         \
                            : h == 0 ? (int8)(vload4(0, b), (int4)(0)) : (int8)((int4)(0), vload4(1, b));          \
                        int dot[8];                                                                                \
                        vstore8(dpas_i8(a, column, (int8)(0)), 0, dot);                                            \
                        const float d_w = d[c / 2][(c % 2) * (32 / NAME##_SCALE) + h];                             \
                        const float m_w = m[c / 2][(c % 2) * (32 / NAME##_SCALE) + h];                             \
                        _Pragma("unroll") for (int t = 0; t < 8; ++t) {                                            \
                            const float x_scale_t = shuffle_16_f(x_scale, t);                                      \
                            acc[g][t] = fma((float)dot[t] * x_scale_t, d_w, acc[g][t]);                            \
                            if (SUMMED(NAME)) {                                                                    \
                                acc[g][t] = fma(-shuffle_16_f(x_sum, t), m_w, acc[g][t]);                          \
                            } else if (ADDED(NAME)) {                                                              \
                                const float total = shuffle_16_f(totals[t], h);                                    \
                                acc[g][t] = fma(-(total * x_scale_t), m_w, acc[g][t]);                             \
                            }                                                                                      \
                        }                                                                                          \
                    }                                                                                              \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        _Pragma("unroll") for (int g = 0; g < TOKENS / 16; ++g) {                                                  \
            _Pragma("unroll") for (int t = 0; t < 8; ++t) {                                                        \
                const int r = first + 8 * g + t;                                                                   \
                if (r < count && row < rows) {                                                                     \
                    __global float* to = out + (size_t)(first_token + r) * rows + row;                             \
                    *to = summed < 0 ? acc[g][t] : (summed == 0 ? 0.0f : *to) + acc[g][t];                         \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
    }

#define INT8_PRODUCTS(name, NAME)                                                                                  \
    XE2_TILE(name, NAME, 32)                                                                                       \
    XE2_TILE(name, NAME, 128)                                                                                      \
    __kernel SUBGROUPS_16 void int8_##name(__global const Block_##name* w, __global const uchar* x,                \
                                           __global float* out, int rows, int cols, int tokens, int steps,         \
                                           int part, int sum, int group) {                                         \
        int token_tile;                                                                                            \
        const int first_row = block_tiles(group, &token_tile) * 128;                                               \
        const int first = token_tile * 128, step = (blockIdx_z + part) * steps;                                    \
        xe2_tile_##name##_128(w, x, 0, out + blockIdx_z * (size_t)tokens * rows, rows, cols, first_row, first,     \
                              min(128, tokens - first), step, min(step + steps, cols / 128), sum ? part : -1);     \
    }                                                                                                              \
    __kernel SUBGROUPS_16 void int8_##name##_32(__global const Block_##name* w, __global const uchar* x,           \
                                                __global float* out, int rows, int cols, int tokens, int steps,    \
                                                int part, int sum, int group) {                                    \
        int token_tile;                                                                                            \
        const int first_row = block_tiles(group, &token_tile) * 128;                                               \
        const int first = token_tile * 32, step = (blockIdx_z + part) * steps;                                     \
        xe2_tile_##name##_32(w, x, 0, out + blockIdx_z * (size_t)tokens * rows, rows, cols, first_row, first,      \
                             min(32, tokens - first), step, min(step + steps, cols / 128), sum ? part : -1);       \
    }                                                                                                              \
    __kernel SUBGROUPS_16 void int8_grouped_##name(__global const ulong* matrices, __global const int* tiles,      \
                                                   __global const uchar* x, __global const uint* x_rows,           \
                                                   __global float* out, int rows, int cols) {                      \
        __global const int* tile = tiles + 3 * blockIdx_y;                                                         \
        xe2_tile_##name##_32((__global const Block_##name*)matrices[tile[0]], x, x_rows, out, rows, cols,          \
                             blockIdx_x * 128, tile[1], tile[2], 0, cols / 128, -1);                               \
    }                                                                                                              \
    __kernel SUBGROUPS_16 void int8_grouped_##name##_128(__global const ulong* matrices, __global const int* tiles,\
                                                         __global const uchar* x, __global const uint* x_rows,     \
                                                         __global float* out, int rows, int cols) {                \
        __global const int* tile = tiles + 3 * blockIdx_y;                                                         \
        xe2_tile_##name##_128((__global const Block_##name*)matrices[tile[0]], x, x_rows, out, rows, cols,         \
                              blockIdx_x * 128, tile[1], tile[2], 0, cols / 128, -1);                              \
    }
#else
// The int8 kernels of several tokens in tiles. Each tile of the grouped kernels is three ints: the matrix of
// `matrices`, its first token and its count; token `i` reads int8 row `x_rows[i]` of `x`, or row `i` without a
// list. The others take a part of `steps` steps of 128 columns a block, part `blockIdx.z + part`, into their
// part of `out`, `tokens` outputs of the rows each; with `sum`, added to the parts before it there. Their blocks
// take the tiles that `block_tiles` gives for `group`.
#define INT8_PRODUCTS(name, NAME)                                                                                  \
    INT8_TILES(name, NAME)                                                                                         \
    KERNEL void int8_##name(__global const Block_##name* w, __global const uchar* x, __global float* out, int rows,\
                            int cols, int tokens, int steps, int part, int sum, int group) {                       \
        TILE_SHARED(NAME, 128)                                                                                     \
        int token_tile;                                                                                            \
        const int first_row = block_tiles(group, &token_tile) * 128;                                               \
        const int first = token_tile * 128, step = (blockIdx_z + part) * steps;                                    \
        int8_tile_##name(w, x, 0, out + blockIdx_z * (size_t)tokens * rows, rows, cols, first_row, first,          \
                         min(128, tokens - first), step, min(step + steps, cols / 128), sum ? part : -1, 128,      \
                         TILE_LOCALS);                                                                             \
    }                                                                                                              \
    KERNEL void int8_##name##_32(__global const Block_##name* w, __global const uchar* x, __global float* out,     \
                                 int rows, int cols, int tokens, int steps, int part, int sum, int group) {        \
        TILE_SHARED(NAME, 32)                                                                                      \
        int token_tile;                                                                                            \
        const int first_row = block_tiles(group, &token_tile) * 128;                                               \
        const int first = token_tile * 32, step = (blockIdx_z + part) * steps;                                     \
        int8_tile_##name(w, x, 0, out + blockIdx_z * (size_t)tokens * rows, rows, cols, first_row, first,          \
                         min(32, tokens - first), step, min(step + steps, cols / 128), sum ? part : -1, 32,        \
                         TILE_LOCALS);                                                                             \
    }                                                                                                              \
    KERNEL void int8_grouped_##name(__global const ulong* matrices, __global const int* tiles,                     \
                                    __global const uchar* x, __global const uint* x_rows, __global float* out,     \
                                    int rows, int cols) {                                                          \
        TILE_SHARED(NAME, 32)                                                                                      \
        __global const int* tile = tiles + 3 * blockIdx_y;                                                         \
        int8_tile_##name((__global const Block_##name*)matrices[tile[0]], x, x_rows, out, rows, cols,              \
                         blockIdx_x * 128, tile[1], tile[2], 0, cols / 128, -1, 32, TILE_LOCALS);                  \
    }                                                                                                              \
    KERNEL void int8_grouped_##name##_128(__global const ulong* matrices, __global const int* tiles,               \
                                          __global const uchar* x, __global const uint* x_rows,                    \
                                          __global float* out, int rows, int cols) {                               \
        TILE_SHARED(NAME, 128)                                                                                     \
        __global const int* tile = tiles + 3 * blockIdx_y;                                                         \
        int8_tile_##name((__global const Block_##name*)matrices[tile[0]], x, x_rows, out, rows, cols,              \
                         blockIdx_x * 128, tile[1], tile[2], 0, cols / 128, -1, 128, TILE_LOCALS);                 \
    }

#endif

#define ALL_INT8(name, NAME)                                                                                       \
    SINGLE_PRODUCTS(name, NAME)                                                                                    \
    FEW_PRODUCTS(name, NAME)                                                                                       \
    INT8_PRODUCTS(name, NAME)

ALL_INT8(iq2_xxs, IQ2_XXS)
ALL_INT8(iq2_xs, IQ2_XS)
ALL_INT8(iq1_m, IQ1_M)
ALL_INT8(q2_k, Q2_K)
ALL_INT8(q3_k, Q3_K)
ALL_INT8(q4_k, Q4_K)
ALL_INT8(q5_k, Q5_K)
ALL_INT8(q6_k, Q6_K)
ALL_INT8(q8_0, Q8_0)
ALL_INT8(q8_f32, Q8_F32)
ALL_INT8(t4_k, T4_K)
ALL_INT8(t5_k, T5_K)
ALL_INT8(mxfp4, MXFP4)
ALL_INT8(nvfp4, NVFP4)
ALL_INT8(iq3_xxs, IQ3_XXS)
ALL_INT8(iq1_s, IQ1_S)
ALL_INT8(iq3_s, IQ3_S)
ALL_INT8(iq2_s, IQ2_S)
ALL_INT8(iq4_nl, IQ4_NL)
ALL_INT8(iq4_xs, IQ4_XS)
ALL_INT8(q4_0, Q4_0)
ALL_INT8(q4_1, Q4_1)
ALL_INT8(q5_0, Q5_0)
ALL_INT8(q5_1, Q5_1)
ALL_INT8(q2_0, Q2_0)
ALL_INT8(s8_k, S8_K)
ALL_INT8(s6_k, S6_K)
ALL_INT8(s3_k, S3_K)
ALL_INT8(s2_e8p, S2_E8P)

// Each place's matrix, its address with its type's place in the crate's `MIXED` in the low two bits, 0 for other types;
// and the tokens' int8 rows, rotated and plain.
typedef struct {
    ulong table, rotated, plain;
} MixedPicks;

// The products of the `naming` picks `same` with their matrix of the type `name`.
#define MIXED_TYPE(name, x)                                                                                        \
    shared_products_##name((__global const Block_##name*)(matrix & ~(ulong)3), same, naming,                       \
                           (__global const uchar*)x, to, rows, cols, x_stride, per_row, lanes);

// As the packed picked kernels, with the decoder of the type of the block's matrix; `ONE` for a single token.
// TODO: hand `PACKED_PRODUCT` the grid in local memory: 0.80 ms a pass less for 4 tokens on an A40, 0.68 on a 2080 Ti.
#define PICKED_MIXED(tokens, ONE)                                                                                  \
    KERNEL_OF(128)                                                                                                 \
    void int8_picked_mixed_##tokens(MixedPicks from, __global const uint* picks, __global float* out, int rows,    \
                                    int cols, int x_stride, int per_row, int count, int span, int lanes) {         \
        const int m = blockIdx_y, pick = m % count;                                                                \
        const ulong matrix = ((__global const ulong*)from.table)[m / count * span + picks[pick]];                  \
        const int type = (int)(matrix & 3);                                                                        \
        int same[FEW_TOKENS] = {pick};                                                                             \
        const int naming = ONE ? 1 : same_picks(picks, count, pick, same);                                         \
        __global float* to = out + (size_t)(m - pick) * rows;                                                      \
        if (matrix == 0) {                                                                                         \
            return;                                                                                                \
        }                                                                                                          \
        if (type == 0) {                                                                                           \
            MIXED_TYPE(s2_e8p, from.rotated)                                                                       \
        } else if (type == 1) {                                                                                    \
            MIXED_TYPE(s3_k, from.rotated)                                                                         \
        } else {                                                                                                   \
            MIXED_TYPE(mxfp4, from.plain)                                                                          \
        }                                                                                                          \
    }

PICKED_MIXED(1, true)
PICKED_MIXED(8, false)
