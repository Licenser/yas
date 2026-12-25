// Products of tokens in f32 with a matrix of levels, in tiles that add up in the order of the kernel of any tokens and
// so give its bits: a warp there gives each of its 32 lanes every 32nd run of 8 columns and joins the lanes' sums in pairs.

#pragma once

#include "matrix.cuh"

// TODO: let matrix_q8_0, matrix_mxfp4 and matrix_iq4_nl decode by these runs, as SMALL_BLOCKS does.
__device__ __forceinline__ void q8_0_run(const BlockQ8_0& block, int v, float (&run)[8]) {
    uint8_t levels[8];
    eight_bytes(reinterpret_cast<const uint8_t*>(block.qs) + v, levels);
    const float d = __half2float(block.d);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * static_cast<int8_t>(levels[k]);
    }
}

__device__ __forceinline__ void mxfp4_run(const BlockMXFP4& block, int v, float (&run)[8]) {
    const float d = e8m0_half(block.e);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * mxfp4_level((block.qs[v % 16 + k] >> (v < 16 ? 0 : 4)) & 0xF);
    }
}

__device__ __forceinline__ void iq4_nl_run(const BlockIQ4_NL& block, int v, float (&run)[8]) {
    uint8_t codes[8];
    eight_bytes(block.qs + v % 16, codes);
    const float d = __half2float(block.d);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        run[k] = d * iq4_nl_level((codes[k] >> (v < 16 ? 0 : 4)) & 0xF);
    }
}

// Threads of a block, and the tokens and rows whose products each makes.
constexpr int IN_ORDER_THREADS = 256, OWN_TOKENS = 4, OWN_ROWS = 2;

// Lanes of the summed warp whose runs a stage adds up, the columns of those runs, and the floats between rows of them in
// shared memory, whose padding spreads the loads' banks.
constexpr int STAGE_LANES = 4, STAGE_COLS = 8 * STAGE_LANES, STAGE_STRIDE = STAGE_COLS + 4;

// The first column of the run of a stage's lane `run`, for the stage whose lane 0 has its run at `from`: the lanes whose
// sums join first are 16 apart, then 8.
__device__ __forceinline__ int stage_column(int from, int run) { return from + ((run & 1) << 7 | (run & 2) << 5); }

// Writes the products of a tile of `TILE_TOKENS` tokens with rows of blocks of `VALUES` values; `decode(block, v, run)`
// decodes the eight values of a block from its value `v` on.
template <int TILE_TOKENS, int VALUES, typename Block, typename Decode>
__device__ __forceinline__ void in_order_products(Decode decode, const Block* w, const float* x, float* out, int rows,
                                                  int cols, int tokens) {
    // A warp takes 16 tokens by 16 rows.
    constexpr int TOKEN_WARPS = TILE_TOKENS / (4 * OWN_TOKENS), ROW_WARPS = IN_ORDER_THREADS / 32 / TOKEN_WARPS,
                  TILE_ROWS = ROW_WARPS * 8 * OWN_ROWS;
    __shared__ __align__(16) float xs[TILE_TOKENS * STAGE_STRIDE], ws[TILE_ROWS * STAGE_STRIDE];
    const int first_row = blockIdx.x * TILE_ROWS, first_token = blockIdx.y * TILE_TOKENS;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int own_token = warp % TOKEN_WARPS * 4 * OWN_TOKENS + lane % 4;
    const int own_row = warp / TOKEN_WARPS * 8 * OWN_ROWS + lane / 4;
    // Sums of 4, 8 and 16 lanes that wait for as many more.
    float waiting[3][OWN_ROWS][OWN_TOKENS];
#pragma unroll
    for (int stage = 0; stage < 32 / STAGE_LANES; ++stage) {
        // Lane 0 of the stage: its bits reversed count the stages, so sums join as soon as both are there.
        const int first = (stage & 1) << 2 | (stage & 2) | stage >> 2;
        float sums[STAGE_LANES][OWN_ROWS][OWN_TOKENS] = {};
        for (int from = 8 * first; from < cols; from += 256) {
#pragma unroll
            for (int at = tid; at < TILE_TOKENS * 2 * STAGE_LANES; at += IN_ORDER_THREADS) {
                const int t = at / (2 * STAGE_LANES), quad = at % (2 * STAGE_LANES);
                const int col = stage_column(from, quad / 2) + quad % 2 * 4;
                if (first_token + t < tokens && col < cols) {
                    *reinterpret_cast<float4*>(xs + t * STAGE_STRIDE + 4 * quad) =
                        *reinterpret_cast<const float4*>(x + static_cast<size_t>(first_token + t) * cols + col);
                }
            }
#pragma unroll
            for (int at = tid; at < TILE_ROWS * STAGE_LANES; at += IN_ORDER_THREADS) {
                const int r = at / STAGE_LANES, run = at % STAGE_LANES, col = stage_column(from, run);
                if (first_row + r < rows && col < cols) {
                    float v[8];
                    decode(w[static_cast<size_t>(first_row + r) * (cols / VALUES) + col / VALUES], col % VALUES, v);
                    float4* to = reinterpret_cast<float4*>(ws + r * STAGE_STRIDE + 8 * run);
                    to[0] = make_float4(v[0], v[1], v[2], v[3]);
                    to[1] = make_float4(v[4], v[5], v[6], v[7]);
                }
            }
            __syncthreads();
#pragma unroll
            for (int half = 0; half < 2 * STAGE_LANES; ++half) {
                if (stage_column(from, half / 2) >= cols) {
                    continue;
                }
                float4 in[OWN_TOKENS];
#pragma unroll
                for (int t = 0; t < OWN_TOKENS; ++t) {
                    in[t] = *reinterpret_cast<const float4*>(xs + (own_token + 4 * t) * STAGE_STRIDE + 4 * half);
                }
#pragma unroll
                for (int r = 0; r < OWN_ROWS; ++r) {
                    const float4 v = *reinterpret_cast<const float4*>(ws + (own_row + 8 * r) * STAGE_STRIDE + 4 * half);
#pragma unroll
                    for (int t = 0; t < OWN_TOKENS; ++t) {
                        float& sum = sums[half / 2][r][t];
                        sum = fmaf(v.x, in[t].x, sum);
                        sum = fmaf(v.y, in[t].y, sum);
                        sum = fmaf(v.z, in[t].z, sum);
                        sum = fmaf(v.w, in[t].w, sum);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < OWN_ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < OWN_TOKENS; ++t) {
                float sum = (sums[0][r][t] + sums[1][r][t]) + (sums[2][r][t] + sums[3][r][t]);
                int joined = 0;
                for (; stage >> joined & 1; ++joined) {
                    sum += waiting[joined][r][t];
                }
                if (joined < 3) {
                    waiting[joined][r][t] = sum;
                    continue;
                }
                const int row = first_row + own_row + 8 * r, token = first_token + own_token + 4 * t;
                if (row < rows && token < tokens) {
                    out[static_cast<size_t>(token) * rows + row] = sum;
                }
            }
        }
    }
}

// The products in order of `name`'s blocks of `VALUES` values, in tiles of 16 tokens and of 32.
#define IN_ORDER(name, Block, VALUES)                                                                                \
    extern "C" __global__ void __launch_bounds__(IN_ORDER_THREADS)                                                   \
        in_order_##name##_16(const Block* w, const float* x, float* out, int rows, int cols, int tokens) {           \
        in_order_products<16, VALUES>([](const Block& block, int v, float(&run)[8]) { name##_run(block, v, run); },  \
                                      w, x, out, rows, cols, tokens);                                                \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(IN_ORDER_THREADS)                                                   \
        in_order_##name##_32(const Block* w, const float* x, float* out, int rows, int cols, int tokens) {           \
        in_order_products<32, VALUES>([](const Block& block, int v, float(&run)[8]) { name##_run(block, v, run); },  \
                                      w, x, out, rows, cols, tokens);                                                \
    }

IN_ORDER(q8_0, BlockQ8_0, 32)
IN_ORDER(mxfp4, BlockMXFP4, 32)
IN_ORDER(iq4_nl, BlockIQ4_NL, 32)
IN_ORDER(q4_0, BlockQ4_0, 32)
IN_ORDER(q4_1, BlockQ4_1, 32)
IN_ORDER(q5_0, BlockQ5_0, 32)
IN_ORDER(q5_1, BlockQ5_1, 32)
IN_ORDER(q2_0, BlockQ2_0, 64)
