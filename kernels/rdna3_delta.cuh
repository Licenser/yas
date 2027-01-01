// The gated delta net's chunks by WMMA, one engine for `delta_chunks`, `delta_walk` and `delta_helped`.

#pragma once

#include "delta.cuh"
#include "rdna3_tiles.cuh"

// The matrix and what is made of it lie in tiles of 16 rows by the wave's 16 columns: a lane has rows 8p to 8p + 7 of
// column `lane % 16`, for its half p of the wave, which is half of its operand B in the next product.

// The largest magnitude of `tiles`, over the wave.
template <int N>
HIP_DEVICE float largest_of(const Floats8 (&tiles)[N]) {
    float most = 0.0f;
#pragma unroll
    for (int n = 0; n < N; ++n) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            most = fmaxf(most, fabsf(tiles[n][e]));
        }
    }
    return warp_max(most);
}

// A tile times `up` as operand B: its values in f16.
HIP_DEVICE Halves16 as_columns(const Floats8& tile, float up) {
    return joined_halves((Words4)__builtin_convertvector(tile * up, Halves8));
}

// The same split: the high parts in f16, and the f16 of what they leave.
HIP_DEVICE void split_columns(const Floats8& tile, float up, Halves16& hi, Halves16& lo) {
    const Halves8 high = __builtin_convertvector(tile * up, Halves8);
    hi = joined_halves((Words4)high);
    lo = joined_halves((Words4)__builtin_convertvector(tile * up - __builtin_convertvector(high, Floats8), Halves8));
}

// Operand A of row `row` of an image in shared memory, rows of STRIDE bytes, from column 16 * kk on; and of its column
// `column`, from row 16 * ks on.
template <int STRIDE>
HIP_DEVICE Halves16 image_row(const unsigned char* image, int row, int kk) {
    const unsigned char* from = image + row * STRIDE + 32 * kk;
    return staged_halves(from, from + 16);
}
// TODO: time the key images placed by column too, in the place of 16 loads an operand.
template <int STRIDE>
HIP_DEVICE Halves16 image_column(const unsigned char* image, int column, int ks) {
    Halves16 values;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = load_staged<_Float16>(image + (16 * ks + i) * STRIDE + 2 * column);
    }
    return values;
}

// A sequence's tokens in chunks: a wave holds 16 of a value head's columns, a block COLUMNS of them. Where a block has
// all, its waves add up a token's squares in shared memory; else each head's blocks run at once and post them to each
// other, and the waves past those with columns stage the inputs. History and matrix are those of `delta_scan`.
template <WholeRows Arch, int D, int V, int U, int K, Gate GATE, int COLUMNS, int THREADS>
HIP_DEVICE void delta_by_waves(const float* queries, const float* keys_in, const float* values_in,
                               const float* output_gates, const float* conv, const float* norm, const __half* keys,
                               const __half* mats, const float4* scalars, const float2* ends, float* history,
                               float* state, Written y, int key_heads, int value_heads, int tokens, size_t query_width,
                               size_t key_width, size_t value_width, size_t gate_width, float eps, Posted* sums) {
    constexpr int C = CHUNK<U>, L = STEPS<U>, HALF = C / 2, WAVES = COLUMNS / 16, TILES = D / 16;
    constexpr int ALL = CHANNELS<D, V, U>, KEYED = (1 + U) * D;
    constexpr int KEYS = IMAGE_ROWS<U> * KEY_ROW<D>, MATS = IMAGE_ROWS<U> * MAT_ROW<U>, STAGE = STAGE_BYTES<D, U>;
    constexpr bool POSTED = COLUMNS < V, HELPED = THREADS / 32 > WAVES;
    constexpr int STAGING = HELPED ? THREADS - 32 * WAVES : THREADS;
    static_assert(C % 16 == 0 && HALF >= K - 1 && V % COLUMNS == 0 && CHUNK_STAGES<Arch> == 1);
    static_assert(POSTED || !HELPED, "waves that stage take no part in the barrier of the sums");
    // The keys wait in registers where waves of their own stage them: beside the matrix they would spill.
    constexpr bool HOLDS_KEYS = HELPED;
    extern __shared__ __align__(16) unsigned char room[];
    const int tid = threadIdx.x, warp = uniform(tid / 32), lane = tid % 32, half = lane / 16;
    const int head = blockIdx.x / (V / COLUMNS), key = head % key_heads, first = blockIdx.x % (V / COLUMNS) * COLUMNS;
    const int chunks = (tokens + C - 1) / C;
    ChunkInputs<Arch, D, U, STAGING, HOLDS_KEYS> inputs{
        keys, mats, scalars, ends, key_heads, value_heads, head, HELPED ? tid - 32 * WAVES : tid, room};
    if (HELPED && warp >= WAVES) {
        inputs.hold(0);
        inputs.place(0);
        for (int c = 0; c < chunks; ++c) {
            __syncthreads();
            if (c + 1 < chunks) {
                inputs.hold(c + 1);
                __syncthreads();
                inputs.place(c + 1);
            }
        }
    } else {
        const int column0 = first + 16 * warp, column = column0 + lane % 16, row_at = 8 * half;
        // The row or the column of an image that the lane gives of each 16.
        const int given = run_given(lane);
        float* const values = reinterpret_cast<float*>(room + STAGE) + warp * L * 16;
        float* const partials = reinterpret_cast<float*>(room + STAGE + COLUMNS * L * 4);
        ChunkValues<Arch, V, U, 4> rows{values_in, value_width, value_heads, head, tokens, column0, lane, values};

        float* const matrix = state + static_cast<size_t>(head) * D * V;
        Floats8 m[TILES];
#pragma unroll
        for (int n = 0; n < TILES; ++n) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                m[n][e] = matrix[matrix_at<D, V, U>(16 * n + row_at + e, column)];
            }
        }
        // The lane convolves its value column of every update over the chunk's tokens HALF * half on.
        float w[U][K], window[U][K - 1];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const size_t channel = static_cast<size_t>(KEYED) * key_heads + (u * value_heads + head) * V + column;
#pragma unroll
            for (int i = 0; i < K; ++i) {
                w[u][i] = conv[channel * K + i];
            }
#pragma unroll
            for (int i = 0; i < K - 1; ++i) {
                window[u][i] = history[(static_cast<size_t>(head) * (K - 1) + i) * ALL + KEYED + u * V + column];
            }
        }
        const float scale = norm[(GATE == Gate::FIRST ? head * V : 0) + column];
        uint32_t before = 0;
        if constexpr (POSTED) {
            before = last_posted<V, U>(sums, head, value_heads, first);
        }
        rows.hold(0);
        if (!HELPED) {
            inputs.hold(0);
            inputs.place(0);
        }
        rows.place();

        // TODO: keep the matrix in registers over a chunk: the compiler moves its 64 floats a lane to memory and back.
        for (int c = 0; c < chunks; ++c) {
            const int t0 = c * C, n = min(C, tokens - t0);
            const uint32_t number = before + 1 + c;
            const unsigned char* const image = room;
            const unsigned char* const mat = room + KEYS;
            const float4* const step_scalars = reinterpret_cast<const float4*>(mat + MATS);
            __syncthreads();
            const float2 own = *reinterpret_cast<const float2*>(step_scalars + L);
            const bool next = c + 1 < chunks;
            if (next) {
                if (!HELPED) {
                    inputs.hold(c + 1);
                }
                rows.hold(anew(c + 1));
            }
            // The output gates of the lane's outputs, read at the chunk's end.
            Floats8 z[C / 16];
#pragma unroll
            for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    // The token is a new value, as the loop else keeps an address for each of these through all it does.
                    const int t = 16 * nt + row_at + e, token = anew(t0 + 16 * nt + row_at) + e;
                    z[nt][e] = t < n ? output_gates[token * gate_width + head * V + column] : 0.0f;
                }
            }

            // The values convolved in place, then read by the rows of the tiles.
            {
                float x[U][HALF], earlier[U][K - 1];
#pragma unroll
                for (int u = 0; u < U; ++u) {
#pragma unroll
                    for (int i = 0; i < HALF; ++i) {
                        x[u][i] = values[((HALF * half + i) * U + u) * 16 + lane % 16];
                    }
#pragma unroll
                    for (int i = 0; i < K - 1; ++i) {
                        const float last = x[u][HALF - (K - 1) + i];
                        const float other = __shfl_xor_sync(0xffffffffu, last, 16);
                        earlier[u][i] = half == 0 ? window[u][i] : other;
                        window[u][i] = half == 0 ? other : last;
                    }
                }
                __syncwarp();
#pragma unroll
                for (int u = 0; u < U; ++u) {
#pragma unroll
                    for (int i = 0; i < HALF; ++i) {
                        float sum = w[u][K - 1] * x[u][i];
#pragma unroll
                        for (int j = 0; j < K - 1; ++j) {
                            sum = fmaf(w[u][j], i + j >= K - 1 ? x[u][i + j - (K - 1)] : earlier[u][i + j], sum);
                        }
                        values[((HALF * half + i) * U + u) * 16 + lane % 16] = __fdividef(sum, 1.0f + __expf(-sum));
                    }
                }
            }
            __syncwarp();
            Floats8 v[L / 16];
#pragma unroll
            for (int nt = 0; nt < L / 16; ++nt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    v[nt][e] = values[(16 * nt + row_at + e) * 16 + lane % 16];
                }
            }
            __syncwarp();
            if (next) {
                rows.place();
            }

            // X and the queries' read of M0, from the matrix times 2^es and the images times IMAGE_SCALE.
            const int es = scale_for(largest_of(m));
            Floats8 x[L / 16] = {}, qs[C / 16] = {};
#pragma unroll
            for (int kk = 0; kk < TILES; ++kk) {
                Halves16 hi, lo;
                split_columns(m[kk], two_to(es), hi, lo);
#pragma unroll
                for (int nt = 0; nt < L / 16; ++nt) {
                    const Halves16 khi = image_row<KEY_ROW<D>>(image, 16 * nt + given, kk);
                    const Halves16 klo = image_row<KEY_ROW<D>>(image, L + 16 * nt + given, kk);
                    x[nt] = wmma(khi, hi, x[nt]);
                    x[nt] = wmma(klo, hi, x[nt]);
                    x[nt] = wmma(khi, lo, x[nt]);
                    settle(x[nt]);
                    if (nt < C / 16) {
                        qs[nt] = wmma(image_row<KEY_ROW<D>>(image, 2 * L + 16 * nt + given, kk), hi, qs[nt]);
                    }
                }
            }

            // Y, in place of X.
            const float down = two_to(-es) / IMAGE_SCALE;
#pragma unroll
            for (int nt = 0; nt < L / 16; ++nt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float4 step = step_scalars[16 * nt + row_at + e];
                    x[nt][e] = step.x * (v[nt][e] - step.y * x[nt][e] * down);
                }
            }

            // D = Tm Y: Tm is zero above its diagonal, so 16 steps take no Y past their last.
            const int ey = scale_for(largest_of(x));
            Floats8 d[L / 16] = {};
#pragma unroll
            for (int ks = 0; ks < L / 16; ++ks) {
                Halves16 hi, lo;
                split_columns(x[ks], two_to(ey), hi, lo);
#pragma unroll
                for (int nt = ks; nt < L / 16; ++nt) {
                    const Halves16 thi = image_row<MAT_ROW<U>>(mat, 16 * nt + given, ks);
                    d[nt] = wmma(thi, hi, d[nt]);
                    d[nt] = wmma(image_row<MAT_ROW<U>>(mat, L + 16 * nt + given, ks), hi, d[nt]);
                    d[nt] = wmma(thi, lo, d[nt]);
                    settle(d[nt]);
                }
            }
            const float d_down = two_to(-ey) * own.x;
#pragma unroll
            for (int nt = 0; nt < L / 16; ++nt) {
                d[nt] *= d_down;
            }
            const float d_most = largest_of(d);
            const int ed = scale_for(d_most);

            // The outputs: the queries' read of M0, and P D on one pass; 16 tokens read the steps up to the last of
            // their own.
            {
                Floats8 pd[C / 16] = {};
#pragma unroll
                for (int ks = 0; ks < L / 16; ++ks) {
                    const Halves16 hi = as_columns(d[ks], two_to(ed));
#pragma unroll
                    for (int nt = ks / U; nt < C / 16; ++nt) {
                        pd[nt] = wmma(image_row<MAT_ROW<U>>(mat, 2 * L + 16 * nt + given, ks), hi, pd[nt]);
                    }
                }
                const float pd_down = two_to(-ed) / IMAGE_SCALE;
#pragma unroll
                for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float decay = step_scalars[(16 * nt + row_at + e) * U].y;
                        qs[nt][e] = decay * qs[nt][e] * down + pd[nt][e] * pd_down;
                        if (GATE == Gate::FIRST) {
                            qs[nt][e] *= __fdividef(z[nt][e], 1.0f + __expf(-z[nt][e]));
                        }
                    }
                }
            }

            // Each token's squares summed over the wave's columns, for the others of its head.
            Posted* posts = nullptr;
            if constexpr (POSTED) {
                posts = posts_of<V, U>(sums, number, head, value_heads);
            }
#pragma unroll
            for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = 16 * nt + row_at + e;
                    const float squares = lanes_sum<8, 1>(qs[nt][e] * qs[nt][e]);
                    if (lane % 16 != 0) {
                        continue;
                    }
                    if constexpr (POSTED) {
                        post(posts + t * (V / 16) + column0 / 16, {squares, number});
                    } else {
                        partials[t * WAVES + warp] = squares;
                    }
                }
            }

            // M = e^G_L M0 + K^T (e^(G_L - G) D), the matrix times 2^(ed + 8) while the product adds to it.
            const bool adds = d_most > 0.0f;
            const float lift = adds ? own.y * (two_to(ed) * IMAGE_SCALE) : own.y;
#pragma unroll
            for (int kk = 0; kk < TILES; ++kk) {
                m[kk] *= lift;
            }
            if (adds) {
#pragma unroll
                for (int ks = 0; ks < L / 16; ++ks) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        d[ks][e] *= step_scalars[16 * ks + row_at + e].z;
                    }
                    Halves16 hi, lo;
                    split_columns(d[ks], two_to(ed), hi, lo);
#pragma unroll
                    for (int kk = 0; kk < TILES; ++kk) {
                        const Halves16 khi = image_column<KEY_ROW<D>>(image, 16 * kk + given, ks);
                        m[kk] = wmma(khi, hi, m[kk]);
                        m[kk] = wmma(image_column<KEY_ROW<D>>(image + L * KEY_ROW<D>, 16 * kk + given, ks), hi, m[kk]);
                        m[kk] = wmma(khi, lo, m[kk]);
                        settle(m[kk]);
                    }
                }
                const float drop = two_to(-ed) / IMAGE_SCALE;
#pragma unroll
                for (int kk = 0; kk < TILES; ++kk) {
                    m[kk] *= drop;
                }
            }

            // Every wave is done with the stage, and with its part of the squares.
            if (!POSTED || next) {
                __syncthreads();
            }
            if (!HELPED && next) {
                inputs.place(c + 1);
            }
            // Each token's output normed over the head's columns.
#pragma unroll
            for (int nt = 0; nt < C / 16; ++nt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = anew(16 * nt + row_at) + e;
                    float all;
                    if constexpr (POSTED) {
                        all = posted<V>(posts + t * (V / 16), number);
                    } else {
                        all = sum_of<WAVES>(partials + t * WAVES);
                    }
                    if (t < n) {
                        const float normed = qs[nt][e] * rsqrtf(all / V + eps) * scale;
                        y.put((anew(t0 + t) * static_cast<size_t>(value_heads) + head) * V + column,
                              GATE == Gate::LAST ? normed * sigmoid_of(z[nt][e]) : normed);
                    }
                }
            }
        }
        const int first_row = anew(row_at), own_column = anew(column);
#pragma unroll
        for (int n = 0; n < TILES; ++n) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                matrix[matrix_at<D, V, U>(16 * n + first_row + e, own_column)] = m[n][e];
            }
        }
    }
    // The history: the last K - 1 rows' value channels of the block's columns, and by the head's first block the queries'
    // and keys'.
    for (int i = tid; i < (K - 1) * ALL; i += THREADS) {
        const int tap = i / ALL, at = i % ALL;
        const size_t last = tokens - (K - 1) + tap;
        float* const held = history + (static_cast<size_t>(head) * (K - 1) + tap) * ALL + at;
        if (at < KEYED) {
            if (first == 0) {
                *held = at < D ? queries[last * query_width + key * D + at]
                               : keys_in[last * key_width + ((at / D - 1) * key_heads + key) * D + at % D];
            }
        } else if ((at - KEYED) % V / COLUMNS * COLUMNS == first) {
            *held = values_in[last * value_width + ((at - KEYED) / V * value_heads + head) * V + (at - KEYED) % V];
        }
    }
}

template <WholeRows Arch, int D, int V, int U, int K, Gate GATE>
__device__ __forceinline__ void delta_chunks(const float* __restrict__ queries, const float* __restrict__ keys_in,
                                             const float* __restrict__ values_in,
                                             const float* __restrict__ output_gates, const float* __restrict__ conv,
                                             const float* __restrict__ norm, const __half* __restrict__ keys,
                                             const __half* __restrict__ mats, const float4* __restrict__ scalars,
                                             const float2* __restrict__ ends, float* __restrict__ history,
                                             float* __restrict__ state, Written y, int key_heads,
                                             int value_heads, int tokens, size_t query_width, size_t key_width,
                                             size_t value_width, size_t gate_width, float eps) {
    delta_by_waves<Arch, D, V, U, K, GATE, V, 2 * V>(queries, keys_in, values_in, output_gates, conv, norm, keys, mats,
                                                     scalars, ends, history, state, y, key_heads, value_heads, tokens,
                                                     query_width, key_width, value_width, gate_width, eps, nullptr);
}

// The blocks of the walks have the threads that the host launches: four waves with columns, or two, and the rest stage.
// TODO: time blocks of fewer waves that stage, once the host asks an architecture for a walk's threads.
template <WholeRows Arch, int D, int V, int U, int K, int COLUMNS>
__device__ __forceinline__ void delta_walk(const float* __restrict__ queries, const float* __restrict__ keys_in,
                                           const float* __restrict__ values_in,
                                           const float* __restrict__ output_gates, const float* __restrict__ conv,
                                           const float* __restrict__ norm, const __half* __restrict__ keys,
                                           const __half* __restrict__ mats, const float4* __restrict__ scalars,
                                           const float2* __restrict__ ends, float* __restrict__ history,
                                           float* __restrict__ state, Written y, int key_heads, int value_heads,
                                           int tokens, size_t query_width, size_t key_width, size_t value_width,
                                           size_t gate_width, float eps, Posted* sums) {
    delta_by_waves<Arch, D, V, U, K, Gate::LAST, COLUMNS, 4 * COLUMNS>(
        queries, keys_in, values_in, output_gates, conv, norm, keys, mats, scalars, ends, history, state, y, key_heads,
        value_heads, tokens, query_width, key_width, value_width, gate_width, eps, sums);
}

template <WholeRows Arch, int D, int V, int U, int K, int COLUMNS>
__device__ __forceinline__ void delta_helped(
    const float* __restrict__ queries, const float* __restrict__ keys_in, const float* __restrict__ values_in,
    const float* __restrict__ output_gates, const float* __restrict__ conv, const float* __restrict__ norm,
    const __half* __restrict__ keys, const __half* __restrict__ mats, const float4* __restrict__ scalars,
    const float2* __restrict__ ends, float* __restrict__ history, float* __restrict__ state, Written y, int key_heads,
    int value_heads, int tokens, size_t query_width, size_t key_width, size_t value_width, size_t gate_width, float eps,
    Posted* sums) {
    delta_by_waves<Arch, D, V, U, K, Gate::FIRST, COLUMNS, 8 * COLUMNS>(
        queries, keys_in, values_in, output_gates, conv, norm, keys, mats, scalars, ends, history, state, y, key_heads,
        value_heads, tokens, query_width, key_width, value_width, gate_width, eps, sums);
}
