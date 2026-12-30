// The matrix kernels for Blackwell: those of every architecture, and those on its tensor cores.

#include "../blackwell.cuh"
#include "../bulk_rows.cuh"
#include "../in_order.cuh"
#include "../experts_few.cuh"
#include "../matrix.cuh"
#include "../picked_mixed.cuh"
#include "../quads.cuh"
#include "../spread.cuh"
#include "../spread_halves.cuh"
#include "../spread_picked.cuh"

// Q5_K's tiles of 32 tokens of many matrices take ordinary loads: 13 to 38% sooner on an A40.
// TODO: time these ordinary loads on a Blackwell card.
template <>
struct ManyLevels<Blackwell, Q5KLevels> {
    using Type = std::conditional_t<SIZED<1, 0> != 0, Q5KPlainLevels, Q5KLevels>;
};
// The levels that its matrices are decoded to f16 by.
using DecodedQ5K = std::conditional_t<SIZED<0, 1> != 0, Q5KPlainLevels, Q5KLevels>;

INT8_PRODUCTS(Blackwell, iq2_xxs, Iq2XxsLevels)
INT8_PRODUCTS(Blackwell, iq2_xs, Iq2XsLevels)
INT8_PRODUCTS(Blackwell, iq1_m, Iq1MLevels)
INT8_PRODUCTS(Blackwell, q2_k, Q2KLevels)
INT8_PRODUCTS(Blackwell, q3_k, Q3KLevels)
INT8_PRODUCTS(Blackwell, q4_k, Q4KLevels)
INT8_PRODUCTS(Blackwell, q5_k, Q5KLevels)
INT8_PRODUCTS(Blackwell, q6_k, Q6KLevels)
INT8_PRODUCTS(Blackwell, q8_0, Q8_0Levels)
INT8_PRODUCTS(Blackwell, q8_f32, Q8F32Levels)
INT8_PRODUCTS(Blackwell, t4_k, T4KAheadLevels)
INT8_PRODUCTS(Blackwell, t5_k, T5KLevels)
INT8_PRODUCTS(Blackwell, mxfp4, Mxfp4Levels)
INT8_PRODUCTS(Blackwell, nvfp4, Nvfp4Levels)
INT8_PRODUCTS(Blackwell, iq3_xxs, Iq3XxsLevels)
INT8_PRODUCTS(Blackwell, iq1_s, Iq1SLevels)
INT8_PRODUCTS(Blackwell, iq3_s, Iq3SLevels)
INT8_PRODUCTS(Blackwell, iq2_s, Iq2SLevels)
INT8_PRODUCTS(Blackwell, iq4_nl, Iq4NlLevels)
INT8_PRODUCTS(Blackwell, iq4_xs, Iq4XsLevels)
INT8_PRODUCTS(Blackwell, q4_0, Q4_0Levels)
INT8_PRODUCTS(Blackwell, q4_1, Q4_1Levels)
INT8_PRODUCTS(Blackwell, q5_0, Q5_0Levels)
INT8_PRODUCTS(Blackwell, q5_1, Q5_1Levels)
INT8_PRODUCTS(Blackwell, q2_0, Q2_0Levels)
INT8_PRODUCTS(Blackwell, s8_k, S8KLevels)
INT8_PRODUCTS(Blackwell, s6_k, S6KLevels)
INT8_PRODUCTS(Blackwell, s3_k, S3KLevels)
INT8_PRODUCTS(Blackwell, s2_e8p, S2E8PLevels)

BULK_ROWS(Blackwell, iq2_xxs, Iq2XxsLevels)
BULK_ROWS(Blackwell, iq2_xs, Iq2XsLevels)
BULK_ROWS(Blackwell, iq1_m, Iq1MLevels)
BULK_ROWS(Blackwell, q2_k, Q2KLevels)
BULK_ROWS(Blackwell, q3_k, Q3KLevels)
BULK_ROWS(Blackwell, q4_k, Q4KLevels)
BULK_ROWS(Blackwell, q5_k, Q5KLevels)
BULK_ROWS(Blackwell, q6_k, Q6KLevels)
BULK_ROWS(Blackwell, q8_0, Q8_0Levels)
BULK_ROWS(Blackwell, q8_f32, Q8F32Levels)
BULK_ROWS(Blackwell, t4_k, T4KLevels)
BULK_ROWS(Blackwell, t5_k, T5KLevels)
BULK_ROWS(Blackwell, mxfp4, Mxfp4Levels)
BULK_ROWS(Blackwell, nvfp4, Nvfp4Levels)
BULK_ROWS(Blackwell, iq3_xxs, Iq3XxsLevels)
BULK_ROWS(Blackwell, iq1_s, Iq1SLevels)
BULK_ROWS(Blackwell, iq3_s, Iq3SLevels)
BULK_ROWS(Blackwell, iq2_s, Iq2SLevels)
BULK_ROWS(Blackwell, iq4_nl, Iq4NlLevels)
BULK_ROWS(Blackwell, iq4_xs, Iq4XsLevels)
BULK_ROWS(Blackwell, q4_0, Q4_0Levels)
BULK_ROWS(Blackwell, q4_1, Q4_1Levels)
BULK_ROWS(Blackwell, q5_0, Q5_0Levels)
BULK_ROWS(Blackwell, q5_1, Q5_1Levels)
BULK_ROWS(Blackwell, q2_0, Q2_0Levels)
BULK_ROWS(Blackwell, s8_k, S8KLevels)
BULK_ROWS(Blackwell, s6_k, S6KLevels)
BULK_ROWS(Blackwell, s3_k, S3KLevels)
BULK_ROWS(Blackwell, s2_e8p, S2E8PLevels)

INT8_LDMATRIX_TYPES(Blackwell)
INT8_SQUARED_TYPES(Blackwell)
INT8_WIDER_TYPES(Blackwell)

HALF_PRODUCTS(Blackwell, iq3_xxs, Iq3XxsLevels)
HALF_PRODUCTS(Blackwell, iq1_s, Iq1SLevels)
HALF_PRODUCTS(Blackwell, iq2_s, Iq2SLevels)

SPREAD_HALVES(Blackwell, iq3_xxs, Iq3XxsHalves)
SPREAD_HALVES(Blackwell, iq1_s, Iq1SHalves)
SPREAD_HALVES(Blackwell, iq2_s, Iq2SHalves)

INT8_WHOLE(Blackwell, iq2_xxs, Iq2XxsWhole)
INT8_WHOLE(Blackwell, iq2_xs, Iq2XsWhole)
INT8_WHOLE(Blackwell, iq1_m, Iq1MWhole)

FLOATS_TO_HALF(f32, float)
FLOATS_TO_HALF(f16, __half)
FLOATS_TO_HALF(bf16, uint16_t)
BYTES_TO_HALF(mxfp8, BlockMxfp8, 128)
BYTES_TO_HALF(hc8, BlockHc8, 64)
DECODE_TO_HALF(q2_k, Q2KLevels)
DECODE_TO_HALF(q3_k, Q3KLevels)
DECODE_TO_HALF(q4_k, Q4KLevels)
// TODO: time this by `Q5KPlainLevels` : its blocks fill the GPU as the tiles of many matrices do.
DECODE_TO_HALF(q5_k, DecodedQ5K)
DECODE_TO_HALF(q6_k, Q6KLevels)
DECODE_TO_HALF(q8_0, Q8_0Levels)
DECODE_TO_HALF(q8_f32, Q8F32Levels)
DECODE_TO_HALF(t4_k, T4KLevels)
DECODE_TO_HALF(t5_k, T5KLevels)
DECODE_TO_HALF(nvfp4, Nvfp4Levels)
DECODE_TO_HALF(iq4_xs, Iq4XsLevels)
DECODE_TO_HALF(q4_0, Q4_0Levels)
DECODE_TO_HALF(q4_1, Q4_1Levels)
DECODE_TO_HALF(q5_0, Q5_0Levels)
DECODE_TO_HALF(q5_1, Q5_1Levels)
DECODE_TO_HALF(q2_0, Q2_0Levels)

HALF_GEMM(Blackwell)

EXPERTS_FEW(Blackwell, 128, 32, FewOf<6, Q2KLevels>, FewOf<7, Q3KLevels>, FewOf<8, Q4KLevels>, FewOf<9, Q5KLevels>,
            FewOf<10, Q6KLevels>, FewOf<11, Q8_0Levels>, FewOf<12, Mxfp4Levels>, FewTables<15, Iq3SSpread>,
            FewOf<17, Iq4NlLevels>, FewOf<18, Iq4XsLevels>, FewOf<19, Q4_0Levels>, FewOf<20, Q4_1Levels>,
            FewOf<21, Q5_0Levels>, FewOf<22, Q5_1Levels>, FewOf<23, Q2_0Levels>, FewOf<24, S8KLevels>,
            FewOf<25, S6KLevels>, FewOf<26, S3KLevels>, FewOf<27, S2E8PLevels>, FewOf<28, Q8F32Levels>,
            FewOf<32, Nvfp4Levels>)
EXPERTS_FEW(Blackwell, 256, 16, FewOf<6, Q2KLevels>, FewOf<7, Q3KLevels>, FewOf<8, Q4KLevels>, FewOf<9, Q5KLevels>,
            FewOf<10, Q6KLevels>, FewOf<11, Q8_0Levels>, FewOf<12, Mxfp4Levels>, FewTables<15, Iq3SSpread>,
            FewOf<17, Iq4NlLevels>, FewOf<18, Iq4XsLevels>, FewOf<19, Q4_0Levels>, FewOf<20, Q4_1Levels>,
            FewOf<21, Q5_0Levels>, FewOf<22, Q5_1Levels>, FewOf<23, Q2_0Levels>, FewOf<24, S8KLevels>,
            FewOf<25, S6KLevels>, FewOf<26, S3KLevels>, FewOf<27, S2E8PLevels>, FewOf<28, Q8F32Levels>,
            FewOf<32, Nvfp4Levels>)

HALF_EXPERTS_FEW(Blackwell, iq3_xxs, Iq3XxsHalves)
HALF_EXPERTS_FEW(Blackwell, iq1_s, Iq1SHalves)
HALF_EXPERTS_FEW(Blackwell, iq2_s, Iq2SHalves)
