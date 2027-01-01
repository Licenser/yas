// The matrix kernels for RDNA 3 and RDNA 4: those of every architecture, and the int8 and f16 products by WMMA.

#include "../rdna3.cuh"
#include "../in_order.cuh"
#include "../experts_few.cuh"
#include "../matrix.cuh"
#include "../picked_mixed.cuh"
#include "../quads.cuh"
#include "../spread.cuh"
#include "../spread_halves.cuh"
#include "../spread_picked.cuh"
#include "../rdna3_few.cuh"
#include "../rdna3_halves.cuh"
#include "../rdna3_matrix.cuh"
#include "../rdna3_whole.cuh"

INT8_PRODUCTS(Rdna3, iq2_xxs, Iq2XxsLevels)
INT8_PRODUCTS(Rdna3, iq2_xs, Iq2XsLevels)
INT8_PRODUCTS(Rdna3, iq1_m, Iq1MLevels)
INT8_PRODUCTS(Rdna3, q2_k, Q2KLevels)
INT8_PRODUCTS(Rdna3, q3_k, Q3KLevels)
INT8_PRODUCTS(Rdna3, q4_k, Q4KLevels)
INT8_PRODUCTS(Rdna3, q5_k, Q5KLevels)
INT8_PRODUCTS(Rdna3, q6_k, Q6KLevels)
INT8_PRODUCTS(Rdna3, q8_0, Q8_0Levels)
INT8_PRODUCTS(Rdna3, q8_f32, Q8F32Levels)
INT8_PRODUCTS(Rdna3, t4_k, T4KLevels)
INT8_PRODUCTS(Rdna3, t5_k, T5KLevels)
INT8_PRODUCTS(Rdna3, mxfp4, Mxfp4Levels)
INT8_PRODUCTS(Rdna3, nvfp4, Nvfp4Levels)
INT8_PRODUCTS(Rdna3, iq3_xxs, Iq3XxsLevels)
INT8_PRODUCTS(Rdna3, iq1_s, Iq1SLevels)
INT8_PRODUCTS(Rdna3, iq3_s, Iq3SLevels)
INT8_PRODUCTS(Rdna3, iq2_s, Iq2SLevels)
INT8_PRODUCTS(Rdna3, iq4_nl, Iq4NlLevels)
INT8_PRODUCTS(Rdna3, iq4_xs, Iq4XsLevels)
INT8_PRODUCTS(Rdna3, q4_0, Q4_0Levels)
INT8_PRODUCTS(Rdna3, q4_1, Q4_1Levels)
INT8_PRODUCTS(Rdna3, q5_0, Q5_0Levels)
INT8_PRODUCTS(Rdna3, q5_1, Q5_1Levels)
INT8_PRODUCTS(Rdna3, q2_0, Q2_0Levels)
INT8_PRODUCTS(Rdna3, s8_k, S8KLevels)
INT8_PRODUCTS(Rdna3, s6_k, S6KLevels)
INT8_PRODUCTS(Rdna3, s3_k, S3KLevels)
INT8_PRODUCTS(Rdna3, s2_e8p, S2E8PLevels)

// The second form of the tiles, whose lanes load the tokens straight from the card's memory, for yas to time.
INT8_LDMATRIX_TYPES(Rdna3)
INT8_SQUARED_TYPES(Rdna3)
INT8_WIDER_TYPES(Rdna3)

FLOATS_TO_HALF(f32, float)
FLOATS_TO_HALF(f16, __half)
FLOATS_TO_HALF(bf16, uint16_t)
BYTES_TO_HALF(mxfp8, BlockMxfp8, 128)
BYTES_TO_HALF(hc8, BlockHc8, 64)
DECODE_TO_HALF(q2_k, Q2KLevels)
DECODE_TO_HALF(q3_k, Q3KLevels)
DECODE_TO_HALF(q4_k, Q4KLevels)
DECODE_TO_HALF(q5_k, Q5KLevels)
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

HALF_GEMM(Rdna3)

// TODO: time a lane a row, as `few_warps` has it, for a single token: `int8_*_1` give each lane columns of one row.

HALF_PRODUCTS(Rdna3, iq3_xxs, Iq3XxsLevels)
HALF_PRODUCTS(Rdna3, iq1_s, Iq1SLevels)
HALF_PRODUCTS(Rdna3, iq2_s, Iq2SLevels)

SPREAD_HALVES(Rdna3, iq3_xxs, Iq3XxsHalves)
SPREAD_HALVES(Rdna3, iq1_s, Iq1SHalves)
SPREAD_HALVES(Rdna3, iq2_s, Iq2SHalves)

INT8_WHOLE(Rdna3, iq2_xxs, Iq2XxsWhole)
INT8_WHOLE(Rdna3, iq2_xs, Iq2XsWhole)
INT8_WHOLE(Rdna3, iq1_m, Iq1MWhole)

EXPERTS_FEW(Rdna3, 128, 32, FewOf<6, Q2KLevels>, FewOf<7, Q3KLevels>, FewOf<8, Q4KLevels>, FewOf<9, Q5KLevels>,
            FewOf<10, Q6KLevels>, FewOf<11, Q8_0Levels>, FewOf<12, Mxfp4Levels>, FewTables<15, Iq3SSpread>,
            FewOf<17, Iq4NlLevels>, FewOf<18, Iq4XsLevels>, FewOf<19, Q4_0Levels>, FewOf<20, Q4_1Levels>,
            FewOf<21, Q5_0Levels>, FewOf<22, Q5_1Levels>, FewOf<23, Q2_0Levels>, FewOf<24, S8KLevels>,
            FewOf<25, S6KLevels>, FewOf<26, S3KLevels>, FewOf<27, S2E8PLevels>, FewOf<28, Q8F32Levels>,
            FewOf<32, Nvfp4Levels>)
EXPERTS_FEW(Rdna3, 256, 16, FewOf<6, Q2KLevels>, FewOf<7, Q3KLevels>, FewOf<8, Q4KLevels>, FewOf<9, Q5KLevels>,
            FewOf<10, Q6KLevels>, FewOf<11, Q8_0Levels>, FewOf<12, Mxfp4Levels>, FewTables<15, Iq3SSpread>,
            FewOf<17, Iq4NlLevels>, FewOf<18, Iq4XsLevels>, FewOf<19, Q4_0Levels>, FewOf<20, Q4_1Levels>,
            FewOf<21, Q5_0Levels>, FewOf<22, Q5_1Levels>, FewOf<23, Q2_0Levels>, FewOf<24, S8KLevels>,
            FewOf<25, S6KLevels>, FewOf<26, S3KLevels>, FewOf<27, S2E8PLevels>, FewOf<28, Q8F32Levels>,
            FewOf<32, Nvfp4Levels>)

HALF_EXPERTS_FEW(Rdna3, iq3_xxs, Iq3XxsHalves)
HALF_EXPERTS_FEW(Rdna3, iq1_s, Iq1SHalves)
HALF_EXPERTS_FEW(Rdna3, iq2_s, Iq2SHalves)
