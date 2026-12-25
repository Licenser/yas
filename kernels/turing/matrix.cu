// The matrix kernels for Turing: those of every architecture, and the int8 and f16 products on
// its tensor cores.

#include "../turing.cuh"
#include "../in_order.cuh"
#include "../experts_few.cuh"
#include "../matrix.cuh"
#include "../picked_mixed.cuh"
#include "../quads.cuh"
#include "../spread.cuh"
#include "../spread_picked.cuh"

// IQ3_S and IQ4_NL load the fragments of their tiles of many matrices by `ldmatrix`: 1 to 3% sooner on a 2080 Ti.
template <>
constexpr bool MANY_BY_LDMATRIX<Turing, Iq3SLevels> = true;
template <>
constexpr bool MANY_BY_LDMATRIX<Turing, Iq4NlLevels> = true;

INT8_PRODUCTS(Turing, iq2_xxs, Iq2XxsLevels)
INT8_PRODUCTS(Turing, iq2_xs, Iq2XsLevels)
INT8_PRODUCTS(Turing, iq1_m, Iq1MLevels)
INT8_PRODUCTS(Turing, q2_k, Q2KLevels)
INT8_PRODUCTS(Turing, q3_k, Q3KLevels)
INT8_PRODUCTS(Turing, q4_k, Q4KLevels)
INT8_PRODUCTS(Turing, q5_k, Q5KLevels)
INT8_PRODUCTS(Turing, q6_k, Q6KLevels)
INT8_PRODUCTS(Turing, q8_0, Q8_0Levels)
INT8_PRODUCTS(Turing, q8_f32, Q8F32Levels)
INT8_PRODUCTS(Turing, mxfp4, Mxfp4Levels)
INT8_PRODUCTS(Turing, iq3_xxs, Iq3XxsLevels)
INT8_PRODUCTS(Turing, iq1_s, Iq1SLevels)
INT8_PRODUCTS(Turing, iq3_s, Iq3SLevels)
INT8_PRODUCTS(Turing, iq2_s, Iq2SLevels)
INT8_PRODUCTS(Turing, iq4_nl, Iq4NlLevels)
INT8_PRODUCTS(Turing, iq4_xs, Iq4XsLevels)
INT8_PRODUCTS(Turing, q4_0, Q4_0Levels)
INT8_PRODUCTS(Turing, q4_1, Q4_1Levels)
INT8_PRODUCTS(Turing, q5_0, Q5_0Levels)
INT8_PRODUCTS(Turing, q5_1, Q5_1Levels)
INT8_PRODUCTS(Turing, q2_0, Q2_0Levels)
INT8_PRODUCTS(Turing, s8_k, S8KLevels)
INT8_PRODUCTS(Turing, s6_k, S6KLevels)
INT8_PRODUCTS(Turing, s3_k, S3KLevels)
INT8_PRODUCTS(Turing, s2_e8p, S2E8PLevels)

// TODO: time the fragments by `ldmatrix` in these tiles of 256 tokens on a 2080 Ti.
INT8_WIDER_PRODUCTS(Turing, iq2_xxs, Iq2XxsLevels)
INT8_WIDER_PRODUCTS(Turing, iq2_xs, Iq2XsLevels)
INT8_WIDER_PRODUCTS(Turing, iq1_m, Iq1MLevels)
INT8_WIDER_PRODUCTS(Turing, mxfp4, Mxfp4Levels)
INT8_WIDER_PRODUCTS(Turing, iq3_xxs, Iq3XxsLevels)
INT8_WIDER_PRODUCTS(Turing, iq1_s, Iq1SLevels)
INT8_WIDER_PRODUCTS(Turing, iq3_s, Iq3SLevels)
INT8_WIDER_PRODUCTS(Turing, iq2_s, Iq2SLevels)
INT8_WIDER_PRODUCTS(Turing, iq4_nl, Iq4NlLevels)
INT8_WIDER_PRODUCTS(Turing, s8_k, S8KLevels)
INT8_WIDER_PRODUCTS(Turing, s6_k, S6KLevels)
INT8_WIDER_PRODUCTS(Turing, s3_k, S3KLevels)
INT8_WIDER_PRODUCTS(Turing, s2_e8p, S2E8PLevels)

FLOATS_TO_HALF(f32, float)
FLOATS_TO_HALF(f16, __half)
FLOATS_TO_HALF(bf16, uint16_t)
DECODE_TO_HALF(q2_k, Q2KLevels)
DECODE_TO_HALF(q3_k, Q3KLevels)
DECODE_TO_HALF(q4_k, Q4KLevels)
DECODE_TO_HALF(q5_k, Q5KLevels)
DECODE_TO_HALF(q6_k, Q6KLevels)
DECODE_TO_HALF(q8_0, Q8_0Levels)
DECODE_TO_HALF(q8_f32, Q8F32Levels)
DECODE_TO_HALF(iq4_xs, Iq4XsLevels)
DECODE_TO_HALF(q4_0, Q4_0Levels)
DECODE_TO_HALF(q4_1, Q4_1Levels)
DECODE_TO_HALF(q5_0, Q5_0Levels)
DECODE_TO_HALF(q5_1, Q5_1Levels)
DECODE_TO_HALF(q2_0, Q2_0Levels)

HALF_GEMM(Turing)

INT8_WHOLE(Turing, iq2_xxs, Iq2XxsWhole)
INT8_WHOLE(Turing, iq2_xs, Iq2XsWhole)
INT8_WHOLE(Turing, iq1_m, Iq1MWhole)
INT8_WHOLE(Turing, iq3_xxs, Iq3XxsWhole)
INT8_WHOLE(Turing, iq1_s, Iq1SWhole)
INT8_WHOLE(Turing, iq2_s, Iq2SWhole)

EXPERTS_FEW(Turing, 128, 8, FewOf<6, Q2KLevels>, FewOf<8, Q4KLevels>, FewOf<9, Q5KLevels>, FewOf<10, Q6KLevels>,
            FewOf<12, Mxfp4Levels>, FewOf<17, Iq4NlLevels>, FewOf<18, Iq4XsLevels>, FewOf<19, Q4_0Levels>,
            FewOf<20, Q4_1Levels>, FewOf<21, Q5_0Levels>, FewOf<22, Q5_1Levels>, FewOf<23, Q2_0Levels>,
            FewOf<24, S8KLevels>, FewOf<25, S6KLevels>, FewOf<26, S3KLevels>, FewOf<27, S2E8PLevels>,
            FewOf<28, Q8F32Levels>)
EXPERTS_FEW(Turing, 256, 8, FewOf<8, Q4KLevels>, FewOf<11, Q8_0Levels>, FewOf<18, Iq4XsLevels>, FewOf<19, Q4_0Levels>,
            FewOf<20, Q4_1Levels>, FewOf<21, Q5_0Levels>, FewOf<22, Q5_1Levels>)
