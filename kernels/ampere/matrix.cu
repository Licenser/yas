// The matrix kernels for Ampere: those of every architecture, and those on its tensor cores.

#include "../ampere.cuh"
#include "../in_order.cuh"
#include "../experts_few.cuh"
#include "../matrix.cuh"
#include "../picked_mixed.cuh"
#include "../spread.cuh"
#include "../spread_halves.cuh"
#include "../spread_picked.cuh"

// Q5_K's tiles of 32 tokens of many matrices take ordinary loads: 13 to 38% sooner on an A40.
// TODO: time these ordinary loads on an Ada and on a Blackwell card: both run this module.
template <>
struct ManyLevels<Ampere, Q5KLevels> {
    using Type = Q5KPlainLevels;
};

// The tiles of 128 tokens of many matrices take their fragments by `ldmatrix`: 1 to 12% sooner on an A40.
// TODO: time the fragments by `ldmatrix` on an Ada and on a Blackwell card: both run this module.
template <typename Levels>
constexpr bool MANY_BY_LDMATRIX<Ampere, Levels> = Levels::SCALE == 32;

// These types' tiles of 128 tokens of one matrix load them by `ldmatrix` too: 8% sooner to 1% later on an A40.
// TODO: both forms as kernels, chosen by token count: Q8_0 took 1% more at 128 tokens and 2% less at 1,000.
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Iq2XxsLevels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Q4KLevels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Q5KLevels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Iq3XxsLevels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Iq1SLevels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Iq3SLevels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Iq4NlLevels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Q4_0Levels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Q4_1Levels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, Q5_1Levels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, S8KLevels> = true;
template <>
constexpr bool ONE_BY_LDMATRIX<Ampere, S2E8PLevels> = true;

// TODO: time `INT8_WIDER_PRODUCTS` on an Ada and on a Blackwell card: on an A40 its tiles took 26 to 31% longer.
INT8_PRODUCTS(Ampere, iq2_xxs, Iq2XxsLevels)
INT8_PRODUCTS(Ampere, iq2_xs, Iq2XsLevels)
INT8_PRODUCTS(Ampere, iq1_m, Iq1MLevels)
INT8_PRODUCTS(Ampere, q2_k, Q2KLevels)
INT8_PRODUCTS(Ampere, q3_k, Q3KLevels)
INT8_PRODUCTS(Ampere, q4_k, Q4KLevels)
INT8_PRODUCTS(Ampere, q5_k, Q5KLevels)
INT8_PRODUCTS(Ampere, q6_k, Q6KLevels)
INT8_PRODUCTS(Ampere, q8_0, Q8_0Levels)
INT8_PRODUCTS(Ampere, q8_f32, Q8F32Levels)
INT8_PRODUCTS(Ampere, mxfp4, Mxfp4Levels)
INT8_PRODUCTS(Ampere, iq3_xxs, Iq3XxsLevels)
INT8_PRODUCTS(Ampere, iq1_s, Iq1SLevels)
INT8_PRODUCTS(Ampere, iq3_s, Iq3SLevels)
INT8_PRODUCTS(Ampere, iq2_s, Iq2SLevels)
INT8_PRODUCTS(Ampere, iq4_nl, Iq4NlLevels)
INT8_PRODUCTS(Ampere, iq4_xs, Iq4XsLevels)
INT8_PRODUCTS(Ampere, q4_0, Q4_0Levels)
INT8_PRODUCTS(Ampere, q4_1, Q4_1Levels)
INT8_PRODUCTS(Ampere, q5_0, Q5_0Levels)
INT8_PRODUCTS(Ampere, q5_1, Q5_1Levels)
INT8_PRODUCTS(Ampere, q2_0, Q2_0Levels)
INT8_PRODUCTS(Ampere, s8_k, S8KLevels)
INT8_PRODUCTS(Ampere, s6_k, S6KLevels)
INT8_PRODUCTS(Ampere, s3_k, S3KLevels)
INT8_PRODUCTS(Ampere, s2_e8p, S2E8PLevels)

HALF_PRODUCTS(Ampere, iq3_xxs, Iq3XxsLevels)
HALF_PRODUCTS(Ampere, iq1_s, Iq1SLevels)
HALF_PRODUCTS(Ampere, iq2_s, Iq2SLevels)

SPREAD_HALVES(Ampere, iq3_xxs, Iq3XxsHalves)
SPREAD_HALVES(Ampere, iq1_s, Iq1SHalves)
SPREAD_HALVES(Ampere, iq2_s, Iq2SHalves)

INT8_WHOLE(Ampere, iq2_xxs, Iq2XxsWhole)
INT8_WHOLE(Ampere, iq2_xs, Iq2XsWhole)
INT8_WHOLE(Ampere, iq1_m, Iq1MWhole)

FLOATS_TO_HALF(f32, float)
FLOATS_TO_HALF(f16, __half)
FLOATS_TO_HALF(bf16, uint16_t)
DECODE_TO_HALF(q2_k, Q2KLevels)
DECODE_TO_HALF(q3_k, Q3KLevels)
DECODE_TO_HALF(q4_k, Q4KLevels)
// TODO: time this by `Q5KPlainLevels` : its blocks fill the GPU as the tiles of many matrices do.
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

HALF_GEMM(Ampere)

EXPERTS_FEW(Ampere, 128, 32, FewOf<6, Q2KLevels>, FewOf<7, Q3KLevels>, FewOf<8, Q4KLevels>, FewOf<9, Q5KLevels>,
            FewOf<10, Q6KLevels>, FewOf<11, Q8_0Levels>, FewOf<12, Mxfp4Levels>, FewTables<15, Iq3SSpread>,
            FewOf<17, Iq4NlLevels>, FewOf<18, Iq4XsLevels>, FewOf<19, Q4_0Levels>, FewOf<20, Q4_1Levels>,
            FewOf<21, Q5_0Levels>, FewOf<22, Q5_1Levels>, FewOf<23, Q2_0Levels>, FewOf<24, S8KLevels>,
            FewOf<25, S6KLevels>, FewOf<26, S3KLevels>, FewOf<27, S2E8PLevels>, FewOf<28, Q8F32Levels>)
EXPERTS_FEW(Ampere, 256, 16, FewOf<8, Q4KLevels>, FewOf<12, Mxfp4Levels>, FewOf<17, Iq4NlLevels>,
            FewOf<18, Iq4XsLevels>, FewOf<19, Q4_0Levels>, FewOf<20, Q4_1Levels>, FewOf<21, Q5_0Levels>,
            FewOf<22, Q5_1Levels>, FewOf<23, Q2_0Levels>, FewOf<25, S6KLevels>, FewOf<26, S3KLevels>,
            FewOf<27, S2E8PLevels>)

HALF_EXPERTS_FEW(Ampere, iq3_xxs, Iq3XxsHalves)
HALF_EXPERTS_FEW(Ampere, iq1_s, Iq1SHalves)
HALF_EXPERTS_FEW(Ampere, iq2_s, Iq2SHalves)
