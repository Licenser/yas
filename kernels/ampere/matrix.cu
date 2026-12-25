// The matrix kernels for Ampere: those of every architecture, and those on its tensor cores.

#include "../ampere.cuh"
#include "../in_order.cuh"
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
