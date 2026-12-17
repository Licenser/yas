// The matrix kernels for Ampere: those of every architecture, and those on its tensor cores.

#include "../ampere.cuh"
#include "../matrix.cuh"
#include "../spread.cuh"

INT8_PRODUCTS(Ampere, iq2_xxs, Iq2XxsLevels)
INT8_PRODUCTS(Ampere, iq2_xs, Iq2XsLevels)
INT8_PRODUCTS(Ampere, iq1_m, Iq1MLevels)
INT8_PRODUCTS(Ampere, q4_k, Q4KLevels)
INT8_PRODUCTS(Ampere, q5_k, Q5KLevels)
INT8_PRODUCTS(Ampere, q6_k, Q6KLevels)
INT8_PRODUCTS(Ampere, q8_0, Q8_0Levels)
INT8_PRODUCTS(Ampere, mxfp4, Mxfp4Levels)
INT8_PRODUCTS(Ampere, iq3_xxs, Iq3XxsLevels)
INT8_PRODUCTS(Ampere, iq1_s, Iq1SLevels)
INT8_PRODUCTS(Ampere, iq3_s, Iq3SLevels)
INT8_PRODUCTS(Ampere, iq2_s, Iq2SLevels)

HALF_PRODUCTS(Ampere, iq2_xxs, Iq2XxsLevels)
HALF_PRODUCTS(Ampere, iq2_xs, Iq2XsLevels)
HALF_PRODUCTS(Ampere, iq1_m, Iq1MLevels)
HALF_PRODUCTS(Ampere, iq3_xxs, Iq3XxsLevels)
HALF_PRODUCTS(Ampere, iq1_s, Iq1SLevels)
HALF_PRODUCTS(Ampere, iq2_s, Iq2SLevels)

INT8_WHOLE(Ampere, iq2_xxs, Iq2XxsWhole)
INT8_WHOLE(Ampere, iq2_xs, Iq2XsWhole)
INT8_WHOLE(Ampere, iq1_m, Iq1MWhole)

HALF_GEMM(Ampere)

SPREAD_WHOLE(iq2_xxs, Iq2XxsSpread)
SPREAD_WHOLE(iq2_xs, Iq2XsSpread)
SPREAD_WHOLE(iq1_m, Iq1MSpread)
