// The matrix kernels for Turing: those of every architecture, and the int8 products on its tensor cores.

#include "../turing.cuh"
#include "../matrix.cuh"
#include "../spread.cuh"

INT8_PRODUCTS(Turing, iq2_xxs, Iq2XxsLevels)
INT8_PRODUCTS(Turing, iq2_xs, Iq2XsLevels)
INT8_PRODUCTS(Turing, iq1_m, Iq1MLevels)
INT8_PRODUCTS(Turing, q2_k, Q2KLevels)
INT8_PRODUCTS(Turing, q3_k, Q3KLevels)
INT8_PRODUCTS(Turing, q4_k, Q4KLevels)
INT8_PRODUCTS(Turing, q5_k, Q5KLevels)
INT8_PRODUCTS(Turing, q6_k, Q6KLevels)
INT8_PRODUCTS(Turing, q8_0, Q8_0Levels)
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

INT8_WHOLE(Turing, iq2_xxs, Iq2XxsWhole)
INT8_WHOLE(Turing, iq2_xs, Iq2XsWhole)
INT8_WHOLE(Turing, iq1_m, Iq1MWhole)
