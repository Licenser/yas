// The products of matrices that Blackwell makes in 8-bit floats on its tensor cores.

#include "../blackwell.cuh"
#include "../mxfp8_experts.cuh"
#include "../mxfp8_gemm.cuh"
#include "../stq_fp8.cuh"

MXFP8_GEMM(Blackwell)
MXFP8_EXPERTS(Blackwell)
STQ_FP8_SUMS(Blackwell, Stq, stq_many_in_fp8, 4, 10, StqBlockScales<Blackwell>)
STQ_TO_MXFP8(Blackwell, Stq, stq_to_mxfp8)
