// The products in 8-bit floats with a power of two for each 32 columns: of matrices, of experts in MXFP8 and MXFP4, and of
// matrices in STQ and EXL3.

#include "../rdna4.cuh"
#include "../mxfp8_experts.cuh"
#include "../exl3.cuh"
#include "../stq_fp8.cuh"
#include "../rdna4_fp8.cuh"
#include "../rdna4_stq.cuh"

MXFP8_GEMM(Rdna4)
MXFP8_EXPERTS(Rdna4)
STQ_FP8_SUMS(Rdna4, Stq, stq_many_in_fp8, 4, 10, StqBlockScales<Rdna4>)
STQ_TO_MXFP8(Rdna4, Stq, stq_to_mxfp8)
STQ_FP8_SUMS(Rdna4, Exl3, exl3_many_in_fp8, 4, 10, StqBlockScales<Rdna4>)
STQ_TO_MXFP8(Rdna4, Exl3, exl3_to_mxfp8)
