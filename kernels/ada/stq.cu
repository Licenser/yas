// The sums of STQ's products that Ada makes in 8-bit floats on its tensor cores.

#include "../ada.cuh"
#include "../stq_fp8.cuh"

STQ_FP8_SUMS(Ada, Stq, stq_many_in_fp8, 4, 10, StqRowScales<Ada>)
