// The sums of EXL3's products that Ada makes in 8-bit floats on its tensor cores.

#include "../ada.cuh"
#include "../exl3.cuh"
#include "../stq_fp8.cuh"

STQ_FP8_SUMS(Ada, Exl3, exl3_many_in_fp8, 4, 10, StqRowScales<Ada>)
