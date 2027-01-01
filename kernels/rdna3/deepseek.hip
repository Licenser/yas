// DeepSeek-V4.1's kernels for RDNA 3 and RDNA 4: those of every architecture, and its attention by WMMA.

#include "../rdna3.cuh"
#include "../deepseek.cuh"
#include "../rdna3_deepseek.cuh"

FP8_KERNELS(Rdna3)
ATTEND_TILES(Rdna3)
