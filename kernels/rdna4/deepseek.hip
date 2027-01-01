// DeepSeek-V4.1's kernels for RDNA 4: those of every architecture with its conversions of 8-bit floats, and its attention by
// WMMA.

#include "../rdna4.cuh"
#include "../deepseek.cuh"
#include "../rdna3_deepseek.cuh"

FP8_KERNELS(Rdna4)
ATTEND_TILES(Rdna4)
