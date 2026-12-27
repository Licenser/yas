// DeepSeek-V4.1's kernels for Blackwell: those of every architecture, and those on its tensor cores.

#include "../blackwell.cuh"
#include "../deepseek.cuh"

FP8_KERNELS(Blackwell)
ATTEND_TILES(Blackwell)
