// DeepSeek-V4.1's kernels for Ampere: those of every architecture, and those on its tensor cores.

#include "../ampere.cuh"
#include "../deepseek.cuh"

FP8_KERNELS(Ampere)
ATTEND_TILES(Ampere)
