// DeepSeek-V4.1's kernels for Turing: those of every architecture, and those on its tensor cores.

#include "../turing.cuh"
#include "../deepseek.cuh"

FP8_KERNELS(Turing)
ATTEND_TILES(Turing)
