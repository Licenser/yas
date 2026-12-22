// Qwen4's kernels for Turing: those of every architecture, and its attention on the tensor cores.

#include "../turing.cuh"
#include "../qwen4.cuh"

ATTEND_GROUPS(Turing)
HYPER_READ_MANY(Turing, 4)
