// Qwen4's kernels for Turing: those of every architecture.

#include "../turing.cuh"
#include "../qwen4.cuh"

HYPER_READ_MANY(Turing, 4)

// Reads of a few tokens of both models' streams through bf16 matrices.
HYPER_READ_FLOATS_FEW(Turing, 4, 2048, 256)
HYPER_READ_FLOATS_FEW(Turing, 4, 2560, 320)
