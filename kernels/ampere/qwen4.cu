// Qwen4's kernels for Ampere: those of every architecture, and its attention on the tensor cores and reads of its own.

#include "../ampere.cuh"
#include "../qwen4.cuh"

ATTEND_GROUPS(Ampere)

// A single token's reads through up projections of K-quants, which outrun separate launches on Ampere, and its routed
// reads.
HYPER_READ_PERSISTENT(q4_k, Q4KLevels, 4, 2048, 256, 1, )
HYPER_READ_PERSISTENT(q6_k, Q6KLevels, 4, 2048, 256, 1, )
HYPER_READ_ROUTED(q4_k, Q4KLevels, 4, 2048, 256, 256, 8)
HYPER_READ_ROUTED(q6_k, Q6KLevels, 4, 2048, 256, 256, 8)
