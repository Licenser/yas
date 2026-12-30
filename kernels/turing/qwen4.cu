// Qwen4's kernels for Turing: those of every architecture.

#include "../turing.cuh"
#include "../columns.cuh"

HYPER_READ_MANY(Turing, 4)
HYPER_READ_MANY_ROUNDED(Turing, 4)

// A single token's reads of Qwen4-35B-A3B's streams.
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q6_k, Q6KPairedLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q6_k, Q6KPairedLevels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 1, )

// Reads of a few tokens of Qwen4-35B-A3B's streams by columns, and those that add a write first.
// TODO: build Flash-Next's here too once a Turing GPU is met that runs their 80 blocks at once; a 2080 Ti runs 68.
HYPER_READ_COLUMNS(Turing, q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Turing, q8_0, Q8_0Levels, q6_k, Q6KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Turing, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Turing, q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Turing, q6_k, Q6KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Turing, q6_k, Q6KLevels, q6_k, Q6KLevels, 4, 2048, 256, false, )
HYPER_WRITE_READ_COLUMNS(Turing, q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, 8, )
HYPER_WRITE_READ_COLUMNS(Turing, q8_0, Q8_0Levels, q6_k, Q6KLevels, 4, 2048, 256, false, 8, )
HYPER_WRITE_READ_COLUMNS(Turing, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, 8, )
HYPER_WRITE_READ_COLUMNS(Turing, q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 8, )
HYPER_WRITE_READ_COLUMNS(Turing, q6_k, Q6KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 8, )
HYPER_WRITE_READ_COLUMNS(Turing, q6_k, Q6KLevels, q6_k, Q6KLevels, 4, 2048, 256, false, 8, )

// Reads of a few tokens of both models' streams through bf16 and HC8 matrices.
HYPER_READ_FLOATS_FEW(Turing, bf16, Bf16Rows, 4, 2048, 256)
HYPER_READ_FLOATS_FEW(Turing, bf16, Bf16Rows, 4, 2560, 320)
HYPER_READ_FLOATS_FEW(Turing, hc8, Hc8Rows, 4, 2048, 256)
HYPER_READ_FLOATS_FEW(Turing, hc8, Hc8Rows, 4, 2560, 320)
