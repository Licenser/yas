// Qwen4's kernels for Ampere: those of every architecture, and reads of its own.

#include "../ampere.cuh"
#include "../columns.cuh"

HYPER_READ_MANY(Ampere, 4)
// Outruns rounding the int8 rows in a launch of its own on Ampere.
HYPER_READ_MANY_ROUNDED(Ampere, 4)

// A single token's reads of Qwen4-35B-A3B's streams, which outrun separate launches on Ampere.
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q6_k, Q6KPairedLevels, q4_k, Q4KLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q6_k, Q6KPairedLevels, q6_k, Q6KPairedLevels, 4, 2048, 256, false, 1, )

// The same of Qwen3.8-Flash-Next's streams.
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, 1, )
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, 1, _apart)

// Those of two tokens.
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, 2, _two)
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, 2, _apart_two)

// Those of Qwen3.8-Flash-Next's streams, of one token, of two and of a few, that add a write first, of 10 experts a token.
HYPER_WRITE_READ(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, 1, 10, )
HYPER_WRITE_READ(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, 2, 10, _two)
HYPER_WRITE_READ(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, PERSIST_TOKENS, 10, _few)
HYPER_WRITE_READ(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, 1, 10, _apart)
HYPER_WRITE_READ(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, 2, 10, _apart_two)
HYPER_WRITE_READ(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, PERSIST_TOKENS, 10, _apart_few)

// Reads of a few tokens of both models' streams by columns, and those of Flash-Next's that add a write first.
HYPER_READ_COLUMNS(Ampere, q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Ampere, q8_0, Q8_0Levels, q6_k, Q6KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Ampere, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Ampere, q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Ampere, q6_k, Q6KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Ampere, q6_k, Q6KLevels, q6_k, Q6KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Ampere, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, )
HYPER_READ_COLUMNS(Ampere, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, _apart)
HYPER_WRITE_READ_COLUMNS(Ampere, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, 10, )
HYPER_WRITE_READ_COLUMNS(Ampere, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, 10, _apart)

// Reads of both models' streams through bf16 and HC8 matrices, of a single token and of a few.
HYPER_READ_FLOATS(Ampere, bf16, Bf16Rows, 4, 2048, 256)
HYPER_READ_FLOATS(Ampere, bf16, Bf16Rows, 4, 2560, 320)
HYPER_READ_FLOATS_FEW(Ampere, bf16, Bf16Rows, 4, 2048, 256)
HYPER_READ_FLOATS_FEW(Ampere, bf16, Bf16Rows, 4, 2560, 320)
HYPER_READ_FLOATS(Ampere, hc8, Hc8Rows, 4, 2048, 256)
HYPER_READ_FLOATS(Ampere, hc8, Hc8Rows, 4, 2560, 320)
HYPER_READ_FLOATS_FEW(Ampere, hc8, Hc8Rows, 4, 2048, 256)
HYPER_READ_FLOATS_FEW(Ampere, hc8, Hc8Rows, 4, 2560, 320)

// Those reads with the route of its router, f32 or bf16: 256 experts, 8 picked a token.
HYPER_READ_ROUTED(q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, 256, 8, f32, float)
HYPER_READ_ROUTED(q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, 256, 8, bf16, uint16_t)
HYPER_READ_ROUTED(q8_0, Q8_0Levels, q6_k, Q6KPairedLevels, 4, 2048, 256, 256, 8, f32, float)
HYPER_READ_ROUTED(q8_0, Q8_0Levels, q6_k, Q6KPairedLevels, 4, 2048, 256, 256, 8, bf16, uint16_t)
HYPER_READ_ROUTED(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, 256, 8, f32, float)
HYPER_READ_ROUTED(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, 256, 8, bf16, uint16_t)
HYPER_READ_ROUTED(q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, 256, 8, f32, float)
HYPER_READ_ROUTED(q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, 256, 8, bf16, uint16_t)
HYPER_READ_ROUTED(q6_k, Q6KPairedLevels, q4_k, Q4KLevels, 4, 2048, 256, 256, 8, f32, float)
HYPER_READ_ROUTED(q6_k, Q6KPairedLevels, q4_k, Q4KLevels, 4, 2048, 256, 256, 8, bf16, uint16_t)
HYPER_READ_ROUTED(q6_k, Q6KPairedLevels, q6_k, Q6KPairedLevels, 4, 2048, 256, 256, 8, f32, float)
HYPER_READ_ROUTED(q6_k, Q6KPairedLevels, q6_k, Q6KPairedLevels, 4, 2048, 256, 256, 8, bf16, uint16_t)

// The same of a few tokens, through the types of the files with the largest matrices.
HYPER_READ_ROUTED_FEW(q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, 256, 8, bf16, uint16_t)
