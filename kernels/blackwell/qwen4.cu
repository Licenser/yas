// Qwen4's kernels for Blackwell: those of every architecture, and reads of its own.

#include "../blackwell.cuh"
#include "../cluster_streams.cuh"
#include "../columns.cuh"

HYPER_READ_MANY(Blackwell, 4)
// Outruns rounding the int8 rows in a launch of its own on Ampere.
HYPER_READ_MANY_ROUNDED(Blackwell, 4)

// A single token's reads of Qwen4-35B-A3B's streams in one launch, as on Ampere.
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
HYPER_READ_COLUMNS(Blackwell, q8_0, Q8_0Levels, q4_k, Q4KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Blackwell, q8_0, Q8_0Levels, q6_k, Q6KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Blackwell, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Blackwell, q4_k, Q4KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Blackwell, q6_k, Q6KLevels, q4_k, Q4KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Blackwell, q6_k, Q6KLevels, q6_k, Q6KLevels, 4, 2048, 256, false, )
HYPER_READ_COLUMNS(Blackwell, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, )
HYPER_READ_COLUMNS(Blackwell, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, _apart)
HYPER_WRITE_READ_COLUMNS(Blackwell, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, false, 10, )
HYPER_WRITE_READ_COLUMNS(Blackwell, q8_0, Q8_0Levels, q8_0, Q8_0Levels, 4, 2560, 320, true, 10, _apart)

// Reads of up to PERSIST_TOKENS tokens of both models' streams in clusters, also those that add a write first.
HYPER_DOWN_IN_CLUSTER(Blackwell, q8_0, Q8_0Levels, 4, 2048, 8)
HYPER_DOWN_IN_CLUSTER(Blackwell, q4_k, Q4KLevels, 4, 2048, 8)
HYPER_DOWN_IN_CLUSTER(Blackwell, q5_k, Q5KLevels, 4, 2048, 8)
HYPER_DOWN_IN_CLUSTER(Blackwell, q6_k, Q6KPairedLevels, 4, 2048, 8)
HYPER_DOWN_IN_CLUSTER(Blackwell, q8_0, Q8_0Levels, 4, 2560, 10)
HYPER_DOWN_IN_CLUSTER_FLOATS(Blackwell, bf16, Bf16Rows, 4, 2048, 8)
HYPER_DOWN_IN_CLUSTER_FLOATS(Blackwell, bf16, Bf16Rows, 4, 2560, 10)
HYPER_DOWN_IN_CLUSTER_FLOATS(Blackwell, hc8, Hc8Rows, 4, 2048, 8)
HYPER_DOWN_IN_CLUSTER_FLOATS(Blackwell, hc8, Hc8Rows, 4, 2560, 10)
HYPER_MIX_FEW(q8_0, Q8_0Levels, 4, 2048, 256, false, 8, )
HYPER_MIX_FEW(q4_k, Q4KLevels, 4, 2048, 256, false, 8, )
HYPER_MIX_FEW(q5_k, Q5KLevels, 4, 2048, 256, false, 8, )
HYPER_MIX_FEW(q6_k, Q6KPairedLevels, 4, 2048, 256, false, 8, )
HYPER_MIX_FEW(q8_0, Q8_0Levels, 4, 2560, 320, false, 10, )
HYPER_MIX_FEW(q8_0, Q8_0Levels, 4, 2560, 320, true, 10, _apart)
using Bf16Ups = InFloats<Blackwell, Bf16Rows>;
using Hc8Ups = InFloats<Blackwell, Hc8Rows>;
HYPER_MIX_FEW(bf16, Bf16Ups, 4, 2048, 256, false, 8, )
HYPER_MIX_FEW(bf16, Bf16Ups, 4, 2560, 320, false, 10, )
HYPER_MIX_FEW(hc8, Hc8Ups, 4, 2048, 256, false, 8, )
HYPER_MIX_FEW(hc8, Hc8Ups, 4, 2560, 320, false, 10, )

// Reads of both models' streams through bf16 and HC8 matrices, of a single token and of a few.
HYPER_READ_FLOATS(Blackwell, bf16, Bf16Rows, 4, 2048, 256)
HYPER_READ_FLOATS(Blackwell, bf16, Bf16Rows, 4, 2560, 320)
HYPER_READ_FLOATS_FEW(Blackwell, bf16, Bf16Rows, 4, 2048, 256)
HYPER_READ_FLOATS_FEW(Blackwell, bf16, Bf16Rows, 4, 2560, 320)
HYPER_READ_FLOATS(Blackwell, hc8, Hc8Rows, 4, 2048, 256)
HYPER_READ_FLOATS(Blackwell, hc8, Hc8Rows, 4, 2560, 320)
HYPER_READ_FLOATS_FEW(Blackwell, hc8, Hc8Rows, 4, 2048, 256)
HYPER_READ_FLOATS_FEW(Blackwell, hc8, Hc8Rows, 4, 2560, 320)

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
