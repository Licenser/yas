// Qwen4's kernels for Ampere: those of every architecture, and its attention on the tensor cores and reads of its own.

#include "../ampere.cuh"
#include "../qwen4.cuh"

ATTEND_GROUPS(Ampere)
HYPER_READ_MANY(Ampere, 4)

// A single token's reads of Qwen4-35B-A3B's streams, which outrun separate launches on Ampere.
HYPER_READ_PERSISTENT(q4_k, Q4KLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q6_k, Q6KLevels, 4, 2048, 256, false, 1, )
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, 4, 2048, 256, false, 1, )

// The same of Qwen3.8-Flash-Next's streams.
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, 4, 2560, 320, false, 1, )
HYPER_READ_PERSISTENT(q8_0, Q8_0Levels, 4, 2560, 320, true, 1, _apart)

// Those reads with the route of its router, f32 or bf16: 256 experts, 8 picked a token.
HYPER_READ_ROUTED(q4_k, Q4KLevels, 4, 2048, 256, 256, 8, f32, float)
HYPER_READ_ROUTED(q4_k, Q4KLevels, 4, 2048, 256, 256, 8, bf16, uint16_t)
HYPER_READ_ROUTED(q6_k, Q6KLevels, 4, 2048, 256, 256, 8, f32, float)
HYPER_READ_ROUTED(q6_k, Q6KLevels, 4, 2048, 256, 256, 8, bf16, uint16_t)
HYPER_READ_ROUTED(q8_0, Q8_0Levels, 4, 2048, 256, 256, 8, f32, float)
HYPER_READ_ROUTED(q8_0, Q8_0Levels, 4, 2048, 256, 256, 8, bf16, uint16_t)
