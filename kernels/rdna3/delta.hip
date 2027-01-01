// The gated delta net's kernels for RDNA 3 and RDNA 4: those of every architecture, and the chunked forms by WMMA.

#include "../rdna3.cuh"
#include "../delta.cuh"
#include "../rdna3_delta.cuh"

DELTA_CHUNKS(Rdna3, 128, 128, 128, 1, 4, Gate::LAST)
DELTA_CHUNKS(Rdna3, 128_64_3, 128, 64, 3, 4, Gate::FIRST)
DELTA_WALK(Rdna3, 128, delta_walk, 256, 128, 128, 1, 4, 64)
DELTA_WALK(Rdna3, 128_64_3, delta_helped, 256, 128, 64, 3, 4, 32)
