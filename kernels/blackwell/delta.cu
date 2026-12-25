// The gated delta net's kernels for Blackwell: those of every architecture, and the chunked form on its tensor cores.

#include "../blackwell.cuh"
#include "../delta.cuh"

DELTA_CHUNKS(Blackwell, 128, 128, 128, 1, 4, Gate::LAST)
DELTA_CHUNKS(Blackwell, 128_64_3, 128, 64, 3, 4, Gate::FIRST)
DELTA_WALK(Blackwell, 128, delta_walk, 256, 128, 128, 1, 4, 64)
DELTA_WALK(Blackwell, 128_64_3, delta_helped, 256, 128, 64, 3, 4, 32)
