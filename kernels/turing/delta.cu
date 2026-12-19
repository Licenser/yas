// The gated delta net's kernels for Turing: those of every architecture, and the chunked form on its tensor cores.

#include "../turing.cuh"
#include "../delta.cuh"

DELTA_CHUNKS(Turing, 128, 128, 128, 1, 4, Gate::LAST)
DELTA_CHUNKS(Turing, 128_64_3, 128, 64, 3, 4, Gate::FIRST)
