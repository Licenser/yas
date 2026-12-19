// The gated delta net's kernels for Ampere: those of every architecture, and the chunked form on its tensor cores.

#include "../ampere.cuh"
#include "../delta.cuh"

DELTA_CHUNKS(Ampere, 128, 128, 128, 1, 4, Gate::LAST)
