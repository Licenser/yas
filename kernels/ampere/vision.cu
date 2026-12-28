// The kernels of an image encoder for Ampere: those of every architecture, and the attention on its tensor cores.

#include "../ampere.cuh"
#include "../vision.cuh"

ATTEND_PATCHES(Ampere)
