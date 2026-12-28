// The kernels of an image encoder for Blackwell: those of every architecture, and the attention on its tensor cores.

#include "../blackwell.cuh"
#include "../vision.cuh"

ATTEND_PATCHES(Blackwell)
