// The kernels of an image encoder for RDNA 3 and RDNA 4: those of every architecture, and the attention by WMMA.

#include "../rdna3.cuh"
#include "../vision.cuh"
#include "../rdna3_vision.cuh"

ATTEND_PATCHES(Rdna3)
