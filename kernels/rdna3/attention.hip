// Attention over grouped heads for RDNA 3 and RDNA 4: the kernels of every architecture, and the attention by WMMA.

#include "../rdna3.cuh"
#include "../attention.cuh"
#include "../rdna3_attention.cuh"

ATTEND(Rdna3)
