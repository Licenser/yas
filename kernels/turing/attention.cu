// Attention over grouped heads for Turing: the kernels of every architecture, and the attention on its tensor cores.

#include "../turing.cuh"
#include "../attention.cuh"

ATTEND_GROUPS(Turing)
