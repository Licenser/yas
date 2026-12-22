// Attention over grouped heads for Ampere: the kernels of every architecture, and the attention on its tensor cores.

#include "../ampere.cuh"
#include "../attention.cuh"

ATTEND_GROUPS(Ampere)
