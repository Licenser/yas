// Attention over grouped heads for Blackwell: the kernels of every architecture, the attention on its tensor cores, and
// that in clusters of blocks.

#include "../blackwell.cuh"
#include "../attention.cuh"
#include "../cluster_attention.cuh"

ATTEND(Blackwell)
ATTEND_TOGETHER(Blackwell)
