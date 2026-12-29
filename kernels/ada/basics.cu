// The kernel that counts Ada's products of 8-bit floats, beside those of the basic speeds that it shares with Ampere.

#include "../ada.cuh"
#include "../basics.cuh"

COMPUTES(multiplies_fp8, Fp8Products<Ada>)
