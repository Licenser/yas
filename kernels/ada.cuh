// The primitives in the instructions of compute capability 8.9: Ampere's, and the conversions of 8-bit floats.

#pragma once

#include "ampere.cuh"

struct Ada : Ampere {
    using E4m3 = E4m3InHardware;
};

static_assert(Architecture<Ada>);
