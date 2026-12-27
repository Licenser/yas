// The primitives in the instructions of compute capability 8.9: Ampere's.

#pragma once

#include "ampere.cuh"

struct Ada : Ampere {};

static_assert(Architecture<Ada>);
