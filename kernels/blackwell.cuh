// The primitives in the instructions of compute capability 12.0: those of 8.0 on.

#pragma once

#include "ampere.cuh"

// TODO: time Ampere's rows, stages and chunked levels on a Blackwell card.
struct Blackwell : Ampere {};

static_assert(Architecture<Blackwell>);
