// The sizes that builds of the kernels for `yas profile --thorough` change, for a run on a card to time them beside
// those that yas runs.

#pragma once

// Which build this is: 0 the one that yas runs, and others with the sizes that `src/backend/sizes.rs` lists, of which a
// kernel goes by at most one.
#ifndef SIZES
#define SIZES 0
#endif

// `OWN` in the build that yas runs, and in each other the size that it tries.
template <int OWN, int FIRST, int SECOND = OWN, int THIRD = OWN>
constexpr int SIZED = SIZES == 1 ? FIRST : SIZES == 2 ? SECOND : SIZES == 3 ? THIRD : OWN;
