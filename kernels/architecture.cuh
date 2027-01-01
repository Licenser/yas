// The primitives the tensor-core kernels are written in; each architecture provides them in its own instructions.

#pragma once

#include <concepts>
#include <cstdint>

#include "fp8.cuh"

// An architecture: the shape of a block's tiles, how a block copies tiles into shared memory, how it loads
// fragments of them and multiplies those on the tensor cores, and how a kernel stands to the one queued before it.
template <typename Arch>
concept Architecture = requires(void* to, const void* from, int bytes, uint32_t (&fragment)[4], int (&c)[4],
                                float (&f)[4], uint32_t (&halves)[2], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                uint32_t word) {
    // Rows of a matrix a block multiplies, and the tiles a block's copies run ahead of its products.
    { Arch::ROWS } -> std::convertible_to<int>;
    { Arch::STAGES } -> std::convertible_to<int>;
    // Whether a block's threads read a tile of int8 levels 16 bytes a turn, a warp taking neighbouring ones.
    { Arch::CHUNKED_LEVELS } -> std::convertible_to<bool>;
    // The bytes of shared memory that the blocks beside each other on a multiprocessor have together.
    { Arch::SHARED_MEMORY } -> std::convertible_to<int>;
    // Tile loads into shared memory: 16 bytes cached in L2 alone, zeros where `bytes` is 0; 8 bytes cached in L1 too.
    Arch::copy_16(to, from, bytes);
    Arch::copy_8(to, from);
    // A thread's copies: closing a group, waiting for all but the last groups, waiting for all.
    Arch::copies_grouped();
    Arch::template copies_pending<0>();
    Arch::copies_landed();
    // Four 8 x 8 tiles of 16-bit values from shared memory as fragments, as stored and transposed.
    Arch::ldmatrix_x4(fragment, from);
    Arch::ldmatrix_x4_trans(fragment, from);
    // Fragment products: int8 16 x 32 by 32 x 8 and 16 x 16 by 16 x 8 into C, f16 16 x 16 by 16 x 8 added to C.
    Arch::mma_k32(c, a, b);
    Arch::mma_k16(c, a, b);
    Arch::mma_f16(f, a, word, word);
    // The last with C in f16: rows g and g + 8, two columns a register.
    Arch::mma_f16_in_half(halves, a, word, word);
    // A kernel in a row of launches: letting the kernels launched as its dependents start, and waiting until what
    // the kernels queued before it wrote can be read.
    Arch::start_dependents();
    Arch::wait_for_previous();
    // Asking the L2 for the 128 bytes of weights around an address.
    Arch::prefetch(from);
    // The conversions of 8-bit floats.
    requires E4m3Conversions<typename Arch::E4m3>;
};

// An architecture whose warps hold the products' operands and sums as fragments; another has engines of its own for some.
template <typename Arch>
concept ByFragments = Architecture<Arch> && !requires { requires Arch::WHOLE_ROWS; };
