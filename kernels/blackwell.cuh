// The primitives in the instructions of compute capability 9.0 on: Ampere's, a kernel's start while the kernels queued
// before it still run, and requests to the L2.
//
// The last two derive from Aether's `pdl.hpp` and `exl3_kernels.cu`, which are Basalt's files, under the MIT licences
// in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#pragma once

#include "ampere.cuh"

// TODO: write the kernels listed in `kernels/ampere/` once for Blackwell too, as `forms!` writes the backend's forms.
// TODO: time Ampere's rows, stages and chunked levels on a Blackwell card.
// TODO: copy a tile into shared memory with one bulk copy (`cp.async.bulk`), as Aether's `dec_moe.cuh` does.
// TODO: behind a flag, as it changes the numbers: sum in f16 on the tensor cores, as Aether's `stq_pair_common.cuh`.
// TODO: behind that flag, multiply tokens rounded to FP8 with block scales, as Aether's `stq_prompt_mxfp8.cu` does.
// TODO: take `E4m3InHardware`, which 9.0 has too, once Ada's tests of it have passed on a card.
struct Blackwell : Ampere {
    // Lets the kernels launched as dependents of this one start once each of its blocks has asked for it or ended.
    __device__ __forceinline__ static void start_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }

    // Waits until the kernels queued before this one are done and what they wrote can be read. A kernel launched as
    // a dependent reads before it only what no kernel writes, and writes nothing.
    __device__ __forceinline__ static void wait_for_previous() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }

    // Asks the L2 for the 128 bytes around `from`.
    __device__ __forceinline__ static void prefetch(const void* from) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(from));
    }
};

static_assert(Architecture<Blackwell>);
