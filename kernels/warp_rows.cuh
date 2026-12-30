// What the kernels that take a warp a row share: their blocks, the row of a warp, and the matrices of a launch.

#pragma once

// Threads in a block, a warp per row; the host launches blocks of `ROWS_PER_BLOCK` warps.
constexpr int THREADS = 256;

// Four blocks fit on a multiprocessor at 64 registers a thread, which keeps enough rows in flight.
#define FOUR_BLOCKS __launch_bounds__(THREADS, 4)

// The row this warp computes.
__device__ __forceinline__ int warp_row() {
    return blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
}

// Most matrices a launch of the grouped single-token kernels takes.
constexpr int MOST_MATRICES = 8;

// The matrices of a launch of the grouped single-token kernels, taken by value.
struct Matrices {
    const void* at[MOST_MATRICES];

    // Matrix `m`: selects keep the struct in the parameter bank, the assumption makes its loads global.
    __device__ __forceinline__ const void* pick(int m) const {
        const void* w = at[0];
#pragma unroll
        for (int i = 1; i < MOST_MATRICES; ++i) {
            w = i == m ? at[i] : w;
        }
        __builtin_assume(__isGlobal(w));
        return w;
    }
};
