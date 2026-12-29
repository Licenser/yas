// The kernels of the basic speeds for Blackwell: those of every architecture, and those of what its cards alone have.

#include "../ada.cuh"
#include "../blackwell.cuh"
#include "../basics.cuh"

BASICS(Blackwell)

// Launches without work: one that starts while the kernel before it runs, and one in clusters.
extern "C" __global__ void __launch_bounds__(READERS) nothing_ahead() {
    Blackwell::start_dependents();
    Blackwell::wait_for_previous();
}

extern "C" __global__ void __launch_bounds__(READERS) nothing_in_cluster() {
    Blackwell::cluster_arrive();
    Blackwell::cluster_wait();
}

struct Mxfp8Products : FloatSums {
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) {
        Blackwell::mma_mxfp8(c, {a, b, a, b}, a, b, b, 0, 0, b, 0, 0);
    }
};
struct Mxfp4Products : FloatSums {
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) {
        Blackwell::mma_mxfp4(c, {a, b, a, b}, a, b, b, 0, 0, b, 0, 0);
    }
};

COMPUTES(multiplies_fp8, Fp8Products<Ada>)
COMPUTES(multiplies_mxfp8, Mxfp8Products)
COMPUTES(multiplies_mxfp4, Mxfp4Products)

__shared__ uint64_t arrived[STAGED];

// Block b copies its tiles as `stage_by_threads` does, by one bulk copy each.
extern "C" __global__ void __launch_bounds__(READERS)
    stage_in_bulk(const uint8_t* from, int bytes, int tiles) {
    const uint8_t* mine = from + static_cast<size_t>(blockIdx.x) * tiles * bytes;
    const auto copy = [&](int n) {
        Blackwell::copy_in_bulk(reinterpret_cast<uint8_t*>(staged[n % STAGED]), mine + static_cast<size_t>(n) * bytes,
                                bytes, arrived + n % STAGED);
    };
    Blackwell::ready_copies(arrived, STAGED);
#pragma unroll 1
    for (int n = 0; n < min(tiles, STAGED); ++n) {
        copy(n);
    }
#pragma unroll 1
    for (int n = 0; n < tiles; ++n) {
        Blackwell::await_copy(arrived + n % STAGED, n / STAGED);
        __syncthreads();
        if (n + STAGED < tiles) {
            copy(n + STAGED);
        }
    }
}

// The clocks in which a cluster waits for all its blocks `rounds` times, into `clocks` for each of them.
extern "C" __global__ void __launch_bounds__(READERS) cluster_waits(int rounds, long long* clocks) {
    const long long start = clock64();
#pragma unroll 1
    for (int round = 0; round < rounds; ++round) {
        Blackwell::cluster_arrive();
        Blackwell::cluster_wait();
    }
    if (threadIdx.x == 0) {
        clocks[blockIdx.y * gridDim.x + blockIdx.x] = clock64() - start;
    }
}

// The clocks in which each thread of a cluster's blocks loads 16 bytes `rounds` times, a multiple of CHAINS, from the shared
// memory of the next block, CHAINS of them at a time, into `clocks` for each block. The memory holds zeros, which each
// load adds to the address of a later one.
extern "C" __global__ void __launch_bounds__(READERS) cluster_reads(int rounds, long long* clocks) {
    beside[threadIdx.x] = make_uint4(0, 0, 0, 0);
    const uint4* there[CHAINS];
#pragma unroll
    for (int chain = 0; chain < CHAINS; ++chain) {
        there[chain] = Blackwell::of_block(beside + (threadIdx.x + 32 * chain) % READERS, (blockIdx.x + 1) % gridDim.x);
    }
    Blackwell::cluster_arrive();
    Blackwell::cluster_wait();
    uint32_t found = 0;
    const long long start = clock64();
#pragma unroll 1
    for (int round = 0; round < rounds; round += CHAINS) {
#pragma unroll
        for (int chain = 0; chain < CHAINS; ++chain) {
            uint4 v;
            asm volatile("ld.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(there[chain]));
            there[chain] += v.x;
            found |= v.x;
        }
    }
    if (found != 0) {
        clocks[0] = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        clocks[blockIdx.y * gridDim.x + blockIdx.x] = clock64() - start;
    }
    // The next block's memory lasts until all have read.
    Blackwell::cluster_arrive();
    Blackwell::cluster_wait();
}
