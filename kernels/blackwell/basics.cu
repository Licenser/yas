// What a card does in a second or in a clock of its own, by itself: for `blackwell-profile` to set beside the times of the
// kernels that yas runs.

#include "../ada.cuh"
#include "../blackwell.cuh"

// Threads of a block that reads memory, and of one that computes.
constexpr int READERS = 256;
constexpr int COMPUTERS = 1024;

// Instructions a thread has under way that do not wait for each other, and how often it runs each: the crate's
// `COMPUTED`.
constexpr int CHAINS = 8;
constexpr int TURNS = 4096;

// Keeps the queue busy for `clocks` clocks, while the host queues what comes after.
extern "C" __global__ void __launch_bounds__(1) hold(long long clocks) {
    const long long start = clock64();
    while (clock64() - start < clocks) {
    }
}

// Launches without work: a plain one, one that starts while the kernel before it runs, and one in clusters.
extern "C" __global__ void __launch_bounds__(READERS) nothing() {}

extern "C" __global__ void __launch_bounds__(READERS) nothing_ahead() {
    Blackwell::start_dependents();
    Blackwell::wait_for_previous();
}

extern "C" __global__ void __launch_bounds__(READERS) nothing_in_cluster() {
    Blackwell::cluster_arrive();
    Blackwell::cluster_wait();
}

// 16 bytes from global memory, by the L1 or past it.
template <bool PAST_L1>
__device__ __forceinline__ uint4 loaded(const uint4* at) {
    uint4 v;
    if constexpr (PAST_L1) {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(at));
    } else {
        asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(at));
    }
    return v;
}

// Block b reads `each` runs of 16 bytes from run `b * each` of `from` on, `rounds` times.
template <bool PAST_L1>
__device__ __forceinline__ void read_runs(const uint4* from, int each, int rounds, uint32_t* found) {
    const uint4* mine = from + static_cast<size_t>(blockIdx.x) * each;
    uint32_t sum = 0;
#pragma unroll 1
    for (int round = 0; round < rounds; ++round) {
#pragma unroll 4
        for (int i = threadIdx.x; i < each; i += blockDim.x) {
            const uint4 v = loaded<PAST_L1>(mine + i);
            sum |= v.x | v.y | v.z | v.w;
        }
    }
    // The memory holds zeros.
    if (sum != 0) {
        *found = sum;
    }
}

extern "C" __global__ void __launch_bounds__(READERS)
    read_by_l1(const uint4* from, int each, int rounds, uint32_t* found) {
    read_runs<false>(from, each, rounds, found);
}

extern "C" __global__ void __launch_bounds__(READERS)
    read_past_l1(const uint4* from, int each, int rounds, uint32_t* found) {
    read_runs<true>(from, each, rounds, found);
}

// One thread: `before` loads and then `steps`, each from where the one before it says and the first from where the last
// launch ended; `told` gets the clocks of the `steps` and where they end.
extern "C" __global__ void __launch_bounds__(1) chase(const uint4* next, int before, int steps, long long* told) {
    uint32_t at = told[1];
#pragma unroll 1
    for (int step = 0; step < before; ++step) {
        at = loaded<true>(next + at).x;
    }
    const long long start = clock64();
#pragma unroll 8
    for (int step = 0; step < steps; ++step) {
        at = loaded<true>(next + at).x;
    }
    told[0] = clock64() - start;
    told[1] = at;
}

// 16 bytes a thread of a block.
__shared__ uint4 beside[COMPUTERS];

// The instructions that `computes` counts, each on a thread's own value `v`, which the next one takes.
struct Chained {
    uint32_t v;
    __device__ __forceinline__ void begin(int chain) { v = threadIdx.x + chain; }
    __device__ __forceinline__ uint32_t end() const { return v; }
};
// Adds the last two sums, so that no two adds are one.
struct Add {
    uint32_t v, last;
    __device__ __forceinline__ void begin(int chain) { v = last = threadIdx.x + chain; }
    __device__ __forceinline__ void once(uint32_t, uint32_t) {
        uint32_t sum;
        asm volatile("add.u32 %0, %1, %2;" : "=r"(sum) : "r"(v), "r"(last));
        last = v, v = sum;
    }
    __device__ __forceinline__ uint32_t end() const { return v; }
};
struct MultiplyAdd : Chained {
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) {
        asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(v) : "r"(a), "r"(b));
    }
};
struct Logic : Chained {
    // (v & a) ^ b
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) {
        asm volatile("lop3.b32 %0, %0, %1, %2, 0x6a;" : "+r"(v) : "r"(a), "r"(b));
    }
};
struct Dot : Chained {
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) {
        asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(v) : "r"(a), "r"(b));
    }
};
struct FloatMultiplyAdd {
    float v;
    __device__ __forceinline__ void begin(int chain) { v = threadIdx.x + chain; }
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) {
        asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(v) : "f"(__uint_as_float(a)), "f"(__uint_as_float(b)));
    }
    __device__ __forceinline__ uint32_t end() const { return __float_as_uint(v); }
};
struct Shuffle : Chained {
    __device__ __forceinline__ void once(uint32_t a, uint32_t) {
        asm volatile("shfl.sync.idx.b32 %0, %0, %1, 31, 0xffffffff;" : "+r"(v) : "r"(a));
    }
};

// Loads from shared memory that holds zeros, which each adds to the address of the next.
struct SharedLoad : Chained {
    __device__ __forceinline__ void begin(int chain) {
        v = Blackwell::shared_address(beside + (threadIdx.x + 32 * chain) % COMPUTERS);
    }
    __device__ __forceinline__ void once(uint32_t, uint32_t) {
        uint4 x;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(v));
        v += x.x;
    }
};
struct Fragments : SharedLoad {
    __device__ __forceinline__ void once(uint32_t, uint32_t) {
        uint32_t x[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(v));
        v += x[0];
    }
};

// Int8 products of the sums of the last ones, in the registers that hold them.
struct Int8Sums {
    int c[4];
    __device__ __forceinline__ void begin(int chain) { c[0] = c[1] = c[2] = c[3] = threadIdx.x + chain; }
    __device__ __forceinline__ uint32_t end() const { return c[0] ^ c[1] ^ c[2] ^ c[3]; }
};
struct Int8Products32 : Int8Sums {
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) {
        const uint32_t from[4] = {uint32_t(c[0]), uint32_t(c[1]), uint32_t(c[2]), uint32_t(c[3])};
        Blackwell::mma_k32(c, from, {a, b});
    }
};
struct Int8Products16 : Int8Sums {
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) {
        const uint32_t from[4] = {uint32_t(c[0]), uint32_t(c[1]), uint32_t(c[2]), uint32_t(c[3])};
        Blackwell::mma_k16(c, from, {a, b});
    }
};
struct FloatSums {
    float c[4];
    __device__ __forceinline__ void begin(int chain) { c[0] = c[1] = c[2] = c[3] = chain; }
    __device__ __forceinline__ uint32_t end() const { return __float_as_uint(c[0] + c[1] + c[2] + c[3]); }
};
struct HalfProducts : FloatSums {
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) { Blackwell::mma_f16(c, {a, b, a, b}, a, b); }
};
struct HalfProductsInHalf {
    uint32_t c[2];
    __device__ __forceinline__ void begin(int chain) { c[0] = c[1] = chain; }
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) { Blackwell::mma_f16_in_half(c, {a, b, a, b}, a, b); }
    __device__ __forceinline__ uint32_t end() const { return c[0] ^ c[1]; }
};
struct Fp8Products : FloatSums {
    __device__ __forceinline__ void once(uint32_t a, uint32_t b) { Ada::mma_fp8(c, {a, b, a, b}, a, b); }
};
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

// The clocks in which the threads of a block run `Instruction` CHAINS * TURNS times each, into the block's of `clocks`, and
// what each thread computed, into `kept`. `zero` is 0.
template <typename Instruction>
__device__ __forceinline__ void computes(uint32_t a, uint32_t b, uint32_t zero, long long* clocks, uint32_t* kept) {
    beside[threadIdx.x] = make_uint4(zero, zero, zero, zero);
    Instruction chains[CHAINS];
#pragma unroll
    for (int chain = 0; chain < CHAINS; ++chain) {
        chains[chain].begin(chain);
    }
    __syncthreads();
    const long long start = clock64();
#pragma unroll 8
    for (int turn = 0; turn < TURNS; ++turn) {
#pragma unroll
        for (int chain = 0; chain < CHAINS; ++chain) {
            chains[chain].once(a, b);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        clocks[blockIdx.x] = clock64() - start;
    }
    uint32_t all = 0;
#pragma unroll
    for (int chain = 0; chain < CHAINS; ++chain) {
        all ^= chains[chain].end();
    }
    kept[blockIdx.x * COMPUTERS + threadIdx.x] = all;
}

#define COMPUTES(NAME, INSTRUCTION)                                                                                \
    extern "C" __global__ void __launch_bounds__(COMPUTERS)                                                       \
        NAME(uint32_t a, uint32_t b, uint32_t zero, long long* clocks, uint32_t* kept) {                           \
        computes<INSTRUCTION>(a, b, zero, clocks, kept);                                                           \
    }

COMPUTES(adds, Add)
COMPUTES(multiplies_and_adds, MultiplyAdd)
COMPUTES(logic, Logic)
COMPUTES(dots, Dot)
COMPUTES(multiplies_and_adds_floats, FloatMultiplyAdd)
COMPUTES(shuffles, Shuffle)
COMPUTES(loads_shared, SharedLoad)
COMPUTES(loads_fragments, Fragments)
COMPUTES(multiplies_int8_by_32, Int8Products32)
COMPUTES(multiplies_int8_by_16, Int8Products16)
COMPUTES(multiplies_halves, HalfProducts)
COMPUTES(multiplies_halves_in_half, HalfProductsInHalf)
COMPUTES(multiplies_fp8, Fp8Products)
COMPUTES(multiplies_mxfp8, Mxfp8Products)
COMPUTES(multiplies_mxfp4, Mxfp4Products)

// Bytes of the largest tile that a block of `stage_*` copies, and the tiles it holds.
constexpr int STAGED_BYTES = 16 << 10;
constexpr int STAGED = 2;

__shared__ uint4 staged[STAGED][STAGED_BYTES / 16];
__shared__ uint64_t arrived[STAGED];

// Block b copies `tiles` tiles of `bytes` bytes from tile `b * tiles` of `from` on into shared memory, a tile ahead: by
// one bulk copy each, or by the threads' own copies of 16 bytes.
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

extern "C" __global__ void __launch_bounds__(READERS)
    stage_by_threads(const uint8_t* from, int bytes, int tiles) {
    const uint8_t* mine = from + static_cast<size_t>(blockIdx.x) * tiles * bytes;
#pragma unroll 1
    for (int n = 0; n < tiles; ++n) {
#pragma unroll 1
        for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) {
            Blackwell::copy_16(&staged[n % STAGED][i], mine + static_cast<size_t>(n) * bytes + 16 * i, 16);
        }
        Blackwell::copies_grouped();
        Blackwell::copies_pending<STAGED - 1>();
        __syncthreads();
    }
    Blackwell::copies_landed();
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
