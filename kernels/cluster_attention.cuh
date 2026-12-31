// Attention over grouped heads by clusters of blocks, for the architectures that have them.
//
// The merge of a head's slices from the shared memory of the blocks that hold them derives from Aether's
// `attn_window.cuh`, under the MIT licences in `third_party/aether/LICENSE` and `third_party/basalt/LICENSE`.

#pragma once

#include <cstddef>
#include <cstdint>

#include "architecture.cuh"
#include "attention.cuh"

// The parts of a head that a warp merges, one a lane.
constexpr int PARTS_TOGETHER = 32;

// Cluster (key head, LIST_QUERIES queries of a token) of `gridDim.x` blocks: attend_lists_few and the merge_groups
// after it, or where `part` is not 0 attend_lists with parts of as many rows and that, to their bits. A block takes
// `run` parts of at most PARTS_TOGETHER in all, and keeps their outputs in shared memory behind its tiles; then the
// warps of the cluster share out the heads, 32 values each, and merge the parts of these from the blocks that hold
// them.
template <Architecture Arch, typename Heads>
__device__ __forceinline__ void attend_lists_together(const __half* queries, Heads keys, Heads values,
                                                      const float* gates, int gate_stride, int gate_offset,
                                                      Written out, uint8_t* rows, int heads, int kv_heads, int start,
                                                      float scale, int part, int splits, int run,
                                                      const unsigned* blocks, const int* counts, int slots,
                                                      int block_rows) {
    constexpr int SLOT = GROUP_DIM + 2, GROUPS = GROUP_DIM / 32;
    static_assert(fit_beside<Arch>(3, 2 * GROUP_KEYS), "a tile of keys and one of values before the outputs");
    extern __shared__ __align__(16) uint16_t list_tiles[];
    float* kept = reinterpret_cast<float*>(list_tiles + 2 * GROUP_KEYS * GROUP_DIM);
    Arch::follow();
    attend_lists_block<Arch, Heads, true, true>(queries, keys, values, gates, gate_stride, gate_offset, out, heads,
                                                kv_heads, start, scale, kept, part, splits, run, blocks, counts,
                                                slots, block_rows);
    // The heads that the cluster holds, and their parts.
    const int group = heads / kv_heads, each = (group + LIST_QUERIES - 1) / LIST_QUERIES;
    const int unit = gridDim.z - 1 - blockIdx.z, token = unit / each, query = unit % each * LIST_QUERIES;
    const int first_head = blockIdx.y * group + query, held = min(group - query, LIST_QUERIES);
    const int picked = picks_of(token, start + token, counts, slots, block_rows);
    const int seen = rows_of(start + token, true, picked, block_rows);
    const bool alone = part == 0;
    part = alone ? part_alone(seen, splits) : part;
    const int used = (seen + part - 1) / part, cols = heads * GROUP_DIM;
    const bool done = alone && used == 1;
    // TODO: time a release of shared memory alone, as Aether's: this one waits for the writes to global memory too.
    Arch::cluster_arrive();
    Arch::cluster_wait();
    const int lane = threadIdx.x % 32, warps = blockDim.x / 32, all_warps = gridDim.x * warps;
    for (int i = blockIdx.x * warps + threadIdx.x / 32; i < held * GROUPS; i += all_warps) {
        const int r = i / GROUPS, d = i % GROUPS * 32 + lane;
        const size_t at = static_cast<size_t>(token) * heads + first_head + r, to = at * GROUP_DIM + d;
        // A single part's output is written.
        if (done && rows == nullptr) {
            break;
        }
        float value;
        if (done) {
            value = static_cast<const float*>(out.at)[to];
        } else {
            const float gate = gates != nullptr ? gates[at * gate_stride + gate_offset + d] : 0.0f;
            const auto slot_of = [&](int z) {
                return Arch::of_block(kept + (z % run * LIST_QUERIES + r) * SLOT, z / run);
            };
            // Lane z has the maximum and the sum of part z; all have the part's output for their own value.
            float own_most = -INFINITY, own_sum = 0.0f, outputs[PARTS_TOGETHER];
            if (lane < used) {
                const float* slot = slot_of(lane);
                own_most = slot[0];
                own_sum = slot[1];
            }
#pragma unroll
            for (int z = 0; z < PARTS_TOGETHER; z++) {
                outputs[z] = z < used ? slot_of(z)[2 + d] : 0.0f;
            }
            const float own_weight = exp2f(own_most - warp_max(own_most));
            float total = 0.0f, sum = 0.0f;
#pragma unroll
            for (int z = 0; z < PARTS_TOGETHER; z++) {
                if (z < used) {
                    const float weight = __shfl_sync(0xffffffffu, own_weight, z);
                    total += weight * __shfl_sync(0xffffffffu, own_sum, z);
                    sum += weight * outputs[z];
                }
            }
            value = sum / total * (gates != nullptr ? sigmoid(gate) : 1.0f);
            out.put(to, value);
        }
        if (rows != nullptr) {
            round_group(value, rows + token * int8_row_bytes(cols), cols, (first_head + r) * GROUPS + d / 32, lane);
        }
    }
    // The others have read this block's shared memory.
    Arch::cluster_arrive();
    Arch::cluster_wait();
}

#define ATTEND_LISTS_TOGETHER_OF(Arch, name, Heads)                                                               \
    extern "C" __global__ void __launch_bounds__(32 * GROUP_WARPS, 2)                                             \
        name(const __half* queries, const Heads::Stored* keys, const Heads::Stored* values, const float* gates,   \
             int gate_stride, int gate_offset, Written out, uint8_t* rows, int heads, int kv_heads, int start,    \
             float scale, int part, int splits, int run, const unsigned* blocks, const int* counts, int slots,    \
             int block_rows) {                                                                                    \
        attend_lists_together<Arch>(queries, Heads{keys}, Heads{values}, gates, gate_stride, gate_offset, out,    \
                                    rows, heads, kv_heads, start, scale, part, splits, run, blocks, counts,       \
                                    slots, block_rows);                                                           \
    }

// The attention over rows in f16 and in 8 bits.
// TODO: merge the slices of attend_groups in a cluster too: only short passes over many rows split theirs.
#define ATTEND_TOGETHER(Arch)                                                                                     \
    ATTEND_LISTS_TOGETHER_OF(Arch, attend_lists_in_cluster, HalfHeads)                                            \
    ATTEND_LISTS_TOGETHER_OF(Arch, attend_lists_in_cluster_bytes, ByteHeads)
