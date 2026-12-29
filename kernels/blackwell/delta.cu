// The gated delta net's kernels for Blackwell: those of every architecture, the scan by a cluster of blocks, and the
// chunked form on its tensor cores.

#include "../blackwell.cuh"
#include "../cluster_delta.cuh"
#include "../delta.cuh"

DELTA_SCAN(delta_scan_in_cluster_128, 4 * 128, delta_scan_in_cluster<Blackwell, 128, 128, 1, 4, 4, Gate::LAST>)
DELTA_SCAN(delta_scan_in_cluster_128_64_3, 8 * 64, delta_scan_in_cluster<Blackwell, 128, 64, 3, 4, 8, Gate::FIRST>)

DELTA_CHUNKS(Blackwell, 128, 128, 128, 1, 4, Gate::LAST)
DELTA_CHUNKS(Blackwell, 128_64_3, 128, 64, 3, 4, Gate::FIRST)
DELTA_WALK(Blackwell, 128, delta_walk, 256, 128, 128, 1, 4, 64)
DELTA_WALK(Blackwell, 128_64_3, delta_helped, 256, 128, 64, 3, 4, 32)
