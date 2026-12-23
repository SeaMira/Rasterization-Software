/**
 * @file binning_graph.cu
 * @brief Construction of the binning graph (see binning_graph.cuh).
 */

#include <cstddef>
#include <cstdio>
#include <stdexcept>

#include <device_launch_parameters.h>

#include "common/graph_buckets.h"
#include "binning_graph.cuh"
#include "raster_kernels.cuh"
#include "render/profiling_sm.cuh"

namespace {

/** The smallest bucket: below it the sort is not worth a body of its own. */
constexpr unsigned int kSmallestBucket = 1u << 12;

/** Fills [pairs, size) with pairs of the tile past the last one, which sort to the end. */
__global__ void padPairsKernel(const BinningCounters* __restrict__ counters,
                               unsigned long long* __restrict__ pairs, unsigned int size,
                               unsigned int invalidTile)
{
    PF_SM_KERNEL();
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size || idx < counters->pairs) return;
    pairs[idx] = (unsigned long long)invalidTile << 32;
}

void addType(cudaGraph_t graph, cudaStream_t stream, const BinningGraphKey& key, BinningResources* r,
             const cudagraph::Nodes& cleared)
{
    using namespace cudagraph;
    const Nodes classified = capture(stream, graph, cleared, [&] {
        launchClassify(r, key.spheres, key.cylinders, stream);
    });
    // Parallel branch: the small primitives, sized for all of them (the kernel stops at its count).
    capture(stream, graph, classified, [&] {
        launchSmallRasterIndirect(r, key.spheres, key.cylinders, key.visibility, key.caps, stream);
    });

    // The pair count decides the bucket; the sort and everything after it run inside it.
    const unsigned int* d_pairs = reinterpret_cast<const unsigned int*>(
        reinterpret_cast<const char*>(r->d_counters) + offsetof(BinningCounters, pairs));
    addBucketSwitch(stream, graph, classified, d_pairs, kSmallestBucket, r->pairCapacity, [&](unsigned int size) {
        const unsigned int threads = 256;
        padPairsKernel<<<(size + threads - 1) / threads, threads, 0, stream>>>(
            r->d_counters, r->d_pairs, size, 1u << r->tileBits);
        launchTiledStages(r, size, true, key.spheres, key.cylinders, key.visibility, key.caps, stream);
    });
}

}  // namespace

cudaGraphExec_t buildBinningGraph(const BinningGraphKey& key)
{
    using namespace cudagraph;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    try {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        check(cudaGraphCreate(&graph, 0), "graph");
        const Nodes cleared = capture(stream, graph, {}, [&] {
            launchVisibilityClear(key.visibility, key.width, key.height, stream);
        });
        for (BinningResources* r : key.types)
            if (r) addType(graph, stream, key, r, cleared);
        check(cudaGetLastError(), "capture");
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    } catch (const std::exception& e) {
        fprintf(stderr, "[binning] CUDA graph not built: %s\n", e.what());
        cudaGetLastError();
        exec = nullptr;
    }
    if (graph) cudaGraphDestroy(graph);
    if (stream) cudaStreamDestroy(stream);
    return exec;
}
