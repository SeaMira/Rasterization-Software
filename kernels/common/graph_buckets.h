/**
 * @file graph_buckets.h
 * @brief Helpers to build CUDA graphs whose sizes depend on a count that lives on the device.
 *
 * Several stages (CUB sorts, launches) need an item count that the previous stage produced.
 * Reading it on the host costs a synchronization, so a graph holds the stage once per size
 * "bucket" (powers of two, the last one is the capacity) and a one-thread kernel chooses the
 * bucket that fits with a conditional "switch" node. The unused tail of a bucket is the
 * caller's business (padding that sorts last, or kernels that read the real count).
 *
 * Both CUDA pipelines (binning and out-of-core) use this. Needs separable compilation: the
 * kernel calls cudaGraphSetConditional, which lives in the device runtime.
 */

#ifndef GRAPH_BUCKETS_H
#define GRAPH_BUCKETS_H

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace cudagraph
{

#ifdef __CUDACC__
#define CUDAGRAPH_HD __host__ __device__
#else
#define CUDAGRAPH_HD
#endif

/** Items held by bucket i: first, 2 * first, ... and the capacity for the last one. */
CUDAGRAPH_HD inline unsigned int bucketSize(unsigned int first, unsigned int i, unsigned int capacity)
{
    const unsigned long long size = static_cast<unsigned long long>(first) << i;
    return size < capacity ? static_cast<unsigned int>(size) : capacity;
}

/** Buckets needed to cover 1..capacity items. */
inline unsigned int bucketCount(unsigned int first, unsigned int capacity)
{
    unsigned int n = 1;
    while (bucketSize(first, n - 1, capacity) < capacity) ++n;
    return n;
}

/**
 * One thread: sets the switch to the smallest bucket that holds min(*count, capacity) items,
 * and to @p buckets (no body runs) when there are none.
 */
void launchSelectBucket(const unsigned int* d_count, unsigned int first, unsigned int capacity,
                        unsigned int buckets, cudaGraphConditionalHandle handle, cudaStream_t stream);

/**
 * Whether to start with the graph: --cuda-graph (on) or --cuda-graph 0 (off) on the command
 * line, else RS_CUDA_GRAPH=1 or 0, else @p byDefault.
 */
inline bool requested(int argc, char** argv, bool byDefault)
{
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--cuda-graph") == 0)
            return i + 1 >= argc || std::strcmp(argv[i + 1], "0") != 0;
    const char* env = std::getenv("RS_CUDA_GRAPH");
    return env && *env ? std::strcmp(env, "0") != 0 : byDefault;
}

using Nodes = std::vector<cudaGraphNode_t>;

inline void check(cudaError_t error, const char* what)
{
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

/**
 * Captures what @p queueWork queues on @p stream into @p graph, after the nodes @p after.
 * @return the nodes the next stage must depend on.
 */
template <class Work>
Nodes capture(cudaStream_t stream, cudaGraph_t graph, const Nodes& after, Work&& queueWork)
{
    check(cudaStreamBeginCaptureToGraph(stream, graph, after.data(), nullptr, after.size(),
                                        cudaStreamCaptureModeThreadLocal), "begin capture");
    try {
        queueWork();
    } catch (...) {
        cudaGraph_t dropped = nullptr;
        cudaStreamEndCapture(stream, &dropped);
        throw;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t capturing = nullptr;
    const cudaGraphNode_t* tail = nullptr;
    size_t count = 0;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &capturing, &tail, nullptr, &count), "capture info");
    Nodes last(tail, tail + count);
    cudaGraph_t same = nullptr;
    check(cudaStreamEndCapture(stream, &same), "end capture");
    return last;
}

/**
 * Adds a switch node after @p after that runs @p body(size) for the bucket holding
 * min(*d_count, capacity) items, and nothing for zero items.
 * @return the node the next stage must depend on.
 */
template <class Body>
Nodes addBucketSwitch(cudaStream_t stream, cudaGraph_t graph, const Nodes& after,
                      const unsigned int* d_count, unsigned int first, unsigned int capacity, Body&& body)
{
    const unsigned int buckets = bucketCount(first, capacity);
    cudaGraphConditionalHandle handle;
    // Default value: out of range, so a launch that is not told otherwise runs no body.
    check(cudaGraphConditionalHandleCreate(&handle, graph, buckets, cudaGraphCondAssignDefault),
          "conditional handle");
    const Nodes selected = capture(stream, graph, after, [&] {
        launchSelectBucket(d_count, first, capacity, buckets, handle, stream);
    });

    cudaGraphNodeParams params = {};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeSwitch;
    params.conditional.size = buckets;
    cudaGraphNode_t node = nullptr;
    check(cudaGraphAddNode(&node, graph, selected.data(), nullptr, selected.size(), &params), "switch node");

    for (unsigned int b = 0; b < buckets; ++b)
        capture(stream, params.conditional.phGraph_out[b], {}, [&] { body(bucketSize(first, b, capacity)); });
    return {node};
}

} // namespace cudagraph

#endif // GRAPH_BUCKETS_H
