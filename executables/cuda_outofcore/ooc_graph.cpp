#include "ooc_graph.h"

#include <chrono>
#include <iostream>

#include "common/graph_buckets.h"
#include "ooc_cuda.h"

namespace ooc
{

namespace
{

/** Smallest sizes of the switches: below them a body of its own is not worth it. */
constexpr unsigned int kSmallestCullBucket = 64;
constexpr unsigned int kSmallestDrawBucket = 16;

/** BFS, then the sort and the occlusion sized by the visible count. */
cudaGraphExec_t buildCull(const GraphInputs& in, cudaStream_t stream)
{
    using namespace cudagraph;
    const GpuResources& gpu = *in.gpu;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaGraphCreate(&graph, 0), "graph");
    try {
        const Nodes traversed = capture(stream, graph, {}, [&] {
            traverseOctree(gpu, in.oneOnHost, stream);
            if (in.source.cullProxies) resetProxyLists(gpu, stream);
        });
        addBucketSwitch(stream, graph, traversed, gpu.visibleBlockCount.get(), kSmallestCullBucket,
                        static_cast<unsigned int>(gpu.maxVisibleBlocks), [&](unsigned int size) {
            cullByOcclusion(gpu, in.method, in.hiz, size, stream);
        });
        if (in.source.cullProxies && gpu.maxLodNodes > 0)
            addBucketSwitch(stream, graph, traversed, gpu.lodNodeCount.get(), kSmallestCullBucket,
                            static_cast<unsigned int>(gpu.maxLodNodes), [&](unsigned int size) {
                cullProxies(gpu, in.hiz, size, stream);
            });
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    } catch (...) {
        cudaGraphDestroy(graph);
        throw;
    }
    cudaGraphDestroy(graph);
    return exec;
}

/** Counters, then the raster sized by the filtered count next to the LOD raster, then the second phase. */
cudaGraphExec_t buildDraw(const GraphInputs& in, cudaStream_t stream)
{
    using namespace cudagraph;
    const GpuResources& gpu = *in.gpu;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaGraphCreate(&graph, 0), "graph");
    try {
        const Nodes reset = capture(stream, graph, {}, [&] { resetDrawCounters(gpu, in.source, stream); });
        // Parallel branch: the proxies do not wait for the sizes of the streamed blocks.
        Nodes drawn = reset;
        if (gpu.maxLodNodes > 0)
            drawn = addBucketSwitch(stream, graph, reset, (in.source.cullProxies ? gpu.lodDrawnCount : gpu.lodNodeCount).get(), kSmallestDrawBucket,
                                    static_cast<unsigned int>(gpu.maxLodNodes), [&](unsigned int size) {
                rasterizeLod(gpu, in.source, size, in.visibility, stream);
            });
        const unsigned int maxBlocks = static_cast<unsigned int>(gpu.maxVisibleBlocks);
        const Nodes blocks = addBucketSwitch(stream, graph, reset, gpu.filteredCount.get(), kSmallestDrawBucket,
                                             maxBlocks, [&](unsigned int size) {
            rasterizeBlocks(gpu, in.source, size, in.visibility, stream);
        });
        drawn.insert(drawn.end(), blocks.begin(), blocks.end());
        if (in.source.nearTiles)
            drawn = capture(stream, graph, drawn, [&] { rasterizeNear(gpu, in.source, in.visibility, stream); });
        if (in.method == OocOcclusionMethod::HIZ_TWO_PHASE && in.hiz.texture != 0) {
            const Nodes hizReady = capture(stream, graph, drawn, [&] {
                beginSecondPhase(gpu, in.hiz, in.visibility, stream);
            });
            const Nodes blocksAdded = addBucketSwitch(stream, graph, hizReady, gpu.rejectedCount.get(), kSmallestDrawBucket,
                                                      maxBlocks, [&](unsigned int size) {
                testRejected(gpu, in.hiz, size, stream);
                rasterizeBlocks(gpu, in.source, size, in.visibility, stream);
                rasterizeNear(gpu, in.source, in.visibility, stream);
            });
            // After the blocks and not next to them: both use the list of near spheres.
            if (in.source.cullProxies && gpu.maxLodNodes > 0)
                addBucketSwitch(stream, graph, blocksAdded, gpu.lodRejectedCount.get(), kSmallestDrawBucket,
                                static_cast<unsigned int>(gpu.maxLodNodes), [&](unsigned int size) {
                    testRejectedProxies(gpu, in.hiz, size, stream);
                    rasterizeLod(gpu, in.source, size, in.visibility, stream);
                    rasterizeNear(gpu, in.source, in.visibility, stream);
                });
        }
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    } catch (...) {
        cudaGraphDestroy(graph);
        throw;
    }
    cudaGraphDestroy(graph);
    return exec;
}

} // namespace

bool FrameGraphs::build(const GraphInputs& inputs)
{
    reset();
    const auto start = std::chrono::steady_clock::now();
    cudaStream_t stream = nullptr;
    try {
        cudagraph::check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        m_cull = buildCull(inputs, stream);
        m_draw = buildDraw(inputs, stream);
        cudagraph::check(cudaGetLastError(), "capture");
    } catch (const std::exception& e) {
        std::cerr << "[OOC] CUDA graph not built: " << e.what() << std::endl;
        cudaGetLastError();
        reset();
    }
    if (stream) cudaStreamDestroy(stream);
    m_buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (valid()) std::cout << "[OOC] CUDA graphs built in " << m_buildMs << " ms" << std::endl;
    return valid();
}

void FrameGraphs::reset()
{
    if (m_cull) cudaGraphExecDestroy(m_cull);
    if (m_draw) cudaGraphExecDestroy(m_draw);
    m_cull = m_draw = nullptr;
}

void FrameGraphs::launchCull(cudaStream_t stream) const
{
    cudaCheck(cudaGraphLaunch(m_cull, stream), "cull graph launch");
}

void FrameGraphs::launchDraw(cudaStream_t stream) const
{
    cudaCheck(cudaGraphLaunch(m_draw, stream), "draw graph launch");
}

} // namespace ooc
