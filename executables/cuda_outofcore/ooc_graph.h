/**
 * @file ooc_graph.h
 * @brief The GPU part of an out-of-core frame as two CUDA graphs, without the host sync.
 *
 * The stream version waits after the octree BFS because the visible block count sizes the
 * radix sort and the launches that follow. In the graphs those sizes are device-side:
 *
 *   cull graph: BFS (all levels) -> switch on the visible count { depth sort if needed,
 *               depth + area, occlusion } with one body per power-of-two size
 *   (stream)    publishUploads: the render stream waits for the copy stream
 *   draw graph: reset counters -> switch on the filtered count { raster } in parallel with the
 *               LOD raster -> near spheres by tiles. With the two-phase HiZ, then: HiZ of that picture -> switch on the
 *               rejected count { test again, raster of what came into view }
 *
 * Streaming stays on the stream between the graphs, where its ordering guarantees are made
 * (see streaming_manager.h): the host still decides what to upload, and the graphs only run
 * what the stream version runs. A still camera launches the draw graph alone.
 *
 * The graphs hold raw pointers (buffers, visibility, HiZ texture): any change of them needs a
 * new build, which the renderer does after setScene and resize.
 */

#ifndef OOC_GRAPH_H
#define OOC_GRAPH_H

#include <cuda_runtime.h>

#include "ooc_frame_passes.h"

namespace ooc
{

/** What the graphs are built for. */
struct GraphInputs
{
    const GpuResources* gpu = nullptr;
    DrawSource source;
    OocOcclusionMethod method = OocOcclusionMethod::NONE;
    HizView hiz;
    int treeDepth = 0;  ///< Real depth of the hierarchy (deepest leaf; the root is 0)
    unsigned long long* visibility = nullptr;
    const unsigned int* oneOnHost = nullptr;  ///< Pinned memory holding 1 (see traverseOctree)
};

class FrameGraphs
{
public:
    FrameGraphs() = default;
    ~FrameGraphs() { reset(); }
    FrameGraphs(const FrameGraphs&) = delete;
    FrameGraphs& operator=(const FrameGraphs&) = delete;

    /** The GPU must be idle when this replaces graphs. @return false (reason printed) if not built. */
    bool build(const GraphInputs& inputs);
    void reset();
    bool valid() const { return m_cull && m_draw; }
    double buildMs() const { return m_buildMs; }

    /** Frustum culling, sort and occlusion: leaves gpu.filteredBlockIds / filteredCount. */
    void launchCull(cudaStream_t stream) const;
    /** Raster of the filtered blocks and the LOD proxies, second HiZ phase included. */
    void launchDraw(cudaStream_t stream) const;

private:
    cudaGraphExec_t m_cull = nullptr;
    cudaGraphExec_t m_draw = nullptr;
    double m_buildMs = 0.0;
};

} // namespace ooc

#endif // OOC_GRAPH_H
