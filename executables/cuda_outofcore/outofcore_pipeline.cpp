/**
 * @file outofcore_pipeline.cpp
 * @brief Out-of-core octree streaming pipeline: the viewer plus ooc::OutOfCoreRenderer.
 */

#include "outofcore_renderer.h"
#include "common/graph_buckets.h"
#include "render/viewer.h"

int main(int argc, char** argv)
{
    const bool graph = cudagraph::requested(argc, argv, true);
    const render::ViewerInfo info{"Out-of-Core Octree Streaming", "media/csv/cuda_outofcore",
                                  render::OcclusionControl::Method, true};
    return render::runViewer(info, [graph](const SceneSettings& settings) -> std::unique_ptr<render::Renderer> {
        return std::make_unique<ooc::OutOfCoreRenderer>(settings, graph);
    });
}
