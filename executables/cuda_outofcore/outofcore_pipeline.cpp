/**
 * @file outofcore_pipeline.cpp
 * @brief Out-of-core octree streaming pipeline: the viewer plus ooc::OutOfCoreRenderer.
 */

#include "outofcore_renderer.h"
#include "render/viewer.h"

int main()
{
    const render::ViewerInfo info{"Out-of-Core Octree Streaming", "media/csv/cuda_outofcore",
                                  render::OcclusionControl::Method};
    return render::runViewer(info, [](const SceneSettings& settings) -> std::unique_ptr<render::Renderer> {
        return std::make_unique<ooc::OutOfCoreRenderer>(settings);
    });
}
