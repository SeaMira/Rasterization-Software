#include <memory>

#include "common/graph_buckets.h"
#include "outofcore_renderer.h"
#include "versions.h"

namespace viewer
{

render::RendererFactory outOfCoreFactory(int argc, char** argv)
{
    const bool graph = cudagraph::requested(argc, argv, true);
    return [=](const SceneSettings& settings) -> std::unique_ptr<render::Renderer> {
        return std::make_unique<ooc::OutOfCoreRenderer>(settings, graph);
    };
}

}  // namespace viewer
