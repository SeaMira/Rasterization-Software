#include <memory>

#include "common/graph_buckets.h"
#include "hybrid_binning_renderer.h"
#include "versions.h"

namespace viewer
{

render::RendererFactory hybridFactory(int argc, char** argv)
{
    const bool noSpheres = hybrid::noSpheresRequested(argc, argv);
    const bool graph = cudagraph::requested(argc, argv, true);
    return [=](const SceneSettings& settings) -> std::unique_ptr<render::Renderer> {
        return std::make_unique<hybrid::HybridBinningRenderer>(settings, noSpheres, graph);
    };
}

}  // namespace viewer
