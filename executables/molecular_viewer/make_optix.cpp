#include <memory>

#include "optix_renderer.h"
#include "versions.h"

namespace viewer
{

render::RendererFactory optixFactory(int argc, char** argv)
{
    const auto modes = ox::requestedModes(argc, argv);
    return [=](const SceneSettings& settings) -> std::unique_ptr<render::Renderer> {
        return std::make_unique<ox::OptixRenderer>(settings, modes);
    };
}

}  // namespace viewer
