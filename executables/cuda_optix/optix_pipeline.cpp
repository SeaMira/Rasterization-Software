#include "optix_renderer.h"
#include "render/viewer.h"

int main(int argc, char** argv)
{
    const ox::Modes modes = ox::requestedModes(argc, argv);
    return render::runViewer({"OptiX Ray Tracing", "media/csv/cuda_optix"},
                             [modes](const SceneSettings& settings) {
                                 return std::make_unique<ox::OptixRenderer>(settings, modes);
                             });
}
