#include <memory>

#include "render/viewer.h"
#include "standard_renderer.h"

int main()
{
    const render::ViewerInfo info{"Standard OpenGL Version: Spheres and Cylinders - GPU Frustum Culling",
                                  "media/csv/standard_version/gpu_cull",
        render::OcclusionControl::Flag};
    return render::runViewer(info, [](const SceneSettings& settings) -> std::unique_ptr<render::Renderer> {
        return std::make_unique<StandardRenderer>(settings);
    });
}
