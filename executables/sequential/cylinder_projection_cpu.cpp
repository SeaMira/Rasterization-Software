#include <memory>

#include "cylinder_projection_cpu_renderer.h"
#include "render/viewer.h"

int main()
{
    const render::ViewerInfo info{"Sequential Method: Spheres and Cylinders - CPU Frustum Culling",
                                  "media/csv/seq_w_cyl",
        render::OcclusionControl::Flag};
    return render::runViewer(info, [](const SceneSettings& settings) -> std::unique_ptr<render::Renderer> {
        return std::make_unique<CpuRenderer>(settings);
    });
}
