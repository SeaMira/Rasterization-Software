#include <memory>

#include "fst_gpu_cylinders_renderer.h"
#include "render/viewer.h"

int main()
{
    const render::ViewerInfo info{
        "First Parallel Version: Spheres and Cylinders - GPU Frustum Culling",
        "media/csv/fst_parallel_w_cyl/gpu_cull",
        render::OcclusionControl::Flag};
    return render::runViewer(info, [](const SceneSettings& settings) -> std::unique_ptr<render::Renderer> {
        return std::make_unique<fst::FstGpuCylindersRenderer>(settings);
    });
}
