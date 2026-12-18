#include <memory>

#include "render/viewer.h"
#include "snd_renderer.h"

int main()
{
    const render::ViewerInfo info{"Second Parallel Version: Spheres and Cylinders - GPU Frustum Culling",
                                  "media/csv/scnd_parallel_w_cyl/gpu_cull",
        render::OcclusionControl::Flag};
    return render::runViewer(info, [](const SceneSettings& settings) {
        return std::make_unique<snd::SndRenderer>(settings);
    });
}
