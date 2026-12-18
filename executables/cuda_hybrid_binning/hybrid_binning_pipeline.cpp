#include "hybrid_binning_renderer.h"
#include "render/viewer.h"

int main(int argc, char** argv)
{
    const bool noSpheres = hybrid::noSpheresRequested(argc, argv);
    return render::runViewer({"Hybrid CUDA Binning", "media/csv/cuda_hybrid_binning"},
                             [noSpheres](const SceneSettings& settings) {
                                 return std::make_unique<hybrid::HybridBinningRenderer>(settings, noSpheres);
                             });
}
