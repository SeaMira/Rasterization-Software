#include "versions.h"

#include <memory>

#include "cylinder_projection_cpu_renderer.h"
#include "fst_gpu_cylinders_renderer.h"
#include "snd_renderer.h"
#include "standard_renderer.h"
#ifdef VIEWER_WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace viewer
{

using render::OcclusionControl;

namespace
{

template <class Renderer>
render::RendererFactory factoryOf()
{
    return [](const SceneSettings& settings) -> std::unique_ptr<render::Renderer> {
        return std::make_unique<Renderer>(settings);
    };
}

}  // namespace

std::vector<Version> allVersions(int argc, char** argv)
{
    std::string noCuda;
#ifdef VIEWER_WITH_CUDA
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    {
        cudaGetLastError();
        noCuda = "No hay una tarjeta con CUDA disponible.";
    }
#else
    (void)argc;
    (void)argv;
    noCuda = "Este programa se compiló sin CUDA.";
#endif

    Version hybrid{"hybrid", "Híbrida (CUDA)",
                   "Reparte átomos y enlaces por zonas de la pantalla y los dibuja con CUDA.",
                   OcclusionControl::None, false, true, noCuda, {}};
    Version ooc{"ooc", "Out-of-core (CUDA)",
                "Lee los átomos por bloques desde el disco, para escenas que no caben en la tarjeta. No dibuja enlaces.",
                OcclusionControl::Method, true, true, noCuda, {}};
    Version optix{"optix", "OptiX (trazado de rayos)",
                  "Un rayo por píxel, con las unidades de trazado de la tarjeta.",
                  OcclusionControl::None, false, true, noCuda, {}};
#ifdef VIEWER_WITH_CUDA
    hybrid.create = hybridFactory(argc, argv);
    ooc.create = outOfCoreFactory(argc, argv);
#ifdef VIEWER_WITH_OPTIX
    optix.create = optixFactory(argc, argv);
#else
    if (noCuda.empty()) optix.unavailable = "Este programa se compiló sin OptiX (usar build.ps1 -Optix).";
#endif
#endif

    std::vector<Version> versions = {
        hybrid,
        {"std", "OpenGL estándar", "La tubería de gráficos normal de OpenGL.", OcclusionControl::Flag, false, false,
         "", factoryOf<StandardRenderer>()},
        optix,
        ooc,
        {"fst", "Cómputo 1 (fst)", "Primera versión con shaders de cómputo: un hilo por átomo.",
         OcclusionControl::Flag, false, false, "", factoryOf<fst::FstGpuCylindersRenderer>()},
        {"snd", "Cómputo 2 (snd)", "Segunda versión con shaders de cómputo: un grupo por zona de la pantalla.",
         OcclusionControl::Flag, false, false, "", factoryOf<snd::SndRenderer>()},
        {"seq", "Secuencial (CPU)", "Dibuja en el procesador. Sirve de referencia; es muy lenta.",
         OcclusionControl::Flag, false, false, "", factoryOf<CpuRenderer>()},
    };
    // The scene configurations already had a section for one of them, with another name.
    for (Version& version : versions) version.section = version.id == "ooc" ? "outofcore" : version.id;
    return versions;
}

void waitForCuda()
{
#ifdef VIEWER_WITH_CUDA
    cudaDeviceSynchronize();
#endif
}

std::string takeCudaError()
{
#ifdef VIEWER_WITH_CUDA
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return cudaGetErrorString(error);
#endif
    return {};
}

}  // namespace viewer
