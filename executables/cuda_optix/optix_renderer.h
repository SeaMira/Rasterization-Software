/**
 * @file optix_renderer.h
 * @brief Ray tracing baseline: the scene in an OptiX acceleration structure, traversed by the
 *        RT cores, behind the same render::Renderer contract as the rasterizers.
 *
 * Frame: one ray per pixel writes the 64-bit visibility buffer, and the resolve pass of the
 * binning pipeline shades it. Only the search for the visible primitive differs between both,
 * which is what the comparison is about.
 */

#ifndef OPTIX_RENDERER_H
#define OPTIX_RENDERER_H

#include <memory>
#include <vector>

#include "render/renderer.h"
#include "utils/parallel/gpu_stage_timer.h"
#include "utils/scene_config_loader.h"

#include "optix_tracer.h"

namespace ox
{

class OptixRenderer final : public render::Renderer
{
public:
    OptixRenderer(const SceneSettings& settings, Modes modes);
    ~OptixRenderer() override;

    void setScene(const scene::SceneData& scene) override;
    /** Refits the structures (rebuilds the first time), which waits for the GPU. */
    bool updateSpheres(const std::vector<glm::vec4>& spheres) override;
    void resize(int width, int height) override;
    void render(Camera& camera, const render::FrameOptions& options) override;
    render::RenderTargets targets() const override;
    /** Rays do not cull primitives, so the counters are the number of primitives in the scene. */
    render::RenderStats stats() const override { return m_stats; }
    std::vector<render::Param> params() override;
    void drawGui() override;

private:
    static int selectDevice();
    void waitForGpu();
    void logBuild(const char* what) const;

    /** A frame the GPU may still be working on: its surfaces are destroyed when it is done. */
    struct Frame
    {
        hybrid::CudaEvent done;
        cudaSurfaceObject_t surfaces[3] = {0, 0, 0};
    };
    void retire(Frame& frame);

    int m_device;  ///< Declared first: it must be current when the stream is made
    hybrid::CudaStream m_stream;
    Modes m_modes;
    Modes m_wantModes;  ///< What the options ask for; applied at the start of the next frame
    int m_updatesLogged = 0;
    std::unique_ptr<OptixTracer> m_tracer;

    int m_sphereCount = 0;
    int m_cylinderCount = 0;
    hybrid::DeviceBuffer<glm::vec4> m_spheres;
    hybrid::DeviceBuffer<CylinderIndex> m_cylinders;
    hybrid::DeviceBuffer<unsigned int> m_colors;

    int m_width = 0;
    int m_height = 0;
    hybrid::DeviceBuffer<unsigned long long> m_visibility;
    hybrid::SharedTexture m_color;
    hybrid::SharedTexture m_viewDepth;
    hybrid::SharedTexture m_entityId;
    hybrid::GlFramebuffer m_framebuffer;

    Frame m_frames[2];
    int m_nextFrame = 0;
    render::RenderStats m_stats;
    GpuStageTimer m_visibilityTimer{"visibility"};
};

/** --builtin-spheres and --builtin-cylinders on the command line, or RS_BUILTIN_SPHERES=1 and RS_BUILTIN_CYLINDERS=1. */
Modes requestedModes(int argc, char** argv);

}  // namespace ox

#endif
