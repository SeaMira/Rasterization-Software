/**
 * @file hybrid_binning_renderer.h
 * @brief Hybrid CUDA pipeline with binning-by-sort behind the render::Renderer contract.
 *
 * Frame: clear the visibility buffer -> classify spheres and cylinders -> one host sync
 * (pair counts size the sort) -> sort/RLE/raster into the 64-bit visibility buffer
 * (depth << 32 | primitive id) -> resolve (deferred shading) into the shared GL textures.
 *
 * With the "CUDA graph" option everything before the resolve is one graph launch without a
 * host sync. The counters then arrive frames later, so a pair buffer that overflows is grown
 * after the frame that needed it, which lacks the primitives that did not fit.
 */

#ifndef HYBRID_BINNING_RENDERER_H
#define HYBRID_BINNING_RENDERER_H

#include <memory>
#include <vector>

#include "render/renderer.h"
#include "utils/parallel/gpu_stage_timer.h"
#include "utils/scene_config_loader.h"

#include "cuda_raii.h"
#include "../../kernels/hybrid_binning/binning_graph.cuh"
#include "../../kernels/hybrid_binning/binning_pipeline.cuh"

namespace hybrid
{

class HybridBinningRenderer final : public render::Renderer
{
public:
    /**
     * @param forceNoSpheres Never draws the sphere pass, whatever FrameOptions::spheres says
     *                       (--no-spheres, RS_NO_SPHERES=1: bonds only, as the old baseline).
     * @throws std::runtime_error without a CUDA device.
     */
    HybridBinningRenderer(const SceneSettings& settings, bool forceNoSpheres, bool useGraph = false);
    ~HybridBinningRenderer() override;

    void setScene(const scene::SceneData& scene) override;
    bool updateSpheres(const std::vector<glm::vec4>& spheres) override;
    void resize(int width, int height) override;
    void render(Camera& camera, const render::FrameOptions& options) override;
    render::RenderTargets targets() const override;
    render::RenderStats stats() const override;
    void drawGui() override;
    bool toggleOption(const std::string& name) override;

private:
    /** Owns the buffers of one primitive type. */
    struct Binning
    {
        Binning(PrimitiveType type, int primitives, int totalTiles, unsigned int pairCapacity)
        {
            initBinningResources(&resources, type, primitives, totalTiles, pairCapacity);
        }
        ~Binning() { freeBinningResources(&resources); }
        Binning(const Binning&) = delete;
        Binning& operator=(const Binning&) = delete;
        BinningResources resources;
    };

    static int selectDevice();
    void rebuildBinning();
    void waitForGpu();
    void destroySurfaces();
    /** Queues the frame up to the visibility buffer. false: the graph could not be built. */
    bool renderWithGraph(BinningResources* const active[2]);
    void renderWithStream(BinningResources* const active[2], int activeCount, bool caps);
    /** Reads the counters of finished graph frames; waits for one if every slot is taken. */
    void retireGraphFrames(bool all);
    void setStats(const BinningCounters& spheres, const BinningCounters& cylinders);
    glm::vec4* spheres() const { return m_spheres.get(); }

    bool m_forceNoSpheres;
    int m_device;  ///< Declared before the stream: it must be current when the stream is made
    CudaStream m_stream;
    CudaEvent m_uploadDone;  ///< The staging buffer may be rewritten once it has fired

    // Scene (device memory is plain: GL never reads it, so nothing stays mapped)
    int m_sphereCount = 0;
    int m_cylinderCount = 0;
    DeviceBuffer<glm::vec4> m_spheres;
    DeviceBuffer<Cylinder> m_cylinders;
    DeviceBuffer<unsigned int> m_colors;  ///< Empty: uniform colors
    PinnedBuffer<glm::vec4> m_staging;    ///< Source of updateSpheres uploads

    // Screen
    int m_width = 0;
    int m_height = 0;
    int m_tilesX = 0;
    int m_tilesY = 0;
    DeviceBuffer<unsigned long long> m_visibility;  ///< depth << 32 | primitive id per pixel
    SharedTexture m_color;
    SharedTexture m_viewDepth;
    SharedTexture m_entityId;
    GlFramebuffer m_framebuffer;

    // Binning buffers depend on the scene and on the screen; rebuilt lazily
    bool m_binningDirty = true;
    std::unique_ptr<Binning> m_sphereBinning;
    std::unique_ptr<Binning> m_cylinderBinning;

    /**
     * Surface objects of the last frame. A surface may only be destroyed once no kernel
     * uses it: the ones of frame N are destroyed after the sync point of frame N + 1.
     */
    cudaSurfaceObject_t m_surfaces[3] = {0, 0, 0};

    /** A graph frame the GPU may still be working on. */
    struct GraphFrame
    {
        CudaEvent done;
        PinnedBuffer<BinningCounters> counters;  ///< Spheres, cylinders
        cudaSurfaceObject_t surfaces[3] = {0, 0, 0};
        BinningResources* types[2] = {nullptr, nullptr};
    };
    static constexpr int kGraphFrames = 2;
    bool m_useGraph = false;
    bool m_graphFailed = false;
    bool m_lastUsedGraph = false;
    BinningGraphKey m_graphKey;
    cudaGraphExec_t m_graph = nullptr;
    GraphFrame m_graphFrames[kGraphFrames];
    int m_graphFirst = 0;
    int m_graphCount = 0;
    double m_graphBuildMs = 0.0;

    int m_smallThreshold = SMALL_ENTITY_THRESHOLD;
    render::RenderStats m_stats;
    GpuStageTimer m_visibilityTimer{"visibility"};  ///< From the clear to the last raster pass
    unsigned int m_pairs[2] = {0, 0};  ///< Pairs requested by the last frame (spheres, cylinders)
};

/** True for --no-spheres on the command line or RS_NO_SPHERES=1 in the environment. */
bool noSpheresRequested(int argc, char** argv);

}  // namespace hybrid

#endif
