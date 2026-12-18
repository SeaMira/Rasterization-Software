#ifndef SND_RENDERER_H
#define SND_RENDERER_H

#include <array>
#include <memory>

#include "render/renderer.h"
#include "snd_gl_handles.h"
#include "utils/scene_config_loader.h"
#include "vis/compute_shader_program.h"

namespace snd
{

/**
 * @brief Second parallel version: frustum (and optionally Hi-Z occlusion) culling of spheres
 *        and cylinders on the GPU, then every pixel finds the entity that owns it among the
 *        screen billboards and shades it.
 *
 * SceneSettings::withOcclusionCulling selects the variant when the renderer is created.
 */
class SndRenderer final : public render::Renderer
{
public:
    explicit SndRenderer(const SceneSettings& settings);
    ~SndRenderer() override;

    void setScene(const scene::SceneData& scene) override;
    bool updateSpheres(const std::vector<glm::vec4>& spheres) override;
    void resize(int width, int height) override;
    void render(Camera& camera, const render::FrameOptions& options) override;

    render::RenderTargets targets() const override;
    render::RenderStats stats() const override { return m_stats; }

private:
    // Counters of one frame, in the order they are copied to the ring.
    enum Counter { SphereBillboards, SphereFrustum, CylinderBillboards, CylinderFrustum, CounterCount };
    static constexpr int kRingSize = 4;

    struct StatsSlot
    {
        GLsync fence = nullptr;
    };

    void createShaders();
    void bindCounter(GLuint binding, Counter counter) const;
    void readFinishedStats();
    void queueStatsCopy();
    void clearVisibilityHistory() const;

    const bool m_occlusion;

    std::unique_ptr<ComputeShader> m_clear, m_sphExtract, m_sphIntersect, m_cylExtract, m_cylIntersect;
    std::unique_ptr<ComputeShader> m_hiz, m_pixelCount, m_aux;

    // scene
    int m_sphereCount = 0;
    int m_cylinderCount = 0;
    bool m_hasColors = false;
    bool m_hasScene = false;
    bool m_depthNeedsInit = true;
    GlBuffer m_spheres, m_cylinders, m_colors;
    GlBuffer m_sphereBillboards, m_cylinderBillboards;
    GlBuffer m_visibility;  // (frames, pixels) per entity, occlusion culling only
    GlBuffer m_counters;
    GLint m_counterStride = 0;

    // screen
    int m_width = 0;
    int m_height = 0;
    GlTexture m_color, m_depth, m_hiz2d, m_viewDepth, m_entityId;
    GlFramebuffer m_framebuffer;
    GlBuffer m_ownership;

    // statistics: persistent mapped ring, values come back a few frames late
    GlBuffer m_statsRing;
    const GLuint* m_statsMapped = nullptr;
    std::array<StatsSlot, kRingSize> m_slots;
    int m_nextSlot = 0;
    render::RenderStats m_stats;
};

} // namespace snd

#endif // SND_RENDERER_H
