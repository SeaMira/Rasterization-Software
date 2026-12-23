#ifndef STANDARD_RENDERER_H
#define STANDARD_RENDERER_H

#include <array>
#include <memory>

#include "algorithms/frustum_cull.h"
#include "render/renderer.h"
#include "utils/scene_config_loader.h"
#include "vis/compute_shader_program.h"
#include "vis/shader_program.h"

/// Owns one GL object name and deletes it on destruction. Traits supplies create/destroy.
template <class Traits>
class GlName
{
public:
    GlName() = default;
    GlName(const GlName&) = delete;
    GlName& operator=(const GlName&) = delete;
    ~GlName() { reset(); }

    /// Replaces the object with a fresh one.
    GLuint recreate() { reset(); Traits::create(&m_id); return m_id; }
    void reset() { if (m_id) { Traits::destroy(&m_id); m_id = 0; } }
    GLuint id() const { return m_id; }

private:
    GLuint m_id = 0;
};

struct BufferTraits
{
    static void create(GLuint* id) { glCreateBuffers(1, id); }
    static void destroy(const GLuint* id) { glDeleteBuffers(1, id); }
};
struct TextureTraits
{
    static void create(GLuint* id) { glCreateTextures(GL_TEXTURE_2D, 1, id); }
    static void destroy(const GLuint* id) { glDeleteTextures(1, id); }
};
struct FramebufferTraits
{
    static void create(GLuint* id) { glCreateFramebuffers(1, id); }
    static void destroy(const GLuint* id) { glDeleteFramebuffers(1, id); }
};
struct VertexArrayTraits
{
    static void create(GLuint* id) { glCreateVertexArrays(1, id); }
    static void destroy(const GLuint* id) { glDeleteVertexArrays(1, id); }
};

/**
 * @brief Hardware pipeline: GPU frustum (and optional Hi-Z occlusion) culling in compute
 *        shaders, then point primitives expanded to ray-cast impostors in geometry shaders.
 *        The culled counts drive indirect draws, so the CPU never waits for them.
 */
class StandardRenderer final : public render::Renderer
{
public:
    explicit StandardRenderer(const SceneSettings& settings);
    ~StandardRenderer() override;

    void setScene(const scene::SceneData& scene) override;
    bool updateSpheres(const std::vector<glm::vec4>& spheres) override;
    void resize(int width, int height) override;
    void render(Camera& camera, const render::FrameOptions& options) override;
    render::RenderTargets targets() const override;
    render::RenderStats stats() const override;
    std::vector<render::Param> params() override;
    void drawGui() override;

private:
    using Buffer = GlName<BufferTraits>;
    using Texture2D = GlName<TextureTraits>;
    using Framebuffer = GlName<FramebufferTraits>;
    using VertexArray = GlName<VertexArrayTraits>;

    static constexpr int StatsSlots = 4;

    void createPrograms();
    void createStatsRing();
    void resetVisibilityHistory();
    void setDrawBuffers(bool auxiliary);
    void generateHiZ(int width, int height);
    void pollStats() const;

    const bool m_occlusion;
    const SceneSettings m_settings;

    std::unique_ptr<ComputeShader> m_sphereCull, m_cylinderCull, m_pixelCount, m_hiz;
    std::unique_ptr<ShaderProgram> m_sphereProgram, m_cylinderProgram;

    // Scene (SSBO bindings: 1 spheres, 2 visible spheres, 3 draw command, 4 cylinders,
    // 5 visible cylinders, 6 visibility history, 7 frustum counter, 8 colors).
    int m_sphereCount = 0, m_cylinderCount = 0;
    bool m_hasColors = false;
    Buffer m_spheres, m_visibleSpheres, m_cylinders, m_visibleCylinders, m_colors;
    Buffer m_sphereCommand, m_cylinderCommand;  ///< GL_DRAW_INDIRECT: count, 1, 0, 0.
    Buffer m_frustumCounter;
    Buffer m_visibilityHistory;                 ///< frames, pixels per entity (occlusion only).
    VertexArray m_emptyVao;

    // Screen sized.
    int m_width = 0, m_height = 0;
    Texture2D m_color, m_entityId, m_viewDepth, m_depth, m_hizTexture;
    Framebuffer m_fbo;
    int m_activeDrawBuffers = -1;

    // Stats: results of past frames, copied into a persistently mapped ring.
    Buffer m_statsBuffer;
    const GLuint* m_statsMapped = nullptr;
    mutable std::array<GLsync, StatsSlots> m_statsFences{};
    std::array<bool, StatsSlots> m_statsFrustumCounted{};
    unsigned m_frame = 0;
    mutable render::RenderStats m_stats;

    bool m_countFrustum = false;  ///< Extra atomic per frustum survivor (occlusion mode only).
};

#endif // STANDARD_RENDERER_H
