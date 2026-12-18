#ifndef FST_GPU_CYLINDERS_RENDERER_H
#define FST_GPU_CYLINDERS_RENDERER_H

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "render/renderer.h"
#include "utils/scene_config_loader.h"
#include "vis/compute_shader_program.h"

namespace fst
{

/**
 * @brief First parallel version: one compute thread per sphere or cylinder rasterizes its
 *        screen bounding box with ray casting and frustum culling. With
 *        SceneSettings::withOcclusionCulling it also culls against last frame's Hi-Z
 *        pyramid, keeping a small per entity history so entities do not flicker.
 *
 * Every pixel holds one 64-bit word (depth, entity id, shade) that the draw shaders reduce
 * with atomicMin; resolve.compute turns it into color and the auxiliary targets. Without
 * GL_NV_shader_atomic_int64 the entities are drawn twice instead (depth pass, color pass).
 */
class FstGpuCylindersRenderer final : public render::Renderer
{
public:
    /** Needs a current OpenGL context. Throws std::exception if a shader does not compile. */
    explicit FstGpuCylindersRenderer(const SceneSettings& settings);
    ~FstGpuCylindersRenderer() override;

    FstGpuCylindersRenderer(const FstGpuCylindersRenderer&) = delete;
    FstGpuCylindersRenderer& operator=(const FstGpuCylindersRenderer&) = delete;

    void setScene(const scene::SceneData& scene) override;
    bool updateSpheres(const std::vector<glm::vec4>& spheres) override;
    void resize(int width, int height) override;
    void render(Camera& camera, const render::FrameOptions& options) override;
    render::RenderTargets targets() const override;
    render::RenderStats stats() const override;
    void drawGui() override;

private:
    /** Owns one GL name; deletes it on destruction. */
    class GlObject
    {
    public:
        enum class Kind { Buffer, Texture, Framebuffer };

        GlObject() = default;
        GlObject(GLuint id, Kind kind) : m_id(id), m_kind(kind) {}
        GlObject(GlObject&& other) noexcept { swap(other); }
        GlObject& operator=(GlObject&& other) noexcept
        {
            GlObject tmp(std::move(other));
            swap(tmp);
            return *this;
        }
        GlObject(const GlObject&) = delete;
        GlObject& operator=(const GlObject&) = delete;
        ~GlObject() { reset(); }

        GLuint id() const { return m_id; }
        void reset();

    private:
        void swap(GlObject& other) noexcept
        {
            std::swap(m_id, other.m_id);
            std::swap(m_kind, other.m_kind);
        }

        GLuint m_id = 0;
        Kind m_kind = Kind::Buffer;
    };

    static constexpr int kStatsSlots = 4;

    void createScreenResources();
    void releaseScene();
    void pollStats();
    void recordStats();
    void dispatchEntities(Camera& camera, const render::FrameOptions& options, int drawPass);

    bool m_occlusion;
    bool m_atomic64;

    ComputeShader m_spheresShader;
    ComputeShader m_cylindersShader;
    ComputeShader m_cleaningShader;
    ComputeShader m_resolveShader;
    std::unique_ptr<ComputeShader> m_hizShader;        // occlusion culling only
    std::unique_ptr<ComputeShader> m_pixelCountShader;  // occlusion culling only

    int m_width = 0;
    int m_height = 0;

    // screen sized
    GlObject m_framebuffer;
    GlObject m_color;
    GlObject m_viewDepth;
    GlObject m_entityId;
    GlObject m_depthData;        // ray distance of the last frame, source of the Hi-Z pyramid
    GlObject m_hiz;
    GlObject m_visibilityWords;  // binding 12
    GlObject m_depthBuffer;      // binding 3, two pass path
    GlObject m_pixelOwnership;   // binding 4
    int m_hizWidth = 0;
    int m_hizHeight = 0;
    bool m_hizNeedsClear = true;

    // scene sized
    GlObject m_sphereBuffer;     // binding 6
    GlObject m_cylinderBuffer;   // binding 7
    GlObject m_colorBuffer;      // binding 13
    GlObject m_history;          // binding 5, {frames, pixels} per entity
    int m_sphereCount = 0;
    int m_cylinderCount = 0;
    bool m_hasColors = false;

    // stats: counters are copied into a persistently mapped ring and read once their fence
    // signaled, so the CPU never waits for the GPU (results lag a few frames)
    GlObject m_counters;         // binding 8, four uints
    GlObject m_statsRing;
    const GLuint* m_statsMapped = nullptr;
    std::array<GLsync, kStatsSlots> m_statsFences{};
    int m_statsHead = 0;
    int m_statsTail = 0;
    int m_statsPending = 0;
    render::RenderStats m_stats;
};

} // namespace fst

#endif // FST_GPU_CYLINDERS_RENDERER_H
