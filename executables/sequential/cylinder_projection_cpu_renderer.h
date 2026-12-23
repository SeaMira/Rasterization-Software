#ifndef CYLINDER_PROJECTION_CPU_RENDERER_H
#define CYLINDER_PROJECTION_CPU_RENDERER_H

#include <cstdint>
#include <unordered_map>
#include <vector>

#include <glad/glad.h>

#include "algorithms/occlusion_cull.h"
#include "render/renderer.h"
#include "utils/scene_config_loader.h"

/**
 * @brief The CPU rasterizer as a render::Renderer.
 *
 * Spheres and cylinders are ray-cast on the CPU (OpenMP inside each primitive) into a color,
 * a view depth and an entity id buffer, which are uploaded to GL textures through pixel
 * buffers every frame. It is the reference image for the GPU pipelines, so it favors being
 * simple and correct over speed.
 */
class CpuRenderer : public render::Renderer
{
public:
    explicit CpuRenderer(const SceneSettings& settings);
    ~CpuRenderer() override;
    CpuRenderer(const CpuRenderer&) = delete;
    CpuRenderer& operator=(const CpuRenderer&) = delete;

    void setScene(const scene::SceneData& scene) override;
    bool updateSpheres(const std::vector<glm::vec4>& spheres) override;
    void resize(int width, int height) override;
    void render(Camera& camera, const render::FrameOptions& options) override;
    render::RenderTargets targets() const override;
    render::RenderStats stats() const override { return m_stats; }
    std::vector<render::Param> params() override;

private:
    void releaseTargets();
    void drawWithoutOcclusionCulling(Camera& camera, const render::FrameOptions& options);
    void drawWithOcclusionCulling(Camera& camera, const render::FrameOptions& options);
    void resetOcclusionState();
    template <class T>
    void upload(GLuint pbo, GLuint texture, const std::vector<T>& rows, GLenum format, GLenum type);

    int m_width = 0;
    int m_height = 0;

    // Scene
    std::vector<glm::vec4> m_spheres;
    std::vector<CylinderIndex> m_cylinders;
    std::vector<uint32_t> m_colors;  ///< Empty: uniform colors.

    // CPU buffers. Row 0 is the TOP row (the draw functions index (height - y - 1) * width + x).
    std::vector<uint32_t> m_color;      ///< 0xAARRGGBB
    std::vector<float> m_depth;         ///< Projection depth used for the depth test.
    std::vector<uint32_t> m_entityId;
    std::vector<float> m_viewDepth;

    // GL targets and the pixel buffers feeding them
    GLuint m_fbo = 0;
    GLuint m_colorTex = 0;
    GLuint m_viewDepthTex = 0;
    GLuint m_entityIdTex = 0;
    GLuint m_colorPbo = 0;
    GLuint m_viewDepthPbo = 0;
    GLuint m_entityIdPbo = 0;

    // Occlusion culling (hierarchical Z of the previous frame)
    const bool m_occlusionCulling;
    int m_hizLevels = 3;
    bool m_showHiz = false;
    int m_hizShownLevel = 3;
    bool m_hizReady = false;
    HierarchicalZBuffer m_hiz;
    std::vector<uint8_t> m_sphereGraceLast, m_sphereGrace;
    std::vector<uint8_t> m_cylinderGraceLast, m_cylinderGrace;
    std::vector<int> m_pixelOwner;
    std::unordered_map<int, int> m_ownedPixels;

    render::RenderStats m_stats;
};

#endif // CYLINDER_PROJECTION_CPU_RENDERER_H
