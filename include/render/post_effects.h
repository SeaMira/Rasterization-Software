#ifndef RENDER_POST_EFFECTS_H
#define RENDER_POST_EFFECTS_H

#include <cstdint>
#include <memory>

#include <glad/glad.h>

#include "render/renderer.h"
#include "vis/compute_shader_program.h"

namespace render
{

/**
 * @brief Screen-space effects over the targets of any Renderer: ambient occlusion from the
 *        view depth and outlines from depth and entity id discontinuities.
 *
 * One compute pass reads color, viewDepth and entityId and writes its own texture, which the
 * viewer blits instead of the renderer's color. The pass costs nothing unless apply() is
 * called, and apply() is only worth calling while the renderer is asked for auxiliary
 * targets.
 */
class PostEffects
{
public:
    struct Params
    {
        bool ambientOcclusion = false;
        bool ambientOcclusionBlur = true;  ///< Smooth the occlusion (one more pass).
        bool outlines = false;
        float aoRadius = 2.0f;        ///< World units.
        float edgeDepth = 0.1f;       ///< World-unit depth step that counts as an edge.
        uint32_t selectedEntity = NO_ENTITY;  ///< Highlighted while outlines are on.
        float fovYDegrees = 60.0f;
        float aspect = 1.0f;
        float farPlane = 1000.0f;
    };

    PostEffects();
    ~PostEffects();
    PostEffects(const PostEffects&) = delete;
    PostEffects& operator=(const PostEffects&) = delete;

    /** @brief Recreates the output texture. */
    void resize(int width, int height);

    /**
     * @brief Runs the pass on the targets of the frame just rendered.
     * @return the framebuffer to blit, or 0 if the effects were skipped (the renderer gave
     *         no viewDepth or entityId, or nothing is enabled): blit the renderer's own.
     */
    GLuint apply(const RenderTargets& targets, const Params& params);

private:
    void destroyOutput();

    ComputeShader m_shader;
    GLuint m_texture = 0;
    GLuint m_occlusion = 0;  ///< Raw ambient occlusion, blurred when composing.
    GLuint m_framebuffer = 0;
    int m_width = 0;
    int m_height = 0;
    bool m_warnedMissingTargets = false;
};

} // namespace render

#endif // RENDER_POST_EFFECTS_H
