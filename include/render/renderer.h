#ifndef RENDER_RENDERER_H
#define RENDER_RENDERER_H

#include <cstdint>
#include <string>
#include <vector>

#include <glad/glad.h>
#include <glm/glm.hpp>

#include "render/param.h"

#include "scene/scene_data.h"
#include "ux/camera.h"

/**
 * @brief The seam between the viewer (window, camera, UI, benchmark, post effects)
 *        and the rasterization pipelines.
 *
 * A pipeline implements Renderer; render::runViewer (render/viewer.h) does the rest.
 */
namespace render
{

/** Value of the entity id target where nothing was drawn. */
constexpr uint32_t NO_ENTITY = 0xFFFFFFFFu;

/** What to draw this frame. It may change between any two frames. */
struct FrameOptions
{
    bool spheres = true;
    bool cylinders = true;
    /// Close the open ends of cylinders with flat discs.
    bool cylinderCaps = false;
    /**
     * The viewer will read RenderTargets::viewDepth and entityId of this frame (picking,
     * ambient occlusion, outlines). While false a pipeline must not pay for writing them.
     */
    bool auxiliaryTargets = false;
};

/**
 * @brief GL objects holding the last frame. Owned by the renderer, valid until resize().
 *
 * Every texture is GL_TEXTURE_2D, has the size given to resize() and row 0 at the bottom.
 */
struct RenderTargets
{
    GLuint framebuffer = 0;  ///< Complete FBO with color as GL_COLOR_ATTACHMENT0.
    GLuint color = 0;        ///< GL_RGBA8.
    /// GL_R32F: distance to the camera plane (positive, world units); camera far where empty.
    GLuint viewDepth = 0;
    /// GL_R32UI: sphere i is i, cylinder j is sphereCount + j, NO_ENTITY where empty.
    GLuint entityId = 0;
};

/** Counters of the last frame whose results are available. May lag; must not stall the GPU. */
struct RenderStats
{
    int visibleSpheres = 0;    ///< Passed frustum culling.
    int drawnSpheres = 0;      ///< Also passed occlusion culling.
    int visibleCylinders = 0;
    int drawnCylinders = 0;
};

class Renderer
{
public:
    virtual ~Renderer() = default;

    /**
     * @brief Replaces the whole scene. Called before the first render() and again whenever
     *        the representation, the colors or the molecule change.
     *
     * Colors: scene.colors is either empty, and the pipeline uses its original uniform
     * colors, or has one entry per sphere. In that case a sphere uses its own color, and
     * the half of a cylinder nearer to end A (B) uses the color of sphere A (B).
     */
    virtual void setScene(const scene::SceneData& scene) = 0;

    /**
     * @brief Moves the spheres of the current scene (trajectory playback). Same count and
     *        order as in setScene; cylinders follow because they index spheres.
     * @return false if the pipeline cannot do it; the viewer then disables playback.
     */
    virtual bool updateSpheres(const std::vector<glm::vec4>& spheres) { (void)spheres; return false; }

    /** @brief Recreates everything sized by the screen. Called before the first render(). */
    virtual void resize(int width, int height) = 0;

    /** @brief Draws one frame into targets(). Leaves no CUDA mapping on GL resources. */
    virtual void render(Camera& camera, const FrameOptions& options) = 0;

    virtual RenderTargets targets() const = 0;
    virtual RenderStats stats() const = 0;

    /**
     * @brief The options of this pipeline, declared once: the viewers make their controls, --toggle,
     *        --set and the saved files from them. They are valid while the renderer is, and are only
     *        used between two frames.
     */
    virtual std::vector<Param> params() { return {}; }

    /** @brief ImGui texts with the state of the pipeline, drawn below the controls of params(). */
    virtual void drawGui() {}

    /**
     * @brief Changes an option as --toggle asks: "name" flips it, "name=value" sets it.
     * @return false if the pipeline has no such option.
     */
    virtual bool toggleOption(const std::string& name) { return applyToggle(params(), name); }
};

} // namespace render

#endif // RENDER_RENDERER_H
