/**
 * @file ooc_targets.h
 * @brief The GL textures the renderer exposes as render::RenderTargets, shared with CUDA.
 */

#ifndef OOC_TARGETS_H
#define OOC_TARGETS_H

#include <glad/glad.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include "render/renderer.h"

namespace ooc
{

/**
 * Color, view depth and entity id textures plus the framebuffer holding the color.
 *
 * CUDA writes them through surface objects. A mapping lasts for one frame: map() before
 * the CUDA work, unmap() on the same stream after it, so GL work issued afterwards
 * waits for the kernels without any host synchronization.
 */
class Targets
{
public:
    Targets() = default;
    ~Targets() { destroy(); }
    Targets(const Targets&) = delete;
    Targets& operator=(const Targets&) = delete;

    /** (Re)creates every texture at the given size, cleared to "nothing drawn". */
    void resize(int width, int height, float emptyViewDepth);
    void destroy();
    bool valid() const { return m_width > 0; }

    /** Surface objects of one mapping; depth and entity are 0 unless auxiliary. */
    struct Surfaces
    {
        cudaSurfaceObject_t color = 0;
        cudaSurfaceObject_t viewDepth = 0;
        cudaSurfaceObject_t entityId = 0;
    };

    /** Maps the color texture, and the other two when @p auxiliary, on @p stream. */
    Surfaces map(cudaStream_t stream, bool auxiliary);
    /** Ends the mapping of the last map() call on @p stream. */
    void unmap(cudaStream_t stream);

    /** Surface objects must outlive the kernels that use them: destroy them once those are done. */
    static void destroySurfaces(const Surfaces& surfaces);

    render::RenderTargets targets() const { return {m_framebuffer, m_color.texture, m_viewDepth.texture, m_entityId.texture}; }

private:
    struct Image
    {
        GLuint texture = 0;
        cudaGraphicsResource* resource = nullptr;
    };

    void createImage(Image& image, GLenum internalFormat);
    void destroyImage(Image& image);
    cudaSurfaceObject_t surfaceOf(Image& image);

    Image  m_color, m_viewDepth, m_entityId;
    GLuint m_framebuffer = 0;
    int    m_width = 0;
    int    m_height = 0;
    bool   m_mappedAux = false;
    bool   m_mapped = false;
};

} // namespace ooc

#endif // OOC_TARGETS_H
