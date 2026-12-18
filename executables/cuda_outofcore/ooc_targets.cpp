#include "ooc_targets.h"

#include <stdexcept>

#include "ooc_cuda.h"

namespace ooc
{

void Targets::createImage(Image& image, GLenum internalFormat)
{
    glCreateTextures(GL_TEXTURE_2D, 1, &image.texture);
    glTextureStorage2D(image.texture, 1, internalFormat, m_width, m_height);
    glTextureParameteri(image.texture, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(image.texture, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(image.texture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(image.texture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    cudaCheck(cudaGraphicsGLRegisterImage(&image.resource, image.texture, GL_TEXTURE_2D,
                                          cudaGraphicsRegisterFlagsSurfaceLoadStore),
              "register GL texture");
}

void Targets::destroyImage(Image& image)
{
    if (image.resource) cudaGraphicsUnregisterResource(image.resource);
    if (image.texture) glDeleteTextures(1, &image.texture);
    image = Image();
}

void Targets::resize(int width, int height, float emptyViewDepth)
{
    destroy();
    m_width = width;
    m_height = height;

    createImage(m_color, GL_RGBA8);
    createImage(m_viewDepth, GL_R32F);
    createImage(m_entityId, GL_R32UI);

    glCreateFramebuffers(1, &m_framebuffer);
    glNamedFramebufferTexture(m_framebuffer, GL_COLOR_ATTACHMENT0, m_color.texture, 0);
    if (glCheckNamedFramebufferStatus(m_framebuffer, GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("[OOC] the color framebuffer is incomplete");

    // Valid contents before the first frame: the same as an empty frame.
    const GLubyte background[4] = {30, 30, 30, 255};
    glClearTexImage(m_color.texture, 0, GL_RGBA, GL_UNSIGNED_BYTE, background);
    glClearTexImage(m_viewDepth.texture, 0, GL_RED, GL_FLOAT, &emptyViewDepth);
    const GLuint noEntity = render::NO_ENTITY;
    glClearTexImage(m_entityId.texture, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &noEntity);
}

void Targets::destroy()
{
    if (m_framebuffer) glDeleteFramebuffers(1, &m_framebuffer);
    m_framebuffer = 0;
    destroyImage(m_color);
    destroyImage(m_viewDepth);
    destroyImage(m_entityId);
    m_width = m_height = 0;
    m_mapped = false;
}

cudaSurfaceObject_t Targets::surfaceOf(Image& image)
{
    cudaArray_t array = nullptr;
    cudaCheck(cudaGraphicsSubResourceGetMappedArray(&array, image.resource, 0, 0), "mapped array");
    cudaResourceDesc desc = {};
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = array;
    cudaSurfaceObject_t surface = 0;
    cudaCheck(cudaCreateSurfaceObject(&surface, &desc), "cudaCreateSurfaceObject");
    return surface;
}

Targets::Surfaces Targets::map(cudaStream_t stream, bool auxiliary)
{
    cudaGraphicsResource* resources[3] = {m_color.resource, m_viewDepth.resource, m_entityId.resource};
    cudaCheck(cudaGraphicsMapResources(auxiliary ? 3 : 1, resources, stream), "cudaGraphicsMapResources");
    m_mapped = true;
    m_mappedAux = auxiliary;

    Surfaces surfaces;
    surfaces.color = surfaceOf(m_color);
    if (auxiliary) {
        surfaces.viewDepth = surfaceOf(m_viewDepth);
        surfaces.entityId = surfaceOf(m_entityId);
    }
    return surfaces;
}

void Targets::unmap(cudaStream_t stream)
{
    if (!m_mapped) return;
    cudaGraphicsResource* resources[3] = {m_color.resource, m_viewDepth.resource, m_entityId.resource};
    cudaCheck(cudaGraphicsUnmapResources(m_mappedAux ? 3 : 1, resources, stream), "cudaGraphicsUnmapResources");
    m_mapped = false;
}

void Targets::destroySurfaces(const Surfaces& surfaces)
{
    if (surfaces.color) cudaDestroySurfaceObject(surfaces.color);
    if (surfaces.viewDepth) cudaDestroySurfaceObject(surfaces.viewDepth);
    if (surfaces.entityId) cudaDestroySurfaceObject(surfaces.entityId);
}

} // namespace ooc
