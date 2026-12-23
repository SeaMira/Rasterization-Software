#include "render/post_effects.h"

#include <cmath>
#include <iostream>

#include <glm/trigonometric.hpp>

#include "render/profiling.h"

namespace render
{

namespace
{
constexpr int GROUP = 16;  // Must match local_size in post_effects.compute.
}

PostEffects::PostEffects() : m_shader("assets/shaders/post/post_effects.compute", "Post Effects") {}

PostEffects::~PostEffects() { destroyOutput(); }

void PostEffects::destroyOutput()
{
    if (m_framebuffer) glDeleteFramebuffers(1, &m_framebuffer);
    if (m_texture) glDeleteTextures(1, &m_texture);
    if (m_occlusion) glDeleteTextures(1, &m_occlusion);
    m_framebuffer = 0;
    m_texture = 0;
    m_occlusion = 0;
}

void PostEffects::resize(int width, int height)
{
    PF_MEMORY("effects");
    destroyOutput();
    m_width = width;
    m_height = height;
    glCreateTextures(GL_TEXTURE_2D, 1, &m_texture);
    glTextureStorage2D(m_texture, 1, GL_RGBA8, width, height);
    glCreateTextures(GL_TEXTURE_2D, 1, &m_occlusion);
    glTextureStorage2D(m_occlusion, 1, GL_R8, width, height);
    glCreateFramebuffers(1, &m_framebuffer);
    glNamedFramebufferTexture(m_framebuffer, GL_COLOR_ATTACHMENT0, m_texture, 0);
}

GLuint PostEffects::apply(const RenderTargets& targets, const Params& params)
{
    if (!params.ambientOcclusion && !params.outlines) return 0;
    if (!m_framebuffer || targets.color == 0 || targets.viewDepth == 0 || targets.entityId == 0)
    {
        if (!m_warnedMissingTargets)
        {
            std::cerr << "Post effects skipped: the renderer provides no viewDepth/entityId target." << std::endl;
            m_warnedMissingTargets = true;
        }
        return 0;
    }

    // The renderer wrote these with image stores or CUDA; make the writes visible to our loads.
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);

    glBindImageTexture(0, targets.color, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    glBindImageTexture(1, targets.viewDepth, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32F);
    glBindImageTexture(2, targets.entityId, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
    glBindImageTexture(3, m_texture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
    glBindImageTexture(4, m_occlusion, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R8);

    m_shader.use();
    m_shader.setInt("uAmbientOcclusion", params.ambientOcclusion ? 1 : 0);
    m_shader.setInt("uBlur", params.ambientOcclusionBlur ? 1 : 0);
    m_shader.setInt("uOutlines", params.outlines ? 1 : 0);
    m_shader.setFloat("uAoRadius", params.aoRadius);
    m_shader.setFloat("uEdgeDepth", params.edgeDepth);
    m_shader.setUint("uSelected", params.selectedEntity);
    m_shader.setUint("uNoEntity", NO_ENTITY);
    m_shader.setFloat("uFar", params.farPlane);
    const float tanHalfFovY = std::tan(glm::radians(params.fovYDegrees) * 0.5f);
    m_shader.setVec2("uTanHalfFov", tanHalfFovY * params.aspect, tanHalfFovY);

    const GLuint groupsX = (m_width + GROUP - 1) / GROUP;
    const GLuint groupsY = (m_height + GROUP - 1) / GROUP;
    if (params.ambientOcclusion && params.ambientOcclusionBlur)
    {
        PF_GL("Ambient Occlusion");
        m_shader.setInt("uPass", 0);
        glDispatchCompute(groupsX, groupsY, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }
    PF_GL("Post Effects");
    m_shader.setInt("uPass", 1);
    glDispatchCompute(groupsX, groupsY, 1);
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    return m_framebuffer;
}

} // namespace render
