#include "standard_renderer.h"

#include <algorithm>
#include <string>

#include <imgui.h>

#include "render/profiling.h"
#include "utils/parallel/aux_functions.h"

namespace
{

const std::string ShaderDir = "assets/shaders/standard_version/gpu_cull/";

// The Hi-Z shader reduces a 16x16 pixel tile of the depth buffer into one texel.
constexpr int HizTile = 16;

// Indices of the stats ring entries of one frame.
constexpr int SphereDrawn = 0, SphereFrustum = 1, CylinderDrawn = 2, CylinderFrustum = 3;
constexpr GLsizeiptr StatsSlotBytes = 4 * sizeof(GLuint);

constexpr GLuint BindSpheres = 1, BindVisibleSpheres = 2, BindCommand = 3, BindCylinders = 4,
                 BindVisibleCylinders = 5, BindHistory = 6, BindFrustumCounter = 7, BindColors = 8;

// Layout of GL_DRAW_INDIRECT_BUFFER for glDrawArraysIndirect.
struct DrawArraysCommand
{
    GLuint count, instanceCount, first, baseInstance;
};

/// Allocates (or reallocates) storage; size 0 still gets a valid 16 byte buffer.
void allocate(GLuint buffer, size_t bytes, const void* data)
{
    glNamedBufferData(buffer, static_cast<GLsizeiptr>(std::max<size_t>(bytes, 16)), nullptr, GL_DYNAMIC_DRAW);
    if (data && bytes) glNamedBufferSubData(buffer, 0, static_cast<GLsizeiptr>(bytes), data);
}

void defineTexture(GLuint texture, GLenum format, int width, int height)
{
    glTextureStorage2D(texture, 1, format, width, height);
    // Texel fetches and gathers only: no filtering, and no mip chain to be incomplete.
    glTextureParameteri(texture, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(texture, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(texture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(texture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

} // namespace

StandardRenderer::StandardRenderer(const SceneSettings& settings)
    : m_occlusion(settings.withOcclusionCulling), m_settings(settings)
{
    PF_MEMORY("counters");
    createPrograms();
    m_emptyVao.recreate();
    createStatsRing();
    m_sphereCommand.recreate();
    m_cylinderCommand.recreate();
    m_frustumCounter.recreate();
    const DrawArraysCommand initial{0, 1, 0, 0};
    allocate(m_sphereCommand.id(), sizeof(initial), &initial);
    allocate(m_cylinderCommand.id(), sizeof(initial), &initial);
    allocate(m_frustumCounter.id(), sizeof(GLuint), nullptr);
}

StandardRenderer::~StandardRenderer()
{
    for (GLsync& fence : m_statsFences)
        if (fence) glDeleteSync(fence);
}

void StandardRenderer::createPrograms()
{
    auto compute = [](const char* file, const char* name) {
        return std::make_unique<ComputeShader>((ShaderDir + file).c_str(), name);
    };
    auto program = [](const char* vert, const char* frag, const char* geom, const char* name) {
        auto p = std::make_unique<ShaderProgram>((ShaderDir + vert).c_str(), (ShaderDir + frag).c_str(),
                                                 (ShaderDir + geom).c_str(), name, "Vertex Shader",
                                                 "Fragment Shader", "Geometry Shader");
        p->linkProgram();
        return p;
    };

    if (m_occlusion)
    {
        m_hiz = compute("mipmap_gen.compute", "Hi-Z Pyramid");
        m_pixelCount = compute("pixel_count.compute", "Pixel Count");
        m_sphereCull = compute("spheresFrusOccCulling.compute", "Spheres Frustum+Occlusion Culling");
        m_cylinderCull = compute("cylindersFrusOccCulling.compute", "Cylinders Frustum+Occlusion Culling");
    }
    else
    {
        m_sphereCull = compute("spheresFrusCulling.compute", "Spheres Frustum Culling");
        m_cylinderCull = compute("cylindersFrusCulling.compute", "Cylinders Frustum Culling");
    }
    m_sphereProgram = program("spheres.vert", "spheres.frag", "spheres.geom", "Spheres");
    m_cylinderProgram = program("cylinders.vert", "cylinders.frag", "cylinders.geom", "Cylinders");
}

void StandardRenderer::createStatsRing()
{
    m_statsBuffer.recreate();
    const GLbitfield flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    glNamedBufferStorage(m_statsBuffer.id(), StatsSlots * StatsSlotBytes, nullptr, flags);
    m_statsMapped = static_cast<const GLuint*>(
        glMapNamedBufferRange(m_statsBuffer.id(), 0, StatsSlots * StatsSlotBytes, flags));
    if (!m_statsMapped) throw std::runtime_error("StandardRenderer: cannot map the stats buffer");
}

void StandardRenderer::resetVisibilityHistory()
{
    if (!m_occlusion || !m_visibilityHistory.id()) return;
    // {frames, pixels}: every entity starts as visible for 10 frames, as in the first frame.
    const GLuint initial[2] = {10, 0};
    glClearNamedBufferData(m_visibilityHistory.id(), GL_RG32UI, GL_RG_INTEGER, GL_UNSIGNED_INT, initial);
}

void StandardRenderer::setScene(const scene::SceneData& scene)
{
    m_sphereCount = static_cast<int>(scene.spheres.size());
    m_cylinderCount = static_cast<int>(scene.cylinders.size());

    PF_MEMORY("scene");
    m_spheres.recreate();
    m_visibleSpheres.recreate();
    m_cylinders.recreate();
    m_visibleCylinders.recreate();
    m_colors.recreate();
    allocate(m_spheres.id(), scene.spheres.size() * sizeof(glm::vec4), scene.spheres.data());
    allocate(m_visibleSpheres.id(), scene.spheres.size() * sizeof(GLuint), nullptr);
    allocate(m_cylinders.id(), scene.cylinders.size() * sizeof(CylinderIndex), scene.cylinders.data());
    allocate(m_visibleCylinders.id(), scene.cylinders.size() * sizeof(GLuint), nullptr);

    m_hasColors = !scene.colors.empty() && scene.colors.size() == scene.spheres.size();
    allocate(m_colors.id(), m_hasColors ? scene.colors.size() * sizeof(uint32_t) : 0, scene.colors.data());

    if (m_occlusion)
    {
        m_visibilityHistory.recreate();
        allocate(m_visibilityHistory.id(),
                 2 * static_cast<size_t>(m_sphereCount + m_cylinderCount) * sizeof(GLuint), nullptr);
        resetVisibilityHistory();
    }
}

bool StandardRenderer::updateSpheres(const std::vector<glm::vec4>& spheres)
{
    if (static_cast<int>(spheres.size()) != m_sphereCount) return false;
    glNamedBufferSubData(m_spheres.id(), 0, static_cast<GLsizeiptr>(spheres.size() * sizeof(glm::vec4)),
                         spheres.data());
    // Entities moved: what was hidden last frame may not be hidden now.
    resetVisibilityHistory();
    return true;
}

void StandardRenderer::resize(int width, int height)
{
    m_width = width;
    m_height = height;

    PF_MEMORY("screen");
    m_color.recreate();
    m_entityId.recreate();
    m_viewDepth.recreate();
    m_depth.recreate();
    defineTexture(m_color.id(), GL_RGBA8, width, height);
    defineTexture(m_entityId.id(), GL_R32UI, width, height);
    defineTexture(m_viewDepth.id(), GL_R32F, width, height);
    defineTexture(m_depth.id(), GL_DEPTH_COMPONENT32F, width, height);
    if (m_occlusion)
    {
        m_hizTexture.recreate();
        defineTexture(m_hizTexture.id(), GL_R32F, (width + HizTile - 1) / HizTile, (height + HizTile - 1) / HizTile);
    }

    m_fbo.recreate();
    glNamedFramebufferTexture(m_fbo.id(), GL_COLOR_ATTACHMENT0, m_color.id(), 0);
    glNamedFramebufferTexture(m_fbo.id(), GL_COLOR_ATTACHMENT1, m_entityId.id(), 0);
    glNamedFramebufferTexture(m_fbo.id(), GL_COLOR_ATTACHMENT2, m_viewDepth.id(), 0);
    glNamedFramebufferTexture(m_fbo.id(), GL_DEPTH_ATTACHMENT, m_depth.id(), 0);
    m_activeDrawBuffers = -1;
}

void StandardRenderer::setDrawBuffers(bool auxiliary)
{
    // Attachments that are not listed are never written, whatever the fragment shader outputs.
    const int wanted = auxiliary ? 3 : (m_occlusion ? 2 : 1);
    if (wanted == m_activeDrawBuffers) return;
    const GLenum buffers[3] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2};
    glNamedFramebufferDrawBuffers(m_fbo.id(), wanted, buffers);
    m_activeDrawBuffers = wanted;
}

void StandardRenderer::generateHiZ(int width, int height)
{
    PF_GL("Hi-Z Pyramid");
    const DebugGroup label("Hi-Z Pyramid");
    m_hiz->use();
    m_hiz->setVec2("utexelDimensions", glm::vec2(1.0f / static_cast<float>(width), 1.0f / static_cast<float>(height)));
    glBindTextureUnit(0, m_depth.id());
    glBindImageTexture(1, m_hizTexture.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glDispatchCompute((width + HizTile - 1) / HizTile, (height + HizTile - 1) / HizTile, 1);
    // The culling shaders fetch the texture that has just been written with imageStore.
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
}

void StandardRenderer::render(Camera& camera, const render::FrameOptions& options)
{
    const GLuint noEntity[4] = {render::NO_ENTITY, 0u, 0u, 0u};
    const float clearColor[4] = {1.0f, 1.0f, 0.0f, 1.0f};
    const float clearDepth = 1.0f;
    const float farPlane[4] = {camera.getFar(), 0.0f, 0.0f, 0.0f};

    // Hi-Z of the previous frame, before the depth buffer is cleared.
    if (m_occlusion) generateHiZ(m_width, m_height);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BindSpheres, m_spheres.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BindVisibleSpheres, m_visibleSpheres.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BindCylinders, m_cylinders.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BindVisibleCylinders, m_visibleCylinders.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BindFrustumCounter, m_frustumCounter.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BindColors, m_colors.id());
    if (m_occlusion) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BindHistory, m_visibilityHistory.id());

    glBindFramebuffer(GL_FRAMEBUFFER, m_fbo.id());
    setDrawBuffers(options.auxiliaryTargets);
    glViewport(0, 0, m_width, m_height);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glEnable(GL_DEPTH_TEST);

    // Integer and float targets are cleared with their own typed commands. A draw buffer that
    // is not enabled ignores its clear.
    {
        PF_GL("Clear");
        const DebugGroup label("Clear");
        glClearBufferfv(GL_COLOR, 0, clearColor);
        glClearBufferfv(GL_DEPTH, 0, &clearDepth);
        glClearBufferuiv(GL_COLOR, 1, noEntity);
        if (options.auxiliaryTargets) glClearBufferfv(GL_COLOR, 2, farPlane);
    }

    Frustum frustum(camera);
    const glm::ivec2 screen(m_width, m_height);
    const int slot = static_cast<int>(m_frame % StatsSlots);
    const bool countFrustum = m_occlusion && m_countFrustum;
    if (m_occlusion) glBindTextureUnit(0, m_hizTexture.id());
    glBindVertexArray(m_emptyVao.id());

    for (int pass = 0; pass < 2; ++pass)
    {
        const bool spheres = pass == 0;
        const bool enabled = spheres ? options.spheres : options.cylinders;
        const int count = spheres ? m_sphereCount : m_cylinderCount;
        const GLuint command = spheres ? m_sphereCommand.id() : m_cylinderCommand.id();
        ComputeShader& cull = spheres ? *m_sphereCull : *m_cylinderCull;
        ShaderProgram& draw = spheres ? *m_sphereProgram : *m_cylinderProgram;
        const GLuint indexOffset = spheres ? 0u : static_cast<GLuint>(m_sphereCount);
        const GLuint zero = 0;

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, BindCommand, command);
        glClearNamedBufferSubData(command, GL_R32UI, 0, sizeof(GLuint), GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);
        if (m_occlusion)
            glClearNamedBufferData(m_frustumCounter.id(), GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);

        if (enabled && count > 0)
        {
            PF_GL(spheres ? "Sphere Culling" : "Cylinder Culling");
            const DebugGroup label(spheres ? "Sphere Culling" : "Cylinder Culling");
            cull.use();
            cull.setInt(spheres ? "sphereCount" : "cylinderCount", count);
            cull.setVec2I("screenResolution", screen);
            if (m_occlusion)
            {
                cull.setUint("indexOffset", indexOffset);
                cull.setInt("benchmark", countFrustum ? 1 : 0);
            }
            setCameraUniforms(cull, camera);
            setFrustumUniforms(cull, frustum);
            const int group = spheres ? m_settings.workGroupSizePerSphere : m_settings.workGroupSizePerCylinder;
            glDispatchCompute(static_cast<GLuint>((count + group - 1) / group), 1, 1);
        }
        // The index list is read by the vertex shader, the command by the indirect draw and
        // the counters by the copy into the stats ring.
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

        glCopyNamedBufferSubData(command, m_statsBuffer.id(), 0,
                                 slot * StatsSlotBytes + (spheres ? SphereDrawn : CylinderDrawn) * sizeof(GLuint),
                                 sizeof(GLuint));
        if (m_occlusion)
            glCopyNamedBufferSubData(m_frustumCounter.id(), m_statsBuffer.id(), 0,
                                     slot * StatsSlotBytes + (spheres ? SphereFrustum : CylinderFrustum) * sizeof(GLuint),
                                     sizeof(GLuint));

        if (enabled && count > 0)
        {
            PF_GL(spheres ? "Draw Spheres" : "Draw Cylinders");
            const DebugGroup label(spheres ? "Draw Spheres" : "Draw Cylinders");
            draw.use();
            draw.setMat4("proj", camera.getProjection());
            draw.setMat4("view", camera.getView());
            draw.setUint("indexOffset", indexOffset);
            draw.setBool("hasColors", m_hasColors);
            if (spheres)
                draw.setVec3("up", camera.getUp());
            else
                draw.setBool("caps", options.cylinderCaps);
            glBindBuffer(GL_DRAW_INDIRECT_BUFFER, command);
            glDrawArraysIndirect(GL_POINTS, nullptr);
            glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
        }
    }

    if (m_occlusion)
    {
        PF_GL("Pixel Count");
        const DebugGroup label("Pixel Count");
        glBindTextureUnit(0, 0);
        // Pixels per entity of this frame feed the next frame's culling.
        glBindImageTexture(0, m_entityId.id(), 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
        m_pixelCount->use();
        m_pixelCount->setVec2I("screenResolution", screen);
        glDispatchCompute((m_width + m_settings.workGroupSizePerPixelX - 1) / m_settings.workGroupSizePerPixelX,
                          (m_height + m_settings.workGroupSizePerPixelY - 1) / m_settings.workGroupSizePerPixelY, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    // The slot is only read once this fence has passed; an older unread one is dropped.
    if (m_statsFences[slot]) glDeleteSync(m_statsFences[slot]);
    m_statsFences[slot] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    m_statsFrustumCounted[slot] = countFrustum;
    ++m_frame;
}

void StandardRenderer::pollStats() const
{
    // Oldest slot first, so the newest finished frame wins. Never waits: a frame whose fence
    // has not passed yet is read on a later call.
    for (int i = 0; i < StatsSlots; ++i)
    {
        const int slot = static_cast<int>((m_frame + i) % StatsSlots);
        GLsync& fence = m_statsFences[slot];
        if (!fence) continue;
        const GLenum status = glClientWaitSync(fence, 0, 0);
        if (status != GL_ALREADY_SIGNALED && status != GL_CONDITION_SATISFIED) continue;
        glDeleteSync(fence);
        fence = nullptr;

        const GLuint* v = m_statsMapped + slot * 4;
        m_stats.drawnSpheres = static_cast<int>(v[SphereDrawn]);
        m_stats.drawnCylinders = static_cast<int>(v[CylinderDrawn]);
        // Without the extra counter the culled count is all there is, as before.
        const bool counted = m_statsFrustumCounted[slot];
        m_stats.visibleSpheres = counted ? static_cast<int>(v[SphereFrustum]) : m_stats.drawnSpheres;
        m_stats.visibleCylinders = counted ? static_cast<int>(v[CylinderFrustum]) : m_stats.drawnCylinders;
    }
}

render::RenderTargets StandardRenderer::targets() const
{
    return {m_fbo.id(), m_color.id(), m_viewDepth.id(), m_entityId.id()};
}

render::RenderStats StandardRenderer::stats() const
{
    pollStats();
    return m_stats;
}

std::vector<render::Param> StandardRenderer::params()
{
    render::Param count{"count_frustum", "Contar lo que está a la vista",
                        "Con descarte de lo oculto, cuenta también lo que pasó la primera prueba. Cuesta un poco.", false};
    count.get = [this] { return m_countFrustum; };
    count.set = [this](const render::ParamValue& value) { m_countFrustum = std::get<bool>(value); };
    count.enabled = [this] { return m_occlusion; };
    return {count};
}

void StandardRenderer::drawGui()
{
    if (!m_occlusion) ImGui::TextUnformatted("Frustum culling only");
}
