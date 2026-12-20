#include "snd_renderer.h"

#include <algorithm>
#include <stdexcept>

#include "algorithms/frustum_cull.h"
#include "render/profiling.h"
#include "utils/parallel/aux_functions.h"

namespace snd
{
namespace
{

constexpr const char* kShaderDir = "assets/shaders/snd_parallel_attempt/gpu_cull/";

// Work group sizes are fixed in the shaders.
constexpr GLuint kTile = 16;           // intersection, clear and auxiliary passes: 16x16 pixels
constexpr GLuint kEntitiesPerGroup = 256;
constexpr GLuint kHizTile = 16;        // one Hi-Z texel covers 16x16 pixels

// Same layout as the structs of the shaders (std430).
struct SphereBillboard
{
    glm::vec4 sphPosR;
    glm::vec2 minCorner;
    glm::vec2 maxCorner;
    uint32_t index;
    int32_t padding[3];
};
struct CylinderBillboard
{
    glm::vec4 paR;
    glm::vec4 pbR;
    glm::vec2 corners[4];
    uint32_t index;
    int32_t padding[3];
};
static_assert(sizeof(SphereBillboard) == 48, "SphereBillboard must match the shader struct");
static_assert(sizeof(CylinderBillboard) == 80, "CylinderBillboard must match the shader struct");

GLuint groups(int count, GLuint perGroup)
{
    return (static_cast<GLuint>(count) + perGroup - 1) / perGroup;
}

// Immutable-free allocation so setScene can resize a buffer in place.
void allocate(const GlBuffer& buffer, size_t bytes, const void* data, GLenum usage)
{
    glNamedBufferData(buffer.id(), static_cast<GLsizeiptr>((std::max<size_t>)(bytes, 4)), data, usage);
}

void setupTexture(const GlTexture& texture, GLenum format, int width, int height)
{
    glTextureStorage2D(texture.id(), 1, format, width, height);
    glTextureParameteri(texture.id(), GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(texture.id(), GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(texture.id(), GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(texture.id(), GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

} // namespace

SndRenderer::SndRenderer(const SceneSettings& settings)
    : m_occlusion(settings.withOcclusionCulling)
{
    createShaders();

    PF_MEMORY("counters");
    m_spheres.recreate();
    m_cylinders.recreate();
    m_colors.recreate();
    m_sphereBillboards.recreate();
    m_cylinderBillboards.recreate();
    m_visibility.recreate();
    m_ownership.recreate();
    m_counters.recreate();
    m_statsRing.recreate();
    m_framebuffer.recreate();
    m_color.recreate();
    m_depth.recreate();
    m_hiz2d.recreate();
    m_viewDepth.recreate();
    m_entityId.recreate();

    // Every counter sits at its own aligned offset so it can be bound as a separate SSBO range.
    GLint alignment = 0;
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &alignment);
    m_counterStride = (std::max)(alignment, 4);
    allocate(m_counters, static_cast<size_t>(m_counterStride) * CounterCount, nullptr, GL_DYNAMIC_COPY);

    const GLbitfield flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    glNamedBufferStorage(m_statsRing.id(), kRingSize * CounterCount * sizeof(GLuint), nullptr, flags);
    m_statsMapped = static_cast<const GLuint*>(
        glMapNamedBufferRange(m_statsRing.id(), 0, kRingSize * CounterCount * sizeof(GLuint), flags));
    if (m_statsMapped == nullptr)
        throw std::runtime_error("snd: cannot map the statistics buffer");
}

SndRenderer::~SndRenderer()
{
    for (StatsSlot& slot : m_slots)
        if (slot.fence != nullptr) glDeleteSync(slot.fence);
    if (m_statsRing) glUnmapNamedBuffer(m_statsRing.id());
}

void SndRenderer::createShaders()
{
    const std::string dir = kShaderDir;
    const std::string suffix = m_occlusion ? "" : "_no_occ";
    auto load = [&](const std::string& file, const char* name) {
        return std::make_unique<ComputeShader>((dir + file).c_str(), name);
    };
    m_clear = load("set_to_black.compute", "Cleaning Shader");
    m_sphExtract = load("sph_bbox_ext_cull" + suffix + ".compute", "Spheres Bbox Extraction Shader");
    m_sphIntersect = load("sph_bbox_int_cull.compute", "Spheres Bbox Intersection Shader");
    m_cylExtract = load("cyl_bbox_ext_cull" + suffix + ".compute", "Cylinders Bbox Extraction Shader");
    m_cylIntersect = load("cyl_bbox_int_cull.compute", "Cylinders Bbox Intersection Shader");
    m_aux = load("aux_targets.compute", "Auxiliary Targets Shader");
    if (m_occlusion)
    {
        m_hiz = load("mipmap_gen.compute", "Hiz Pyramid Shader");
        m_pixelCount = load("pixel_count.compute", "Pixel Count Shader");
    }
}

void SndRenderer::setScene(const scene::SceneData& scene)
{
    if (!scene.colors.empty() && scene.colors.size() != scene.spheres.size())
        throw std::invalid_argument("snd: scene.colors needs one entry per sphere");

    m_sphereCount = static_cast<int>(scene.spheres.size());
    m_cylinderCount = static_cast<int>(scene.cylinders.size());
    m_hasColors = !scene.colors.empty();

    PF_MEMORY("scene");
    allocate(m_spheres, scene.spheres.size() * sizeof(glm::vec4), scene.spheres.data(), GL_DYNAMIC_DRAW);
    allocate(m_cylinders, scene.cylinders.size() * sizeof(CylinderIndex), scene.cylinders.data(), GL_STATIC_DRAW);
    allocate(m_colors, scene.colors.size() * sizeof(uint32_t), scene.colors.data(), GL_STATIC_DRAW);
    allocate(m_sphereBillboards, scene.spheres.size() * sizeof(SphereBillboard), nullptr, GL_DYNAMIC_COPY);
    allocate(m_cylinderBillboards, scene.cylinders.size() * sizeof(CylinderBillboard), nullptr, GL_DYNAMIC_COPY);

    if (m_occlusion)
    {
        allocate(m_visibility, 2 * (scene.spheres.size() + scene.cylinders.size()) * sizeof(GLuint), nullptr,
                 GL_DYNAMIC_COPY);
        clearVisibilityHistory();
    }
    m_hasScene = true;
}

void SndRenderer::clearVisibilityHistory() const
{
    // Everything starts as "was visible during the last frames", like the first frame of the app.
    const GLuint initial = 10;
    glClearNamedBufferData(m_visibility.id(), GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &initial);
}

bool SndRenderer::updateSpheres(const std::vector<glm::vec4>& spheres)
{
    if (!m_hasScene || static_cast<int>(spheres.size()) != m_sphereCount) return false;
    if (m_sphereCount > 0)
        glNamedBufferSubData(m_spheres.id(), 0, static_cast<GLsizeiptr>(spheres.size() * sizeof(glm::vec4)),
                             spheres.data());
    // Moved atoms invalidate what the last frames said about their visibility.
    if (m_occlusion) clearVisibilityHistory();
    return true;
}

void SndRenderer::resize(int width, int height)
{
    m_width = (std::max)(width, 1);
    m_height = (std::max)(height, 1);

    PF_MEMORY("screen");
    m_color.recreate();
    setupTexture(m_color, GL_RGBA8, m_width, m_height);
    m_depth.recreate();
    setupTexture(m_depth, GL_R32F, m_width, m_height);
    m_viewDepth.recreate();
    setupTexture(m_viewDepth, GL_R32F, m_width, m_height);
    m_entityId.recreate();
    setupTexture(m_entityId, GL_R32UI, m_width, m_height);
    m_hiz2d.recreate();
    setupTexture(m_hiz2d, GL_R32F, static_cast<int>(groups(m_width, kHizTile)),
                 static_cast<int>(groups(m_height, kHizTile)));

    allocate(m_ownership, static_cast<size_t>(m_width) * m_height * sizeof(GLuint), nullptr, GL_DYNAMIC_COPY);

    m_framebuffer.recreate();
    glNamedFramebufferTexture(m_framebuffer.id(), GL_COLOR_ATTACHMENT0, m_color.id(), 0);
    if (glCheckNamedFramebufferStatus(m_framebuffer.id(), GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("snd: incomplete framebuffer");
    m_depthNeedsInit = true;
}

render::RenderTargets SndRenderer::targets() const
{
    return {m_framebuffer.id(), m_color.id(), m_viewDepth.id(), m_entityId.id()};
}

void SndRenderer::bindCounter(GLuint binding, Counter counter) const
{
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, binding, m_counters.id(),
                      static_cast<GLintptr>(counter) * m_counterStride, sizeof(GLuint));
}

void SndRenderer::readFinishedStats()
{
    // Oldest slot first, so the newest finished frame wins. Never waits.
    for (int i = 0; i < kRingSize; i++)
    {
        StatsSlot& slot = m_slots[(m_nextSlot + i) % kRingSize];
        if (slot.fence == nullptr) continue;
        const GLenum state = glClientWaitSync(slot.fence, 0, 0);
        if (state != GL_ALREADY_SIGNALED && state != GL_CONDITION_SATISFIED) continue;
        glDeleteSync(slot.fence);
        slot.fence = nullptr;

        const GLuint* values = m_statsMapped + (m_nextSlot + i) % kRingSize * CounterCount;
        m_stats.drawnSpheres = static_cast<int>(values[SphereBillboards]);
        m_stats.drawnCylinders = static_cast<int>(values[CylinderBillboards]);
        // without occlusion culling nothing is discarded after the frustum
        m_stats.visibleSpheres = m_occlusion ? static_cast<int>(values[SphereFrustum]) : m_stats.drawnSpheres;
        m_stats.visibleCylinders = m_occlusion ? static_cast<int>(values[CylinderFrustum]) : m_stats.drawnCylinders;
    }
}

void SndRenderer::queueStatsCopy()
{
    StatsSlot& slot = m_slots[m_nextSlot];
    if (slot.fence != nullptr) return;  // the GPU is still behind: skip this frame instead of waiting
    for (int c = 0; c < CounterCount; c++)
        glCopyNamedBufferSubData(m_counters.id(), m_statsRing.id(), static_cast<GLintptr>(c) * m_counterStride,
                                 static_cast<GLintptr>((m_nextSlot * CounterCount + c) * sizeof(GLuint)),
                                 sizeof(GLuint));
    slot.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    m_nextSlot = (m_nextSlot + 1) % kRingSize;
}

void SndRenderer::render(Camera& camera, const render::FrameOptions& options)
{
    if (!m_hasScene || !m_framebuffer) return;
    readFinishedStats();

    const bool writeOwnership = m_occlusion || options.auxiliaryTargets;
    const float far = camera.getFar();
    const glm::ivec2 resolution(m_width, m_height);
    const GLuint tilesX = groups(m_width, kTile);
    const GLuint tilesY = groups(m_height, kTile);
    Frustum frustum(camera);

    if (m_depthNeedsInit)
    {
        glClearTexImage(m_depth.id(), 0, GL_RED, GL_FLOAT, &far);
        m_depthNeedsInit = false;
    }

    glBindImageTexture(0, m_color.id(), 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    glBindImageTexture(1, m_depth.id(), 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, m_ownership.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, m_visibility.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, m_spheres.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, m_sphereBillboards.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, m_cylinders.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, m_cylinderBillboards.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 12, m_colors.id());

    if (m_occlusion)
    {
        // Hi-Z of the previous frame, built before the depth is cleared
        m_hiz->use();
        glBindTextureUnit(1, m_depth.id());
        glBindImageTexture(2, m_hiz2d.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        m_hiz->setVec2("utexelDimensions", glm::vec2(1.0f / m_width, 1.0f / m_height));
        dispatchComputeShaderWithLabel(groups(m_width, kHizTile), groups(m_height, kHizTile), "Downsampling Shader",
                                       GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        glBindTextureUnit(2, m_hiz2d.id());
    }

    m_clear->use();
    m_clear->setFloat("far", far);
    m_clear->setVec2I("screenResolution", resolution);
    m_clear->setBool("clearOwnership", writeOwnership);
    dispatchComputeShaderWithLabel(tilesX, tilesY, "Cleaning Shader",
                                   GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

    // counters of this frame; a clear needs no readback
    const GLuint zero = 0;
    glClearNamedBufferData(m_counters.id(), GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

    if (options.spheres && m_sphereCount > 0)
    {
        bindCounter(8, SphereBillboards);
        bindCounter(11, SphereFrustum);

        m_sphExtract->use();
        m_sphExtract->setInt("sphereCount", m_sphereCount);
        m_sphExtract->setUint("visibilityFrameBufferIndexOffset", 0);
        m_sphExtract->setVec2I("screenResolution", resolution);
        m_sphExtract->setFloat("far", far);
        setFrustumUniforms(*m_sphExtract, frustum);
        setCameraUniforms(*m_sphExtract, camera);
        dispatchComputeShaderWithLabel(groups(m_sphereCount, kEntitiesPerGroup), 1, "Sphere Bbox Extraction Shader",
                                       GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

        m_sphIntersect->use();
        m_sphIntersect->setFloat("far", far);
        m_sphIntersect->setVec2I("screenResolution", resolution);
        m_sphIntersect->setBool("writeOwnership", writeOwnership);
        m_sphIntersect->setBool("useColors", m_hasColors);
        setCameraUniforms(*m_sphIntersect, camera);
        dispatchComputeShaderWithLabel(tilesX, tilesY, "Sphere Bbox Intersection Shader",
                                       GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    }

    if (options.cylinders && m_cylinderCount > 0)
    {
        bindCounter(8, CylinderBillboards);
        bindCounter(11, CylinderFrustum);

        m_cylExtract->use();
        m_cylExtract->setInt("cylinderCount", m_cylinderCount);
        m_cylExtract->setUint("visibilityFrameBufferIndexOffset", static_cast<GLuint>(m_sphereCount));
        m_cylExtract->setUint("entityOffset", static_cast<GLuint>(m_sphereCount));
        m_cylExtract->setVec2I("screenResolution", resolution);
        m_cylExtract->setFloat("far", far);
        m_cylExtract->setBool("caps", options.cylinderCaps);
        setFrustumUniforms(*m_cylExtract, frustum);
        setCameraUniforms(*m_cylExtract, camera);
        dispatchComputeShaderWithLabel(groups(m_cylinderCount, kEntitiesPerGroup), 1, "Cylinder Bbox Extraction Shader",
                                       GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

        m_cylIntersect->use();
        m_cylIntersect->setFloat("far", far);
        m_cylIntersect->setVec2I("screenResolution", resolution);
        m_cylIntersect->setBool("writeOwnership", writeOwnership);
        m_cylIntersect->setBool("useColors", m_hasColors);
        m_cylIntersect->setBool("caps", options.cylinderCaps);
        m_cylIntersect->setUint("entityOffset", static_cast<GLuint>(m_sphereCount));
        setCameraUniforms(*m_cylIntersect, camera);
        dispatchComputeShaderWithLabel(tilesX, tilesY, "Cylinder Bbox Intersection Shader",
                                       GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    }

    if (m_occlusion)
    {
        // how many pixels each entity won, for the next frame's occlusion test
        m_pixelCount->use();
        m_pixelCount->setVec2I("screenResolution", resolution);
        dispatchComputeShaderWithLabel(tilesX, tilesY, "Pixel Count Shader", GL_SHADER_STORAGE_BARRIER_BIT);
    }

    if (options.auxiliaryTargets)
    {
        glBindImageTexture(3, m_viewDepth.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        glBindImageTexture(4, m_entityId.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);
        m_aux->use();
        m_aux->setFloat("far", far);
        m_aux->setVec2I("screenResolution", resolution);
        setCameraUniforms(*m_aux, camera);
        dispatchComputeShaderWithLabel(tilesX, tilesY, "Auxiliary Targets Shader", 0);
    }

    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT);
    queueStatsCopy();
}

} // namespace snd
