#include "fst_gpu_cylinders_renderer.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>

#include <imgui.h>

#include "render/profiling.h"
#include "utils/parallel/aux_functions.h"
#include "vis/gl/atomic64_support.h"

namespace fst
{

namespace
{

constexpr const char* kShaderDir = "assets/shaders/fst_parallel_attempt/gpu_cull/";
constexpr const char* kFragmentOutput = "assets/shaders/fst_parallel_attempt/gpu_cull/fragment_output.glsl";

// Values of the drawPass uniform of the draw shaders (see fragment_output.glsl).
constexpr int PASS_ATOMIC64 = 0;  // depth, shade and id in one 64-bit atomicMin
constexpr int PASS_DEPTH = 1;     // fallback, first pass: nearest depth only
constexpr int PASS_COLOR = 2;     // fallback, second pass: the owner of that depth writes its fragment

// Entity ids are packed in 28 bits (see fragment_output.glsl).
constexpr long long kMaxPackedEntities = 1ll << 28;

// These must match local_size_* in the shaders.
constexpr GLuint kGroupPerEntity = 256;
constexpr GLuint kGroupPerPixel = 16;
// Every work group of mipmap_gen.compute reduces a tile of 16x16 pixels into one texel.
constexpr int kHizTile = 16;

// Frames an entity keeps being drawn after it was last seen (see the cull shaders).
constexpr GLuint kHistoryFrames = 10;

// Binding points shared with the shaders.
constexpr GLuint kDepthBufferBinding = 3;
constexpr GLuint kPixelOwnershipBinding = 4;
constexpr GLuint kHistoryBinding = 5;
constexpr GLuint kSphereBinding = 6;
constexpr GLuint kCylinderBinding = 7;
constexpr GLuint kCounterBinding = 8;
constexpr GLuint kVisibilityBinding = 12;
constexpr GLuint kColorBinding = 13;

GLuint createBuffer(GLsizeiptr bytes, const void* data, GLbitfield flags = GL_DYNAMIC_STORAGE_BIT)
{
    GLuint id = 0;
    glCreateBuffers(1, &id);
    // storage cannot be empty
    glNamedBufferStorage(id, (std::max)(bytes, GLsizeiptr(16)), data, flags);
    return id;
}

GLuint createTexture(GLenum format, int width, int height)
{
    GLuint id = 0;
    glCreateTextures(GL_TEXTURE_2D, 1, &id);
    glTextureStorage2D(id, 1, format, width, height);
    glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(id, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(id, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return id;
}

GLuint groups(long long count, GLuint groupSize)
{
    return static_cast<GLuint>((count + groupSize - 1) / groupSize);
}

} // namespace

void FstGpuCylindersRenderer::GlObject::reset()
{
    if (m_id == 0) return;
    switch (m_kind)
    {
    case Kind::Buffer: glDeleteBuffers(1, &m_id); break;
    case Kind::Texture: glDeleteTextures(1, &m_id); break;
    case Kind::Framebuffer: glDeleteFramebuffers(1, &m_id); break;
    }
    m_id = 0;
}

FstGpuCylindersRenderer::FstGpuCylindersRenderer(const SceneSettings& settings)
    : m_occlusion(settings.withOcclusionCulling),
      m_atomic64(supportsShaderAtomicInt64()),
      m_spheresShader((std::string(kShaderDir) + (m_occlusion ? "sphere_culling.compute" : "sphere_culling_no_occ.compute")).c_str(),
                      "Spheres Shader", kFragmentOutput),
      m_cylindersShader((std::string(kShaderDir) + (m_occlusion ? "cylinder_culling.compute" : "cylinder_culling_no_occ.compute")).c_str(),
                        "Cylinders Shader", kFragmentOutput),
      m_cleaningShader((std::string(kShaderDir) + "set_to_black.compute").c_str(), "Cleaning Shader"),
      m_resolveShader((std::string(kShaderDir) + "resolve.compute").c_str(), "Resolve Shader")
{
    std::cout << "Depth/color race free path: "
              << (m_atomic64 ? "64-bit atomicMin (one pass)" : "depth pass + color pass (fallback)") << std::endl;

    if (m_occlusion)
    {
        m_hizShader = std::make_unique<ComputeShader>((std::string(kShaderDir) + "mipmap_gen.compute").c_str(), "Hi-Z Pyramid Shader");
        m_pixelCountShader = std::make_unique<ComputeShader>((std::string(kShaderDir) + "pixel_count.compute").c_str(), "Pixel Count Shader");
    }

    PF_MEMORY("counters");
    const GLuint zeros[4] = {0, 0, 0, 0};
    m_counters = GlObject(createBuffer(sizeof(zeros), zeros), GlObject::Kind::Buffer);

    const GLbitfield mapFlags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    const GLsizeiptr ringBytes = kStatsSlots * sizeof(zeros);
    m_statsRing = GlObject(createBuffer(ringBytes, nullptr, mapFlags), GlObject::Kind::Buffer);
    m_statsMapped = static_cast<const GLuint*>(glMapNamedBufferRange(m_statsRing.id(), 0, ringBytes, mapFlags));
    if (m_statsMapped == nullptr) throw std::runtime_error("fst: could not map the statistics buffer");
}

FstGpuCylindersRenderer::~FstGpuCylindersRenderer()
{
    for (GLsync& fence : m_statsFences)
        if (fence != nullptr) glDeleteSync(fence);
    // the ring is unmapped by deleting it
}

void FstGpuCylindersRenderer::releaseScene()
{
    m_sphereBuffer.reset();
    m_cylinderBuffer.reset();
    m_colorBuffer.reset();
    m_history.reset();
}

void FstGpuCylindersRenderer::setScene(const scene::SceneData& scene)
{
    const long long sphereCount = static_cast<long long>(scene.spheres.size());
    const long long cylinderCount = static_cast<long long>(scene.cylinders.size());
    if (sphereCount + cylinderCount >= kMaxPackedEntities)
        throw std::runtime_error("fst: more entities than the 28 bit ids of the packed depth buffer can address");
    if (!scene.colors.empty() && scene.colors.size() != scene.spheres.size())
        throw std::invalid_argument("fst: scene.colors must be empty or have one entry per sphere");

    GLint maxSsbo = 0;
    glGetIntegerv(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxSsbo);
    const long long sphereBytes = sphereCount * static_cast<long long>(sizeof(glm::vec4));
    const long long cylinderBytes = cylinderCount * static_cast<long long>(sizeof(CylinderIndex));
    if (sphereBytes > maxSsbo || cylinderBytes > maxSsbo)
        throw std::runtime_error("fst: the scene does not fit in one shader storage block");

    PF_MEMORY("scene");
    releaseScene();
    m_sphereCount = static_cast<int>(sphereCount);
    m_cylinderCount = static_cast<int>(cylinderCount);
    m_hasColors = !scene.colors.empty();

    m_sphereBuffer = GlObject(createBuffer(sphereBytes, scene.spheres.data()), GlObject::Kind::Buffer);
    m_cylinderBuffer = GlObject(createBuffer(cylinderBytes, scene.cylinders.data()), GlObject::Kind::Buffer);
    // without colors a 16 byte dummy keeps the binding valid; resolve never reads it
    m_colorBuffer = GlObject(createBuffer(m_hasColors ? sphereCount * static_cast<long long>(sizeof(uint32_t)) : 0,
                                          m_hasColors ? scene.colors.data() : nullptr),
                             GlObject::Kind::Buffer);

    if (m_occlusion)
    {
        // frames and pixels both start at kHistoryFrames: everything is drawn at first
        const long long entities = sphereCount + cylinderCount;
        m_history = GlObject(createBuffer(2 * entities * static_cast<long long>(sizeof(GLuint)), nullptr), GlObject::Kind::Buffer);
        const GLuint initial = kHistoryFrames;
        glClearNamedBufferData(m_history.id(), GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, &initial);
        m_hizNeedsClear = true;
    }
}

bool FstGpuCylindersRenderer::updateSpheres(const std::vector<glm::vec4>& spheres)
{
    if (static_cast<int>(spheres.size()) != m_sphereCount || m_sphereBuffer.id() == 0) return false;
    if (m_sphereCount > 0)
        glNamedBufferSubData(m_sphereBuffer.id(), 0, spheres.size() * sizeof(glm::vec4), spheres.data());
    // The visibility history is kept: it is measured again every frame, and an entity that
    // moved into view is handled like one that appears when the camera moves.
    return true;
}

void FstGpuCylindersRenderer::resize(int width, int height)
{
    m_width = (std::max)(1, width);
    m_height = (std::max)(1, height);
    createScreenResources();
}

void FstGpuCylindersRenderer::createScreenResources()
{
    const long long pixels = static_cast<long long>(m_width) * m_height;

    PF_MEMORY("screen");
    m_color = GlObject(createTexture(GL_RGBA8, m_width, m_height), GlObject::Kind::Texture);
    m_viewDepth = GlObject(createTexture(GL_R32F, m_width, m_height), GlObject::Kind::Texture);
    m_entityId = GlObject(createTexture(GL_R32UI, m_width, m_height), GlObject::Kind::Texture);

    GLuint fbo = 0;
    glCreateFramebuffers(1, &fbo);
    m_framebuffer = GlObject(fbo, GlObject::Kind::Framebuffer);
    glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, m_color.id(), 0);
    if (glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("fst: the color framebuffer is not complete");

    // per pixel nearest fragment: depth, entity id and shade (see fragment_output.glsl)
    m_visibilityWords = GlObject(createBuffer(pixels * 2 * sizeof(GLuint), nullptr), GlObject::Kind::Buffer);
    m_depthBuffer = GlObject(createBuffer(pixels * sizeof(GLuint), nullptr), GlObject::Kind::Buffer);

    if (m_occlusion)
    {
        m_pixelOwnership = GlObject(createBuffer(pixels * sizeof(GLuint), nullptr), GlObject::Kind::Buffer);
        m_depthData = GlObject(createTexture(GL_R32F, m_width, m_height), GlObject::Kind::Texture);
        m_hizWidth = (m_width + kHizTile - 1) / kHizTile;
        m_hizHeight = (m_height + kHizTile - 1) / kHizTile;
        m_hiz = GlObject(createTexture(GL_R32F, m_hizWidth, m_hizHeight), GlObject::Kind::Texture);
        m_hizNeedsClear = true;
    }
}

void FstGpuCylindersRenderer::pollStats()
{
    while (m_statsPending > 0)
    {
        GLsync& fence = m_statsFences[m_statsTail];
        const GLenum state = glClientWaitSync(fence, 0, 0);
        if (state != GL_ALREADY_SIGNALED && state != GL_CONDITION_SATISFIED) break;

        const GLuint* slot = m_statsMapped + 4 * m_statsTail;
        m_stats.visibleSpheres = static_cast<int>(slot[0]);
        m_stats.visibleCylinders = static_cast<int>(slot[2]);
        // without occlusion culling everything that passed the frustum is drawn
        m_stats.drawnSpheres = static_cast<int>(m_occlusion ? slot[1] : slot[0]);
        m_stats.drawnCylinders = static_cast<int>(m_occlusion ? slot[3] : slot[2]);

        glDeleteSync(fence);
        fence = nullptr;
        m_statsTail = (m_statsTail + 1) % kStatsSlots;
        --m_statsPending;
    }
}

void FstGpuCylindersRenderer::recordStats()
{
    if (m_statsPending == kStatsSlots) return;  // the GPU is behind: skip this frame's sample
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    glCopyNamedBufferSubData(m_counters.id(), m_statsRing.id(), 0, m_statsHead * 4 * sizeof(GLuint), 4 * sizeof(GLuint));
    m_statsFences[m_statsHead] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    m_statsHead = (m_statsHead + 1) % kStatsSlots;
    ++m_statsPending;
}

void FstGpuCylindersRenderer::dispatchEntities(Camera& camera, const render::FrameOptions& options, int drawPass)
{
    const bool countStats = drawPass != PASS_COLOR;
    const glm::ivec2 resolution(m_width, m_height);
    Frustum frustum(camera);

    if (options.spheres && m_sphereCount > 0)
    {
        m_spheresShader.use();
        if (drawPass != PASS_COLOR)
        {
            m_spheresShader.setInt("sphereCount", m_sphereCount);
            m_spheresShader.setFloat("far", camera.getFar());
            m_spheresShader.setUint("visibilityFrameBufferIndexOffset", 0);
            m_spheresShader.setVec2I("screenResolution", resolution.x, resolution.y);
            m_spheresShader.setUint("counterBase", 0);
            setFrustumUniforms(m_spheresShader, frustum);
            setCameraUniforms(m_spheresShader, camera);
        }
        m_spheresShader.setInt("drawPass", drawPass);
        m_spheresShader.setInt("countStats", countStats ? 1 : 0);
        dispatchComputeShaderWithLabel(groups(m_sphereCount, kGroupPerEntity), 1, "Sphere Shader", GL_SHADER_STORAGE_BARRIER_BIT);
    }

    if (options.cylinders && m_cylinderCount > 0)
    {
        m_cylindersShader.use();
        if (drawPass != PASS_COLOR)
        {
            m_cylindersShader.setInt("cylinderCount", m_cylinderCount);
            m_cylindersShader.setFloat("far", camera.getFar());
            m_cylindersShader.setUint("visibilityFrameBufferIndexOffset", static_cast<unsigned int>(m_sphereCount));
            m_cylindersShader.setVec2I("screenResolution", resolution.x, resolution.y);
            m_cylindersShader.setUint("counterBase", 2);
            m_cylindersShader.setInt("caps", options.cylinderCaps ? 1 : 0);
            setFrustumUniforms(m_cylindersShader, frustum);
            setCameraUniforms(m_cylindersShader, camera);
        }
        m_cylindersShader.setInt("drawPass", drawPass);
        m_cylindersShader.setInt("countStats", countStats ? 1 : 0);
        dispatchComputeShaderWithLabel(groups(m_cylinderCount, kGroupPerEntity), 1, "Cylinder Shader",
                                       GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    }
}

void FstGpuCylindersRenderer::render(Camera& camera, const render::FrameOptions& options)
{
    pollStats();

    const float far = camera.getFar();
    const GLuint pixelGroupsX = groups(m_width, kGroupPerPixel);
    const GLuint pixelGroupsY = groups(m_height, kGroupPerPixel);

    // This pipeline owns these binding points for the duration of the frame.
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, kDepthBufferBinding, m_depthBuffer.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, kPixelOwnershipBinding, m_pixelOwnership.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, kHistoryBinding, m_history.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, kSphereBinding, m_sphereBuffer.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, kCylinderBinding, m_cylinderBuffer.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, kCounterBinding, m_counters.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, kVisibilityBinding, m_visibilityWords.id());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, kColorBinding, m_colorBuffer.id());

    if (m_occlusion)
    {
        if (m_hizNeedsClear)
        {
            // nothing hides anything before the first frame was resolved
            glClearTexImage(m_depthData.id(), 0, GL_RED, GL_FLOAT, &far);
            m_hizNeedsClear = false;
        }
        m_hizShader->use();
        glBindTextureUnit(1, m_depthData.id());
        glBindImageTexture(2, m_hiz.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        m_hizShader->setVec2("utexelDimensions", 1.0f / static_cast<float>(m_width), 1.0f / static_cast<float>(m_height));
        dispatchComputeShaderWithLabel(pixelGroupsX, pixelGroupsY, "Downsampling Shader", GL_TEXTURE_FETCH_BARRIER_BIT);
        // the cull shaders sample the pyramid
        glBindTextureUnit(2, m_hiz.id());
    }

    m_cleaningShader.use();
    m_cleaningShader.setFloat("far", far);
    m_cleaningShader.setVec2I("screenResolution", m_width, m_height);
    dispatchComputeShaderWithLabel(pixelGroupsX, pixelGroupsY, "Cleaning Shader", GL_SHADER_STORAGE_BARRIER_BIT);

    const GLuint zeros[4] = {0, 0, 0, 0};
    glClearNamedBufferSubData(m_counters.id(), GL_R32UI, 0, sizeof(zeros), GL_RED_INTEGER, GL_UNSIGNED_INT, zeros);

    const int firstPass = m_atomic64 ? PASS_ATOMIC64 : PASS_DEPTH;
    dispatchEntities(camera, options, firstPass);
    if (!m_atomic64) dispatchEntities(camera, options, PASS_COLOR);
    recordStats();

    // turns the nearest fragment of every pixel into color (and the other targets)
    glBindImageTexture(0, m_color.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
    glBindImageTexture(1, m_depthData.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glBindImageTexture(3, m_viewDepth.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glBindImageTexture(4, m_entityId.id(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);
    m_resolveShader.use();
    m_resolveShader.setVec2I("screenResolution", m_width, m_height);
    m_resolveShader.setFloat("far", far);
    m_resolveShader.setInt("writeOcclusionData", m_occlusion ? 1 : 0);
    m_resolveShader.setInt("writeAuxiliary", options.auxiliaryTargets ? 1 : 0);
    m_resolveShader.setInt("useColors", m_hasColors ? 1 : 0);
    m_resolveShader.setInt("sphereCount", m_sphereCount);
    setCameraUniforms(m_resolveShader, camera);
    // the image is read by the viewer (blit, screenshots, post effects) and the Hi-Z pass
    // of the next frame samples the depth
    dispatchComputeShaderWithLabel(pixelGroupsX, pixelGroupsY, "Resolve Shader",
        GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT |
        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);

    if (m_occlusion)
    {
        m_pixelCountShader->use();
        m_pixelCountShader->setVec2I("screenResolution", m_width, m_height);
        dispatchComputeShaderWithLabel(pixelGroupsX, pixelGroupsY, "Pixel Count Shader", GL_SHADER_STORAGE_BARRIER_BIT);
    }
}

render::RenderTargets FstGpuCylindersRenderer::targets() const
{
    render::RenderTargets t;
    t.framebuffer = m_framebuffer.id();
    t.color = m_color.id();
    t.viewDepth = m_viewDepth.id();
    t.entityId = m_entityId.id();
    return t;
}

render::RenderStats FstGpuCylindersRenderer::stats() const
{
    return m_stats;
}

void FstGpuCylindersRenderer::drawGui()
{
    ImGui::Text("Occlusion culling: %s", m_occlusion ? "on" : "off");
    ImGui::Text("Depth/color path: %s", m_atomic64 ? "64-bit atomicMin" : "two passes");
}

} // namespace fst
