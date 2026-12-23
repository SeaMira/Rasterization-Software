#include "cylinder_projection_cpu_renderer.h"

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <stdexcept>


#include "algorithms/frustum_cull.h"
#include "render/profiling.h"
#include "utils/sequential/aux_functions_cylinder.h"
#include "utils/sequential/aux_functions_sphere.h"

namespace
{
// Clear color of every pipeline (opaque yellow, 0xAARRGGBB).
constexpr uint32_t BACKGROUND = 0xFFFFFF00u;
} // namespace

CpuRenderer::CpuRenderer(const SceneSettings& settings)
    : m_occlusionCulling(settings.withOcclusionCulling),
      m_hizLevels(settings.downsampleLevel),
      m_hizShownLevel(settings.downsampleLevel)
{
}

CpuRenderer::~CpuRenderer()
{
    releaseTargets();
}

void CpuRenderer::releaseTargets()
{
    if (m_fbo) glDeleteFramebuffers(1, &m_fbo);
    const GLuint textures[] = {m_colorTex, m_viewDepthTex, m_entityIdTex};
    glDeleteTextures(3, textures);  // zero names are ignored
    const GLuint buffers[] = {m_colorPbo, m_viewDepthPbo, m_entityIdPbo};
    glDeleteBuffers(3, buffers);
    m_fbo = m_colorTex = m_viewDepthTex = m_entityIdTex = 0;
    m_colorPbo = m_viewDepthPbo = m_entityIdPbo = 0;
}

void CpuRenderer::setScene(const scene::SceneData& scene)
{
    m_spheres = scene.spheres;
    m_cylinders = scene.cylinders;
    m_colors = scene.colors;
    if (!m_colors.empty() && m_colors.size() != m_spheres.size())
        throw std::runtime_error("CpuRenderer: scene.colors must be empty or have one entry per sphere");
    resetOcclusionState();
}

bool CpuRenderer::updateSpheres(const std::vector<glm::vec4>& spheres)
{
    if (spheres.size() != m_spheres.size()) return false;
    m_spheres = spheres;
    return true;
}

void CpuRenderer::resetOcclusionState()
{
    m_sphereGraceLast.assign(m_spheres.size(), 0);
    m_sphereGrace.assign(m_spheres.size(), 10);
    m_cylinderGraceLast.assign(m_cylinders.size(), 0);
    m_cylinderGrace.assign(m_cylinders.size(), 10);
    m_ownedPixels.clear();
    std::fill(m_pixelOwner.begin(), m_pixelOwner.end(), -1);
    m_hizReady = false;
}

void CpuRenderer::resize(int width, int height)
{
    releaseTargets();
    m_width = width;
    m_height = height;
    const size_t pixels = static_cast<size_t>(width) * height;

    m_color.assign(pixels, BACKGROUND);
    m_depth.assign(pixels, FLT_MAX);
    m_entityId.assign(pixels, render::NO_ENTITY);
    m_viewDepth.assign(pixels, 0.0f);
    m_pixelOwner.assign(pixels, -1);
    m_ownedPixels.clear();
    m_hizReady = false;

    auto makeTexture = [&](GLenum internalFormat) {
        GLuint texture = 0;
        glCreateTextures(GL_TEXTURE_2D, 1, &texture);
        glTextureStorage2D(texture, 1, internalFormat, width, height);
        glTextureParameteri(texture, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTextureParameteri(texture, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTextureParameteri(texture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTextureParameteri(texture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        return texture;
    };
    auto makeBuffer = [&]() {
        GLuint buffer = 0;
        glCreateBuffers(1, &buffer);
        glNamedBufferData(buffer, static_cast<GLsizeiptr>(pixels * 4), nullptr, GL_STREAM_DRAW);
        return buffer;
    };

    PF_MEMORY("screen");
    m_colorTex = makeTexture(GL_RGBA8);
    m_viewDepthTex = makeTexture(GL_R32F);
    m_entityIdTex = makeTexture(GL_R32UI);
    m_colorPbo = makeBuffer();
    m_viewDepthPbo = makeBuffer();
    m_entityIdPbo = makeBuffer();

    // Defined contents before the first frame that needs them.
    const float zero = 0.0f;
    const GLuint none = render::NO_ENTITY;
    glClearTexImage(m_viewDepthTex, 0, GL_RED, GL_FLOAT, &zero);
    glClearTexImage(m_entityIdTex, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &none);

    glCreateFramebuffers(1, &m_fbo);
    glNamedFramebufferTexture(m_fbo, GL_COLOR_ATTACHMENT0, m_colorTex, 0);
    if (glCheckNamedFramebufferStatus(m_fbo, GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("CpuRenderer: incomplete framebuffer");
}

render::RenderTargets CpuRenderer::targets() const
{
    return {m_fbo, m_colorTex, m_viewDepthTex, m_entityIdTex};
}

// Copies the rows into the pixel buffer flipped (the CPU buffers have row 0 at the top, GL
// textures at the bottom) and uploads from it. The buffer is orphaned, so the driver never
// waits for the previous frame's upload.
template <class T>
void CpuRenderer::upload(GLuint pbo, GLuint texture, const std::vector<T>& rows, GLenum format, GLenum type)
{
    static_assert(sizeof(T) == 4);
    const size_t rowBytes = static_cast<size_t>(m_width) * sizeof(T);
    void* dst = glMapNamedBufferRange(pbo, 0, static_cast<GLsizeiptr>(rowBytes * m_height),
                                      GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT);
    if (!dst) throw std::runtime_error("CpuRenderer: cannot map the pixel buffer");
    for (int y = 0; y < m_height; ++y)
        std::memcpy(static_cast<char*>(dst) + y * rowBytes,
                    rows.data() + static_cast<size_t>(m_height - 1 - y) * m_width, rowBytes);
    glUnmapNamedBuffer(pbo);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glTextureSubImage2D(texture, 0, 0, 0, m_width, m_height, format, type, nullptr);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
}

void CpuRenderer::render(Camera& camera, const render::FrameOptions& options)
{
    {
        PF_CPU("Clear");
        std::fill(m_color.begin(), m_color.end(), BACKGROUND);
        std::fill(m_depth.begin(), m_depth.end(), FLT_MAX);
        if (options.auxiliaryTargets)
        {
            std::fill(m_entityId.begin(), m_entityId.end(), render::NO_ENTITY);
            std::fill(m_viewDepth.begin(), m_viewDepth.end(), camera.getFar());
        }
    }

    if (m_occlusionCulling)
        drawWithOcclusionCulling(camera, options);
    else
        drawWithoutOcclusionCulling(camera, options);

    PF_GL("Upload");
    // The color buffer holds 0xAARRGGBB: BGRA bytes in memory on little endian.
    upload(m_colorPbo, m_colorTex, m_color, GL_BGRA, GL_UNSIGNED_BYTE);
    if (options.auxiliaryTargets)
    {
        upload(m_viewDepthPbo, m_viewDepthTex, m_viewDepth, GL_RED, GL_FLOAT);
        upload(m_entityIdPbo, m_entityIdTex, m_entityId, GL_RED_INTEGER, GL_UNSIGNED_INT);
    }
}

void CpuRenderer::drawWithoutOcclusionCulling(Camera& cam, const render::FrameOptions& options)
{
    PF_CPU("Rasterize");
    const glm::mat4 proj = cam.getProjection();
    const glm::mat4 view = cam.getView();
    const glm::vec3 up = cam.getUp();
    const glm::vec3 right = cam.getRight();
    const glm::vec3 front = cam.getFront();
    const glm::vec3 camPos = cam.getPosition();
    const float fov = cam.getFov();
    const Frustum frustum(cam);

    const bool aux = options.auxiliaryTargets;
    const bool colored = !m_colors.empty();
    const uint32_t sphereCount = static_cast<uint32_t>(m_spheres.size());

    int visibleCylinders = 0;
    if (options.cylinders)
    {
        for (size_t i = 0; i < m_cylinders.size(); ++i)
        {
            const CylinderIndex& cyl = m_cylinders[i];
            const glm::vec3 pa(m_spheres[cyl.sphereIndexA]);
            const glm::vec3 pb(m_spheres[cyl.sphereIndexB]);
            if (!frustum.isCylinderInside(pa, pb, cyl.radius)) continue;
            ++visibleCylinders;

            RasterExtras ex;
            ex.useColor = colored;
            if (colored)
            {
                ex.colorA = m_colors[cyl.sphereIndexA];
                ex.colorB = m_colors[cyl.sphereIndexB];
            }
            ex.caps = options.cylinderCaps;
            ex.entityId = sphereCount + static_cast<uint32_t>(i);
            if (aux)
            {
                ex.entityIds = m_entityId.data();
                ex.viewDepth = m_viewDepth.data();
            }
            drawCylinder(proj, view, up, front, right, camPos, m_width, m_height, pa, pb, cyl.radius, fov,
                         m_color, m_depth, ex);
        }
    }

    int visibleSpheres = 0;
    if (options.spheres)
    {
        for (size_t i = 0; i < m_spheres.size(); ++i)
        {
            if (!frustum.isSphereInside(m_spheres[i])) continue;
            ++visibleSpheres;

            RasterExtras ex;
            ex.useColor = colored;
            if (colored) ex.colorA = m_colors[i];
            ex.entityId = static_cast<uint32_t>(i);
            if (aux)
            {
                ex.entityIds = m_entityId.data();
                ex.viewDepth = m_viewDepth.data();
            }
            drawSphere(proj, view, up, front, right, camPos, m_width, m_height, fov, m_spheres[i],
                       m_color, m_depth, ex);
        }
    }

    m_stats = {visibleSpheres, visibleSpheres, visibleCylinders, visibleCylinders};
}

void CpuRenderer::drawWithOcclusionCulling(Camera& cam, const render::FrameOptions& options)
{
    PF_CPU("Rasterize");
    if (!m_hizReady)
    {
        // First frame (or after a scene change): nothing is occluded yet.
        m_hiz = generateHiZPyramid(DepthBuffer{m_width, m_height, cam.getFar(), m_depth}, m_hizLevels);
        m_hizReady = true;
    }

    const glm::mat4 proj = cam.getProjection();
    const glm::mat4 view = cam.getView();
    const glm::vec3 up = cam.getUp();
    const glm::vec3 right = cam.getRight();
    const glm::vec3 front = cam.getFront();
    const glm::vec3 camPos = cam.getPosition();
    const float fov = cam.getFov();
    const Frustum frustum(cam);

    const bool aux = options.auxiliaryTargets;
    const bool colored = !m_colors.empty();
    const int sphereCount = static_cast<int>(m_spheres.size());

    int visibleCylinders = 0;
    int drawnCylinders = 0;
    if (options.cylinders)
    {
        for (int i = 0; i < static_cast<int>(m_cylinders.size()); ++i)
        {
            const CylinderIndex& cyl = m_cylinders[i];
            const glm::vec3 pa(m_spheres[cyl.sphereIndexA]);
            const glm::vec3 pb(m_spheres[cyl.sphereIndexB]);
            if (!frustum.isCylinderInside(pa, pb, cyl.radius))
            {
                m_cylinderGrace[i] = 0;
                continue;
            }

            RasterExtras ex;
            ex.useColor = colored;
            if (colored)
            {
                ex.colorA = m_colors[cyl.sphereIndexA];
                ex.colorB = m_colors[cyl.sphereIndexB];
            }
            ex.caps = options.cylinderCaps;
            ex.entityId = static_cast<uint32_t>(sphereCount + i);
            if (aux)
            {
                ex.entityIds = m_entityId.data();
                ex.viewDepth = m_viewDepth.data();
            }
            const bool wasDrawn = drawCylinderWithOcclusionCulling(
                proj, view, up, front, right, camPos, m_width, m_height, pa, pb, cyl.radius, fov,
                m_color, m_depth, m_hiz, m_cylinderGrace[i], m_pixelOwner, sphereCount + i,
                m_ownedPixels[sphereCount + i], ex);
            ++visibleCylinders;
            if (wasDrawn)
            {
                ++drawnCylinders;
                m_cylinderGrace[i] |= 0b10000000;
            }
        }
    }

    int visibleSpheres = 0;
    int drawnSpheres = 0;
    if (options.spheres)
    {
        for (int i = 0; i < sphereCount; ++i)
        {
            if (!frustum.isSphereInside(m_spheres[i]))
            {
                m_sphereGrace[i] = 0;
                continue;
            }

            RasterExtras ex;
            ex.useColor = colored;
            if (colored) ex.colorA = m_colors[i];
            ex.entityId = static_cast<uint32_t>(i);
            if (aux)
            {
                ex.entityIds = m_entityId.data();
                ex.viewDepth = m_viewDepth.data();
            }
            int index = i;
            const bool wasDrawn = drawSphereWithOcclusionCulling(
                proj, view, up, front, right, camPos, m_width, m_height, fov, m_spheres[i],
                m_color, m_depth, m_hiz, m_sphereGrace[i], m_pixelOwner, index, m_ownedPixels[i], ex);
            ++visibleSpheres;
            if (wasDrawn)
            {
                ++drawnSpheres;
                m_sphereGrace[i] |= 0b10000000;
            }
        }
    }

    // Who owns how many pixels decides which primitives keep their grace frames.
    m_ownedPixels.clear();
    for (int owner : m_pixelOwner)
        if (owner != -1) m_ownedPixels[owner]++;

    for (int i = 0; i < sphereCount; ++i)
    {
        if (m_sphereGrace[i] & 0b10000000)
        {
            if (m_sphereGraceLast[i] <= (m_sphereGrace[i] & 0b01111111) && m_ownedPixels[i] > 0)
                m_sphereGrace[i] = 10;
        }
        m_sphereGraceLast[i] = m_sphereGrace[i] & 0b01111111;
    }
    for (int i = 0; i < static_cast<int>(m_cylinders.size()); ++i)
    {
        if (m_cylinderGrace[i] & 0b10000000)
        {
            if (m_cylinderGraceLast[i] <= (m_cylinderGrace[i] & 0b01111111) && m_ownedPixels[sphereCount + i] > 0)
                m_cylinderGrace[i] = 10;
        }
        m_cylinderGraceLast[i] = m_cylinderGrace[i] & 0b01111111;
    }
    std::fill(m_pixelOwner.begin(), m_pixelOwner.end(), -1);

    m_stats = {visibleSpheres, drawnSpheres, visibleCylinders, drawnCylinders};

    // The next frame culls against this frame's depth.
    m_hiz = generateHiZPyramid(DepthBuffer{m_width, m_height, cam.getFar(), m_depth}, m_hizLevels);

    if (m_showHiz && !m_hiz.empty())
        drawMipmaps(m_hiz, std::min(m_hizShownLevel, static_cast<int>(m_hiz.size()) - 1), m_color, m_width, m_height);
}

std::vector<render::Param> CpuRenderer::params()
{
    render::Param show{"show_hiz", "Mostrar el mapa de profundidad", "Dibuja el mapa reducido que usa el descarte de lo oculto.", false};
    show.get = [this] { return m_showHiz; };
    show.set = [this](const render::ParamValue& value) { m_showHiz = std::get<bool>(value); };
    show.enabled = [this] { return m_occlusionCulling; };

    render::Param level{"hiz_level", "Nivel del mapa", "0 es el tamaño completo; cada nivel es la mitad del anterior.",
                        std::max(m_hizLevels, 0)};
    level.get = [this] { return m_hizShownLevel; };
    level.set = [this](const render::ParamValue& value) { m_hizShownLevel = std::get<int>(value); };
    level.enabled = [this] { return m_occlusionCulling && m_showHiz; };
    level.max = std::max(m_hizLevels, 0);
    return {show, level};
}
