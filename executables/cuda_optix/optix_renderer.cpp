#include "optix_renderer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include <imgui.h>
#include <nvtx3/nvToolsExt.h>

#include "render/profiling.h"
#include "ux/camera.h"

#include "optix/resolve.cuh"

namespace ox
{

namespace
{

void fillRayCamera(rc::RayCamera& ray, Camera& camera, const glm::mat4& view, int width, int height)
{
    const float fovTan = std::tan(glm::radians(camera.getFov()) * 0.5f);
    const float halfFovTan = fovTan * static_cast<float>(width) / static_cast<float>(height);

    ray.position = camera.getPosition();
    ray.front = camera.getFront();
    ray.up = camera.getUp();
    ray.right = camera.getRight();

    const glm::mat3 viewRot = glm::mat3(view);
    const glm::vec3 c00 = viewRot * glm::normalize(-halfFovTan * ray.right - fovTan * ray.up + ray.front);
    const glm::vec3 c10 = viewRot * glm::normalize(halfFovTan * ray.right - fovTan * ray.up + ray.front);
    const glm::vec3 c01 = viewRot * glm::normalize(-halfFovTan * ray.right + fovTan * ray.up + ray.front);
    ray.rayStart = c00;
    ray.dx = (c10 - c00) / static_cast<float>(width);
    ray.dy = (c01 - c00) / static_cast<float>(height);
    ray.pxScale = 2.0f * fovTan / static_cast<float>(height);
}

cudaSurfaceObject_t createSurface(cudaGraphicsResource_t resource)
{
    cudaArray_t array = nullptr;
    CUDA_CHECK(cudaGraphicsSubResourceGetMappedArray(&array, resource, 0, 0));
    cudaResourceDesc desc = {};
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = array;
    cudaSurfaceObject_t surface = 0;
    CUDA_CHECK(cudaCreateSurfaceObject(&surface, &desc));
    return surface;
}

template <typename T>
void upload(hybrid::DeviceBuffer<T>& buffer, const std::vector<T>& values)
{
    buffer.allocate((std::max)(values.size(), std::size_t(1)));
    if (!values.empty())
        CUDA_CHECK(cudaMemcpy(buffer.get(), values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
}

}  // namespace

Modes requestedModes(int argc, char** argv)
{
    auto on = [&](const char* flag, const char* variable) {
        for (int i = 1; i < argc; ++i)
            if (std::strcmp(argv[i], flag) == 0) return true;
        const char* env = std::getenv(variable);
        return env && std::strcmp(env, "1") == 0;
    };
    Modes modes;
    modes.builtinSpheres = on("--builtin-spheres", "RS_BUILTIN_SPHERES");
    modes.builtinCylinders = on("--builtin-cylinders", "RS_BUILTIN_CYLINDERS");
    return modes;
}

int OptixRenderer::selectDevice()
{
    // The device that renders the GL context, so the textures can be shared.
    unsigned int count = 0;
    int device = 0;
    if (cudaGLGetDevices(&count, &device, 1, cudaGLDeviceListAll) != cudaSuccess || count == 0) {
        cudaGetLastError();
        device = 0;
    }
    CUDA_CHECK(cudaSetDevice(device));
    return device;
}

OptixRenderer::OptixRenderer(const SceneSettings&, Modes modes)
    : m_device(selectDevice()), m_modes(modes), m_wantModes(modes), m_tracer(std::make_unique<OptixTracer>(modes))
{
}

OptixRenderer::~OptixRenderer()
{
    cudaStreamSynchronize(m_stream.get());
    for (Frame& frame : m_frames) retire(frame);
}

void OptixRenderer::retire(Frame& frame)
{
    for (cudaSurfaceObject_t& surface : frame.surfaces) {
        if (surface) cudaDestroySurfaceObject(surface);
        surface = 0;
    }
}

void OptixRenderer::waitForGpu()
{
    CUDA_CHECK(cudaStreamSynchronize(m_stream.get()));
    for (Frame& frame : m_frames) retire(frame);
}

void OptixRenderer::logBuild(const char* what) const
{
    const BuildReport& r = m_tracer->report();
    const double mb = 1.0 / (1024.0 * 1024.0);
    std::printf("[OptiX] %s, spheres: %s, cylinders: %s | %.1f ms (spheres %.1f, cylinders %.1f, instances %.1f) | "
                "structures %.1f MB (spheres %.1f, cylinders %.1f, instances %.2f)",
                what, m_modes.builtinSpheres ? "built-in" : "custom", m_modes.builtinCylinders ? "curves" : "custom",
                r.ms, r.sphereMs, r.cylinderMs, r.instanceMs, r.totalBytes() * mb, r.sphereBytes * mb,
                r.cylinderBytes * mb, r.instanceBytes * mb);
    if (!r.refit) std::printf(" | peak %.1f MB", r.peakBytes * mb);
    std::printf("\n");
    std::fflush(stdout);
}

void OptixRenderer::setScene(const scene::SceneData& scene)
{
    waitForGpu();
    m_sphereCount = static_cast<int>(scene.spheres.size());
    m_cylinderCount = static_cast<int>(scene.cylinders.size());
    PF_MEMORY("scene");
    upload(m_spheres, scene.spheres);
    upload(m_cylinders, scene.cylinders);
    m_colors.reset();
    if (!scene.colors.empty() && scene.colors.size() == scene.spheres.size()) upload(m_colors, scene.colors);

    m_tracer->build(m_spheres.get(), m_sphereCount, m_cylinders.get(), m_cylinderCount, m_stream.get());
    logBuild("built");

    // RS_OPTIX_UPDATE_BENCH=1: what moving the spheres would cost (rebuild with updates allowed, then refit).
    const char* bench = std::getenv("RS_OPTIX_UPDATE_BENCH");
    if (bench && bench[0] == '1' && m_sphereCount > 0) {
        std::vector<glm::vec4> same(scene.spheres);
        updateSpheres(same);
        updateSpheres(same);
    }
}

bool OptixRenderer::updateSpheres(const std::vector<glm::vec4>& spheres)
{
    if (static_cast<int>(spheres.size()) != m_sphereCount || m_sphereCount == 0) return false;
    waitForGpu();
    CUDA_CHECK(cudaMemcpy(m_spheres.get(), spheres.data(), spheres.size() * sizeof(glm::vec4), cudaMemcpyHostToDevice));
    m_tracer->update(m_spheres.get(), m_sphereCount, m_cylinders.get(), m_cylinderCount, m_stream.get());
    if (m_updatesLogged < 2) {  // the rebuild that allows updates and the first refit
        ++m_updatesLogged;
        logBuild(m_tracer->report().refit ? "refit" : "rebuilt for updates");
    }
    return true;
}

void OptixRenderer::resize(int width, int height)
{
    waitForGpu();
    m_width = (std::max)(width, 1);
    m_height = (std::max)(height, 1);
    PF_MEMORY("screen");
    m_visibility.allocate(static_cast<std::size_t>(m_width) * m_height);
    m_color.create(GL_RGBA8, m_width, m_height);
    m_viewDepth.create(GL_R32F, m_width, m_height);
    m_entityId.create(GL_R32UI, m_width, m_height);
    m_framebuffer.create(m_color.id());
    if (glCheckNamedFramebufferStatus(m_framebuffer.id(), GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("OptiX: the output framebuffer is incomplete");
}

void OptixRenderer::render(Camera& camera, const render::FrameOptions& options)
{
    if (m_width == 0) return;
    if (!(m_wantModes == m_modes)) {
        waitForGpu();
        m_modes = m_wantModes;
        m_updatesLogged = 0;
        m_tracer.reset();
        m_tracer = std::make_unique<OptixTracer>(m_modes);
        m_tracer->build(m_spheres.get(), m_sphereCount, m_cylinders.get(), m_cylinderCount, m_stream.get());
        logBuild("switched");
    }
    const cudaStream_t stream = m_stream.get();
    Frame& frame = m_frames[m_nextFrame];
    m_nextFrame = (m_nextFrame + 1) % 2;
    CUDA_CHECK(cudaEventSynchronize(frame.done.get()));  // at most two frames in flight
    retire(frame);

    rc::RayCamera ray;
    fillRayCamera(ray, camera, camera.getView(), m_width, m_height);

    LaunchParams params = {};
    params.camera = ray;
    params.spheres = m_spheres.get();
    params.cylinders = m_cylinders.get();
    params.visibility = m_visibility.get();
    params.width = static_cast<unsigned int>(m_width);
    params.mask = (options.spheres ? MaskSpheres : 0u) | (options.cylinders ? MaskCylinders : 0u);
    params.caps = options.cylinderCaps ? 1 : 0;
    nvtxRangePushA("OptiX visibility");
    PF_PUSH_CUDA("OptiX visibility");
    m_visibilityTimer.begin(stream);
    m_tracer->trace(params, m_width, m_height, stream);
    m_visibilityTimer.end(stream);
    PF_POP();
    nvtxRangePop();

    nvtxRangePushA("Resolve");
    PF_PUSH_CUDA("Resolve");
    cudaGraphicsResource_t resources[3] = {m_color.resource(), nullptr, nullptr};
    int mapped = 1;
    if (options.auxiliaryTargets) {
        resources[mapped++] = m_viewDepth.resource();
        resources[mapped++] = m_entityId.resource();
    }
    CUDA_CHECK(cudaGraphicsMapResources(mapped, resources, stream));
    for (int i = 0; i < mapped; ++i) frame.surfaces[i] = createSurface(resources[i]);
    RayResolveParams resolve = {};
    resolve.camera = ray;
    resolve.visibility = m_visibility.get();
    resolve.spheres = m_spheres.get();
    resolve.cylinders = m_cylinders.get();
    resolve.colors = m_colors.get();
    resolve.width = m_width;
    resolve.height = m_height;
    resolve.sphereCount = m_sphereCount;
    resolve.farDepth = camera.getFar();
    resolve.caps = params.caps;
    resolve.native = {m_modes.builtinSpheres, m_modes.builtinCylinders};
    resolve.color = frame.surfaces[0];
    resolve.viewDepth = frame.surfaces[1];
    resolve.entityId = frame.surfaces[2];
    launchRayResolve(resolve, stream);
    CUDA_CHECK(cudaGraphicsUnmapResources(mapped, resources, stream));
    CUDA_CHECK(cudaEventRecord(frame.done.get(), stream));
    PF_POP();
    nvtxRangePop();

    m_stats = {};
    if (options.spheres) m_stats.visibleSpheres = m_stats.drawnSpheres = m_sphereCount;
    if (options.cylinders) m_stats.visibleCylinders = m_stats.drawnCylinders = m_cylinderCount;
}

render::RenderTargets OptixRenderer::targets() const
{
    return {m_framebuffer.id(), m_color.id(), m_viewDepth.id(), m_entityId.id()};
}

std::vector<render::Param> OptixRenderer::params()
{
    render::Param spheres{"builtin_spheres", "Esferas de OptiX", "Usa las esferas propias de OptiX en vez de las del proyecto.", false};
    spheres.get = [this] { return m_wantModes.builtinSpheres; };
    spheres.set = [this](const render::ParamValue& value) { m_wantModes.builtinSpheres = std::get<bool>(value); };

    render::Param cylinders{"builtin_cylinders", "Cilindros de OptiX",
                            "Usa las curvas de OptiX. Los extremos quedan redondos.", false};
    cylinders.get = [this] { return m_wantModes.builtinCylinders; };
    cylinders.set = [this](const render::ParamValue& value) { m_wantModes.builtinCylinders = std::get<bool>(value); };
    return {spheres, cylinders};
}

void OptixRenderer::drawGui()
{
    const BuildReport& r = m_tracer->report();
    ImGui::Text("Structures: %.1f ms, %.1f MB", r.ms, static_cast<double>(r.totalBytes()) / (1024.0 * 1024.0));
}

}  // namespace ox
