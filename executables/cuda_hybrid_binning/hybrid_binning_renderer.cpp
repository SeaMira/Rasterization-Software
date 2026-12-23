#include "hybrid_binning_renderer.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include <imgui.h>
#include <nvtx3/nvToolsExt.h>

#include "algorithms/frustum_cull.h"
#include "render/profiling.h"
#include "ux/camera.h"

#include "../../kernels/hybrid_binning/hybrid_binning_types.h"
#include "../../kernels/hybrid_binning/raster_kernels.cuh"

namespace hybrid
{

static_assert(render::NO_ENTITY == 0xFFFFFFFFu, "resolve.cu writes this value directly");

namespace
{

/** A pass for the profiler and for the NVIDIA tools (NVTX). */
struct NvtxRange
{
    explicit NvtxRange(const char* name)
    {
        nvtxRangePushA(name);
        PF_PUSH_CUDA(name);
    }
    ~NvtxRange()
    {
        PF_POP();
        nvtxRangePop();
    }
};

void fillRayCamera(rc::RayCamera& ray, Camera& camera, const glm::mat4& view, int width, int height)
{
    const float aspectRatio = static_cast<float>(width) / static_cast<float>(height);
    const float fovTan = tanf(glm::radians(camera.getFov()) * 0.5f);
    const float halfFovTan = fovTan * aspectRatio;

    ray.position = camera.getPosition();
    ray.front = camera.getFront();
    ray.up = camera.getUp();
    ray.right = camera.getRight();

    // Corner ray directions in world space
    const glm::vec3 corner00 = glm::normalize(-halfFovTan * ray.right - fovTan * ray.up + ray.front);
    const glm::vec3 corner10 = glm::normalize(halfFovTan * ray.right - fovTan * ray.up + ray.front);
    const glm::vec3 corner01 = glm::normalize(-halfFovTan * ray.right + fovTan * ray.up + ray.front);

    // To camera space via the rotation part of the view matrix
    const glm::mat3 viewRot = glm::mat3(view);
    const glm::vec3 c00 = viewRot * corner00;
    const glm::vec3 c10 = viewRot * corner10;
    const glm::vec3 c01 = viewRot * corner01;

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

}  // namespace

bool noSpheresRequested(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-spheres") == 0) return true;
    const char* env = std::getenv("RS_NO_SPHERES");
    return env && std::strcmp(env, "1") == 0;
}

int HybridBinningRenderer::selectDevice()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        cudaGetLastError();
        throw std::runtime_error("No CUDA devices found.");
    }
    // The device that renders the GL context, so the textures can be shared.
    unsigned int glCount = 0;
    int glDevice = 0;
    if (cudaGLGetDevices(&glCount, &glDevice, 1, cudaGLDeviceListAll) != cudaSuccess || glCount == 0) {
        cudaGetLastError();
        glDevice = 0;
    }
    CUDA_CHECK(cudaSetDevice(glDevice));
    return glDevice;
}

HybridBinningRenderer::HybridBinningRenderer(const SceneSettings&, bool forceNoSpheres, bool useGraph)
    : m_forceNoSpheres(forceNoSpheres), m_device(selectDevice()), m_useGraph(useGraph)
{
    PF_MEMORY("counters");
    for (GraphFrame& frame : m_graphFrames) frame.counters.allocate(2);
    std::cout << "=============================================\n"
              << "  Hybrid CUDA Binning Pipeline\n"
              << "  (Sort-based tile binning, no linked lists)\n"
              << "=============================================" << std::endl;
    if (m_forceNoSpheres) std::cout << "Sphere pass: off (--no-spheres)" << std::endl;
}

HybridBinningRenderer::~HybridBinningRenderer()
{
    // Nothing may still run on memory or surfaces that are about to be released.
    cudaStreamSynchronize(m_stream.get());
    destroySurfaces();
    for (GraphFrame& frame : m_graphFrames)
        for (cudaSurfaceObject_t surface : frame.surfaces)
            if (surface) cudaDestroySurfaceObject(surface);
    if (m_graph) cudaGraphExecDestroy(m_graph);
}

void HybridBinningRenderer::waitForGpu()
{
    CUDA_CHECK(cudaStreamSynchronize(m_stream.get()));
    destroySurfaces();
    retireGraphFrames(true);
    // Whoever waits is about to replace buffers, and the graph holds pointers to them.
    if (m_graph) cudaGraphExecDestroy(m_graph);
    m_graph = nullptr;
}

void HybridBinningRenderer::retireGraphFrames(bool all)
{
    while (m_graphCount > 0) {
        GraphFrame& frame = m_graphFrames[m_graphFirst];
        if (all || m_graphCount == kGraphFrames) CUDA_CHECK(cudaEventSynchronize(frame.done.get()));
        else if (cudaEventQuery(frame.done.get()) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        for (cudaSurfaceObject_t& surface : frame.surfaces) {
            if (surface) cudaDestroySurfaceObject(surface);
            surface = 0;
        }
        const BinningCounters* counters = frame.counters.get();
        setStats(counters[0], counters[1]);
        for (int i = 0; i < 2; ++i)
            if (frame.types[i]) *frame.types[i]->h_counters = counters[i];
        m_graphFirst = (m_graphFirst + 1) % kGraphFrames;
        --m_graphCount;
    }
}

void HybridBinningRenderer::setStats(const BinningCounters& spheres, const BinningCounters& cylinders)
{
    m_stats.visibleSpheres = static_cast<int>(spheres.frustumPassed);
    m_stats.drawnSpheres = static_cast<int>(spheres.smallEntities + spheres.tiledEntities);
    m_stats.visibleCylinders = static_cast<int>(cylinders.frustumPassed);
    m_stats.drawnCylinders = static_cast<int>(cylinders.smallEntities + cylinders.tiledEntities);
    m_pairs[0] = spheres.pairs;
    m_pairs[1] = cylinders.pairs;
}

void HybridBinningRenderer::destroySurfaces()
{
    for (cudaSurfaceObject_t& surface : m_surfaces) {
        if (surface) cudaDestroySurfaceObject(surface);
        surface = 0;
    }
}

void HybridBinningRenderer::setScene(const scene::SceneData& scene)
{
    waitForGpu();  // the old buffers may still be read by the last frame
    m_sphereCount = static_cast<int>(scene.spheres.size());
    m_cylinderCount = static_cast<int>(scene.cylinders.size());

    // The scene lives in plain device memory instead of GL buffers that would have to
    // stay mapped (undefined behaviour while GL uses them). One element of slack avoids
    // zero-sized allocations.
    PF_MEMORY("scene");
    m_spheres.allocate((std::max)(m_sphereCount, 1));
    m_cylinders.allocate((std::max)(m_cylinderCount, 1));
    if (m_sphereCount > 0)
        CUDA_CHECK(cudaMemcpy(m_spheres.get(), scene.spheres.data(),
                              scene.spheres.size() * sizeof(glm::vec4), cudaMemcpyHostToDevice));
    if (m_cylinderCount > 0)
        CUDA_CHECK(cudaMemcpy(m_cylinders.get(), scene.cylinders.data(),
                              scene.cylinders.size() * sizeof(Cylinder), cudaMemcpyHostToDevice));

    m_colors.reset();
    if (!scene.colors.empty()) {
        if (scene.colors.size() == scene.spheres.size()) {
            m_colors.allocate(scene.colors.size());
            CUDA_CHECK(cudaMemcpy(m_colors.get(), scene.colors.data(),
                                  scene.colors.size() * sizeof(unsigned int), cudaMemcpyHostToDevice));
        } else {
            std::cerr << "Hybrid binning: " << scene.colors.size() << " colors for " << scene.spheres.size()
                      << " spheres, using the uniform colors" << std::endl;
        }
    }

    m_staging.reset();  // sized for the previous scene
    m_binningDirty = true;
    std::cout << "Scene: " << m_sphereCount << " spheres, " << m_cylinderCount << " cylinders" << std::endl;
}

bool HybridBinningRenderer::updateSpheres(const std::vector<glm::vec4>& spheres)
{
    if (static_cast<int>(spheres.size()) != m_sphereCount || m_sphereCount == 0) return false;

    // The previous copy may still be reading the staging buffer. It is queued on the
    // stream, so it almost always fired long ago and this does not block.
    CUDA_CHECK(cudaEventSynchronize(m_uploadDone.get()));
    PF_MEMORY("scene");
    if (m_staging.size() != spheres.size()) m_staging.allocate(spheres.size());

    const size_t bytes = spheres.size() * sizeof(glm::vec4);
    std::memcpy(m_staging.get(), spheres.data(), bytes);
    // Same stream as the frames: it runs after the frame being drawn and before the next.
    CUDA_CHECK(cudaMemcpyAsync(m_spheres.get(), m_staging.get(), bytes, cudaMemcpyHostToDevice, m_stream.get()));
    CUDA_CHECK(cudaEventRecord(m_uploadDone.get(), m_stream.get()));
    return true;
}

void HybridBinningRenderer::resize(int width, int height)
{
    width = (std::max)(width, 1);
    height = (std::max)(height, 1);
    if (width == m_width && height == m_height && m_color.id() != 0) return;

    waitForGpu();
    m_width = width;
    m_height = height;
    m_tilesX = (width + TILE_SIZE - 1) / TILE_SIZE;
    m_tilesY = (height + TILE_SIZE - 1) / TILE_SIZE;

    PF_MEMORY("screen");
    m_visibility.allocate(static_cast<size_t>(width) * height);
    m_color.create(GL_RGBA8, width, height);
    m_viewDepth.create(GL_R32F, width, height);
    m_entityId.create(GL_R32UI, width, height);
    m_framebuffer.create(m_color.id());
    if (glCheckNamedFramebufferStatus(m_framebuffer.id(), GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("Hybrid binning: the output framebuffer is incomplete");

    m_binningDirty = true;
    std::cout << "Screen: " << width << "x" << height << "  Tiles: " << m_tilesX << "x" << m_tilesY << std::endl;
}

void HybridBinningRenderer::rebuildBinning()
{
    waitForGpu();  // the old buffers may be in use
    const int totalTiles = m_tilesX * m_tilesY;
    const unsigned int pairCapacity = (std::max)(AVG_ENTITIES_PER_TILE * totalTiles, totalTiles * 4);
    PF_MEMORY("binning");
    // Release first: both sets together may not fit next to the new ones.
    m_sphereBinning.reset();
    m_cylinderBinning.reset();
    m_sphereBinning = std::make_unique<Binning>(PrimitiveType::Sphere, m_sphereCount, totalTiles, pairCapacity);
    m_cylinderBinning = std::make_unique<Binning>(PrimitiveType::Cylinder, m_cylinderCount, totalTiles, pairCapacity);
    m_binningDirty = false;
    std::cout << "Binning pipeline initialized: " << m_sphereCount << " spheres, " << m_cylinderCount
              << " cylinders, " << pairCapacity << " initial pairs per type" << std::endl;
}

bool HybridBinningRenderer::renderWithGraph(BinningResources* const active[2])
{
    retireGraphFrames(false);
    // The counters are those of a finished frame: grow now what it lacked.
    for (int i = 0; i < 2; ++i) {
        if (!active[i] || active[i]->capacityExhausted ||
            active[i]->h_counters->pairs <= active[i]->pairCapacity) continue;
        waitForGpu();
        growPairBufferIfNeeded(active[i]);
    }

    BinningGraphKey key = m_graphKey;  // caps was set by render()
    key.spheres = m_spheres.get();
    key.cylinders = m_cylinders.get();
    key.visibility = m_visibility.get();
    key.width = m_width;
    key.height = m_height;
    for (int i = 0; i < 2; ++i) {
        key.types[i] = active[i];
        key.capacities[i] = active[i] ? active[i]->pairCapacity : 0;
    }
    if (!m_graph || !(key == m_graphKey)) {
        waitForGpu();
        const auto start = std::chrono::steady_clock::now();
        m_graph = buildBinningGraph(key);
        m_graphBuildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (!m_graph) return false;
        m_graphKey = key;
        std::cout << "[binning] CUDA graph built in " << m_graphBuildMs << " ms" << std::endl;
    }
    CUDA_CHECK(cudaGraphLaunch(m_graph, m_stream.get()));
    return true;
}

void HybridBinningRenderer::renderWithStream(BinningResources* const types[2], int activeCount, bool caps)
{
    const cudaStream_t stream = m_stream.get();
    const glm::vec4* d_spheres = m_spheres.get();
    const Cylinder* d_cylinders = m_cylinders.get();
    BinningResources* active[2] = {nullptr, nullptr};
    for (int i = 0, n = 0; i < 2; ++i)
        if (types[i]) active[n++] = types[i];

    {
        NvtxRange range("Clear");
        launchVisibilityClear(m_visibility.get(), m_width, m_height, stream);
    }
    {
        NvtxRange range("Classify");
        for (int i = 0; i < activeCount; ++i) classifyPrimitives(active[i], d_spheres, d_cylinders, stream);
        // The only sync point: the sorts take their item count on the host, and a stale
        // count would drop primitives.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // A full pair buffer is grown and the type classified again, so nothing is dropped.
        for (int i = 0; i < activeCount; ++i) {
            for (int attempt = 0; attempt < 2 && growPairBufferIfNeeded(active[i]); ++attempt) {
                classifyPrimitives(active[i], d_spheres, d_cylinders, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
    }
    // Everything queued before the sync is done, including the last frame's resolve.
    destroySurfaces();

    setStats(*m_sphereBinning->resources.h_counters, *m_cylinderBinning->resources.h_counters);

    for (int i = 0; i < activeCount; ++i)
        rasterizePrimitives(active[i], d_spheres, d_cylinders, m_visibility.get(), caps, stream);
}

void HybridBinningRenderer::render(Camera& camera, const render::FrameOptions& options)
{
    if (m_width == 0) return;  // resize() has not run
    if (m_binningDirty) rebuildBinning();
    const cudaStream_t stream = m_stream.get();
    NvtxRange frameRange("Hybrid Binning Frame");

    const Frustum frustum(camera);
    HybridConstants constants;
    constants.view = camera.getView();
    constants.proj = camera.getProjection();
    constants.frustumPlanes[0] = glm::vec4(frustum.topFace.normal, frustum.topFace.distance);
    constants.frustumPlanes[1] = glm::vec4(frustum.bottomFace.normal, frustum.bottomFace.distance);
    constants.frustumPlanes[2] = glm::vec4(frustum.rightFace.normal, frustum.rightFace.distance);
    constants.frustumPlanes[3] = glm::vec4(frustum.leftFace.normal, frustum.leftFace.distance);
    constants.frustumPlanes[4] = glm::vec4(frustum.farFace.normal, frustum.farFace.distance);
    constants.frustumPlanes[5] = glm::vec4(frustum.nearFace.normal, frustum.nearFace.distance);
    constants.screenWidth = m_width;
    constants.screenHeight = m_height;
    constants.sphereCount = m_sphereCount;
    constants.cylinderCount = m_cylinderCount;
    constants.tilesX = m_tilesX;
    constants.tilesY = m_tilesY;
    constants.totalTiles = m_tilesX * m_tilesY;
    constants.smallEntityThreshold = m_smallThreshold;
    constants.benchmark = 1;
    constants.cylinderCaps = options.cylinderCaps ? 1 : 0;
    fillRayCamera(constants.camera, camera, constants.view, m_width, m_height);

    {
        NvtxRange range("Upload Constants");
        uploadHybridConstants(constants, stream);
    }
    m_visibilityTimer.begin(stream);
    // A disabled type is neither classified nor rasterized, and reports nothing.
    BinningResources* active[2] = {nullptr, nullptr};
    int activeCount = 0;
    const bool drawSpheres = options.spheres && !m_forceNoSpheres && m_sphereCount > 0;
    const bool drawCylinders = options.cylinders && m_cylinderCount > 0;
    if (drawSpheres) { active[0] = &m_sphereBinning->resources; ++activeCount; }
    else *m_sphereBinning->resources.h_counters = BinningCounters{};
    if (drawCylinders) { active[1] = &m_cylinderBinning->resources; ++activeCount; }
    else *m_cylinderBinning->resources.h_counters = BinningCounters{};

    const bool wantGraph = m_useGraph && !m_graphFailed;
    if (wantGraph != m_lastUsedGraph) waitForGpu();  // the two modes track the frames in flight differently
    m_lastUsedGraph = wantGraph;
    bool graphFrame = false;
    if (wantGraph) {
        NvtxRange range("CUDA graph");
        if (m_graph && m_graphKey.caps != options.cylinderCaps) waitForGpu();
        m_graphKey.caps = options.cylinderCaps;
        graphFrame = renderWithGraph(active);
        m_graphFailed = !graphFrame;
    }
    if (!graphFrame) {
        m_lastUsedGraph = false;
        renderWithStream(active, activeCount, options.cylinderCaps);
    }
    GraphFrame& record = m_graphFrames[(m_graphFirst + m_graphCount) % kGraphFrames];
    cudaSurfaceObject_t* const surfaces = graphFrame ? record.surfaces : m_surfaces;
    const glm::vec4* d_spheres = m_spheres.get();
    const Cylinder* d_cylinders = m_cylinders.get();
    m_visibilityTimer.end(stream);

    NvtxRange resolveRange("Resolve");
    // Map around the resolve only, and the auxiliary targets only when the viewer reads
    // them. Unmapping on the stream makes the GL work that follows wait for the kernel,
    // so neither glFinish nor another stream sync is needed.
    cudaGraphicsResource_t resources[3] = {m_color.resource(), nullptr, nullptr};
    int mapped = 1;
    if (options.auxiliaryTargets) {
        resources[mapped++] = m_viewDepth.resource();
        resources[mapped++] = m_entityId.resource();
    }
    CUDA_CHECK(cudaGraphicsMapResources(mapped, resources, stream));
    for (int i = 0; i < mapped; ++i) surfaces[i] = createSurface(resources[i]);

    ResolveParams params = {};
    params.visibility = m_visibility.get();
    params.spheres = d_spheres;
    params.cylinders = d_cylinders;
    params.colors = m_colors.get();
    params.width = m_width;
    params.height = m_height;
    params.sphereCount = m_sphereCount;
    params.farDepth = camera.getFar();
    params.caps = options.cylinderCaps ? 1 : 0;
    params.color = surfaces[0];
    params.viewDepth = options.auxiliaryTargets ? surfaces[1] : 0;
    params.entityId = options.auxiliaryTargets ? surfaces[2] : 0;
    launchResolve(params, stream);
    CUDA_CHECK(cudaGraphicsUnmapResources(mapped, resources, stream));

    if (graphFrame) {
        // Read by retireGraphFrames once this frame is done.
        for (int i = 0; i < 2; ++i) {
            record.types[i] = active[i];
            record.counters.get()[i] = BinningCounters{};
            if (active[i])
                CUDA_CHECK(cudaMemcpyAsync(record.counters.get() + i, active[i]->d_counters,
                                           sizeof(BinningCounters), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaEventRecord(record.done.get(), stream));
        ++m_graphCount;
    }
}

render::RenderTargets HybridBinningRenderer::targets() const
{
    return {m_framebuffer.id(), m_color.id(), m_viewDepth.id(), m_entityId.id()};
}

render::RenderStats HybridBinningRenderer::stats() const { return m_stats; }

std::vector<render::Param> HybridBinningRenderer::params()
{
    render::Param graph{"cuda_graph", "Usar CUDA Graphs", "La CPU no espera a la tarjeta entre las pasadas de un cuadro.", true};
    graph.get = [this] { return m_useGraph; };
    graph.set = [this](const render::ParamValue& value) { m_useGraph = std::get<bool>(value); };
    graph.enabled = [this] { return !m_graphFailed; };

    render::Param threshold{"small_entity_threshold", "Umbral de figuras chicas",
                            "Las que cubren menos bloques de pantalla que esto se dibujan directo, sin repartirlas por zonas.",
                            static_cast<int>(SMALL_ENTITY_THRESHOLD)};
    threshold.get = [this] { return m_smallThreshold; };
    threshold.set = [this](const render::ParamValue& value) { m_smallThreshold = std::get<int>(value); };
    threshold.min = 1;
    threshold.max = 2048;
    return {graph, threshold};
}

void HybridBinningRenderer::drawGui()
{
    if (m_graph) ImGui::Text("Graph built in %.1f ms", m_graphBuildMs);
    ImGui::Text("Tile size: %d px, %d x %d tiles", TILE_SIZE, m_tilesX, m_tilesY);
    if (m_sphereBinning && m_cylinderBinning) {
        ImGui::Text("Pairs spheres: %u / %u", m_pairs[0], m_sphereBinning->resources.pairCapacity);
        ImGui::Text("Pairs cylinders: %u / %u", m_pairs[1], m_cylinderBinning->resources.pairCapacity);
    }
}

}  // namespace hybrid
