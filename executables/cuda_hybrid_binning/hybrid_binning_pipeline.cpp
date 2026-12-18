/**
 * @file hybrid_binning_pipeline.cpp
 * @brief Hybrid CUDA pipeline with binning-by-sort (no linked lists).
 * Uses CUB DeviceRadixSort + DeviceRunLengthEncode for tile binning.
 *
 * Frame: clear visibility buffer -> classify spheres and cylinders -> one host sync
 * (pair counts size the sort) -> sort/RLE/raster into the 64-bit visibility buffer
 * -> resolve (deferred shading) into the shared GL texture.
 *
 * Options: --no-spheres draws bonds only (the configuration of the old baseline).
 */

#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include <unordered_map>

#include <glm/glm.hpp>
#include <glad/glad.h>
#include <SDL3/SDL.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include "appSDLGL.h"
#include "geometry/cylinder/cylinder.h"
#include "utils/parallel/aux_functions.h"
#include "utils/benchmark_resources.h"
#include "utils/scene_config_loader.h"
#include "ux/input.h"
#include "ux/camera.h"
#include "ux/camera_controller.h"
#include "algorithms/frustum_cull.h"
#include "ux/cinematic/benchmark.h"
#include "ux/profiler/profiler.h"
#include "vis/gl/frame_buffer.h"
#include "vis/gl/texture.h"
#include "vis/gl/cu/canvas_cu.h"
#include "utils/parallel/cuda_checks.h"

#include "../../kernels/hybrid_binning/hybrid_binning_types.h"
#include "../../kernels/hybrid_binning/binning_pipeline.cuh"
#include "../../kernels/hybrid_binning/raster_kernels.cuh"

using uint = unsigned int;

struct HybridBinningConfig {
    int screenWidth = 1024;
    int screenHeight = 1024;
    int sphereCount = 0;
    int cylinderCount = 0;
    bool shown = true;
    int smallEntityThreshold = SMALL_ENTITY_THRESHOLD;
    /** Initial pair buffer size = avgEntitiesPerTile * totalTiles; it grows on demand. */
    int avgEntitiesPerTile = AVG_ENTITIES_PER_TILE;
    /** Draw the sphere pass (atoms). Disable with --no-spheres. */
    bool renderSpheres = true;
    double timerDuration = 48.0;
    int tilesX;
    int tilesY;
    int totalTiles;
    void computeDerivedValues() {
        tilesX = (screenWidth + TILE_SIZE - 1) / TILE_SIZE;
        tilesY = (screenHeight + TILE_SIZE - 1) / TILE_SIZE;
        totalTiles = tilesX * tilesY;
    }
};

/** Counters shown in the UI, from the classify pass of the same frame. */
struct BinningStats {
    unsigned int frustumPassed = 0;
    unsigned int smallEntities = 0;
    unsigned int pairs = 0;
};

class HybridBinningPipelineManager {
public:
    explicit HybridBinningPipelineManager(const HybridBinningConfig& config) : m_config(config) {}
    ~HybridBinningPipelineManager() {
        freeBinningResources(&m_sphereResources);
        freeBinningResources(&m_cylinderResources);
        cudaFree(m_visibility);
    }

    void initialize(int sphereCount, int cylinderCount) {
        m_sphereCount = sphereCount;
        m_cylinderCount = cylinderCount;
        CUDA_CHECK(cudaMalloc(&m_visibility, (size_t)m_config.screenWidth * m_config.screenHeight
                                                 * sizeof(unsigned long long)));
        const int perTile = m_config.avgEntitiesPerTile > 0 ? m_config.avgEntitiesPerTile : AVG_ENTITIES_PER_TILE;
        const unsigned int pairCapacity = (std::max)(perTile * m_config.totalTiles, m_config.totalTiles * 4);
        initBinningResources(&m_sphereResources, PrimitiveType::Sphere, sphereCount, m_config.totalTiles, pairCapacity);
        initBinningResources(&m_cylinderResources, PrimitiveType::Cylinder, cylinderCount, m_config.totalTiles, pairCapacity);
        std::cout << "Binning pipeline initialized: " << sphereCount << " spheres, " << cylinderCount
                  << " cylinders, " << pairCapacity << " initial pairs per type" << std::endl;
    }

    /**
     * Renders one frame into @p outputImage. Queues all work on @p stream and blocks
     * once, after classification, to read the pair counts (CUB sorts take the item
     * count on the host; a stale count would drop primitives).
     */
    void executeFrame(
        const glm::vec4* d_spheres,
        const Cylinder* d_cylinders,
        cudaSurfaceObject_t outputImage,
        Camera& camera,
        const Frustum& frustum,
        cudaStream_t stream)
    {
        nvtxRangePushA("Hybrid Binning Frame");
        HybridConstants constants;
        constants.view = camera.getView();
        constants.proj = camera.getProjection();
        constants.frustumPlanes[0] = glm::vec4(frustum.topFace.normal, frustum.topFace.distance);
        constants.frustumPlanes[1] = glm::vec4(frustum.bottomFace.normal, frustum.bottomFace.distance);
        constants.frustumPlanes[2] = glm::vec4(frustum.rightFace.normal, frustum.rightFace.distance);
        constants.frustumPlanes[3] = glm::vec4(frustum.leftFace.normal, frustum.leftFace.distance);
        constants.frustumPlanes[4] = glm::vec4(frustum.farFace.normal, frustum.farFace.distance);
        constants.frustumPlanes[5] = glm::vec4(frustum.nearFace.normal, frustum.nearFace.distance);
        constants.screenWidth = m_config.screenWidth;
        constants.screenHeight = m_config.screenHeight;
        constants.sphereCount = m_sphereCount;
        constants.cylinderCount = m_cylinderCount;
        constants.tilesX = m_config.tilesX;
        constants.tilesY = m_config.tilesY;
        constants.totalTiles = m_config.totalTiles;
        constants.smallEntityThreshold = m_config.smallEntityThreshold;
        constants.benchmark = 1;

        // Primary rays: ray(px,py) = rayStart + (px+0.5)*dx + (py+0.5)*dy in camera space
        {
            rc::RayCamera& ray = constants.camera;
            const float aspectRatio = (float)m_config.screenWidth / (float)m_config.screenHeight;
            const float fovTan = tanf(glm::radians(camera.getFov()) * 0.5f);
            const float halfFovTan = fovTan * aspectRatio;

            ray.position = camera.getPosition();
            ray.front = camera.getFront();
            ray.up = camera.getUp();
            ray.right = camera.getRight();

            // Corner ray directions in world space
            const glm::vec3 corner00 = glm::normalize(-halfFovTan * ray.right - fovTan * ray.up + ray.front);
            const glm::vec3 corner10 = glm::normalize( halfFovTan * ray.right - fovTan * ray.up + ray.front);
            const glm::vec3 corner01 = glm::normalize(-halfFovTan * ray.right + fovTan * ray.up + ray.front);

            // To camera space via the rotation part of the view matrix
            const glm::mat3 viewRot = glm::mat3(constants.view);
            const glm::vec3 c00 = viewRot * corner00;
            const glm::vec3 c10 = viewRot * corner10;
            const glm::vec3 c01 = viewRot * corner01;

            ray.rayStart = c00;
            ray.dx = (c10 - c00) / (float)m_config.screenWidth;
            ray.dy = (c01 - c00) / (float)m_config.screenHeight;
            ray.pxScale = 2.0f * fovTan / (float)m_config.screenHeight;
        }

        nvtxRangePushA("Upload Constants");
        uploadHybridConstants(constants, stream);
        nvtxRangePop();

        nvtxRangePushA("Clear");
        launchVisibilityClear(m_visibility, m_config.screenWidth, m_config.screenHeight, stream);
        nvtxRangePop();

        BinningResources* active[2] = {nullptr, nullptr};
        int activeCount = 0;
        if (m_config.renderSpheres) active[activeCount++] = &m_sphereResources;
        active[activeCount++] = &m_cylinderResources;
        if (!m_config.renderSpheres) m_sphereResources.h_counters[0] = BinningCounters{};

        nvtxRangePushA("Classify");
        for (int i = 0; i < activeCount; ++i) classifyPrimitives(active[i], d_spheres, d_cylinders, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // A full pair buffer is grown and the type classified again, so nothing is dropped.
        for (int i = 0; i < activeCount; ++i) {
            for (int attempt = 0; attempt < 2 && growPairBufferIfNeeded(active[i]); ++attempt) {
                classifyPrimitives(active[i], d_spheres, d_cylinders, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
        nvtxRangePop();

        for (int i = 0; i < activeCount; ++i)
            rasterizePrimitives(active[i], d_spheres, d_cylinders, m_visibility, stream);

        nvtxRangePushA("Resolve");
        launchResolve(m_visibility, d_spheres, d_cylinders, m_config.screenWidth, m_config.screenHeight,
                      outputImage, stream);
        nvtxRangePop();

        nvtxRangePop();
    }

    BinningStats getSphereStats() const { return statsOf(m_sphereResources); }
    BinningStats getCylinderStats() const { return statsOf(m_cylinderResources); }

    void setSmallEntityThreshold(int threshold) {
        m_config.smallEntityThreshold = threshold;
    }

    void setRenderSpheres(bool enabled) { m_config.renderSpheres = enabled; }

private:
    static BinningStats statsOf(const BinningResources& r) {
        const BinningCounters& c = *r.h_counters;
        return {c.frustumPassed, c.smallEntities, c.pairs};
    }

    HybridBinningConfig m_config;
    int m_sphereCount = 0;
    int m_cylinderCount = 0;
    unsigned long long* m_visibility = nullptr;  ///< (depth << 32 | primitive id) per pixel
    BinningResources m_sphereResources;
    BinningResources m_cylinderResources;
};

HybridBinningConfig loadConfiguration() {
    HybridBinningConfig config;
    SceneSettings settings = SceneConfigLoader::loadDefault();
    SceneConfigLoader::applyToGlobals(settings);
    config.screenWidth = settings.screenWidth;
    config.screenHeight = settings.screenHeight;
    config.sphereCount = settings.sphereCount;
    config.cylinderCount = settings.cylinderCount;
    config.timerDuration = settings.timerDuration;
    config.smallEntityThreshold = SMALL_ENTITY_THRESHOLD;
    config.computeDerivedValues();
    return config;
}

int main(int argc, char* argv[]) {
    HybridBinningConfig config = loadConfiguration();
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-spheres") == 0) config.renderSpheres = false;

    std::cout << "=============================================" << std::endl;
    std::cout << "  Hybrid CUDA Binning Pipeline              " << std::endl;
    std::cout << "  (Sort-based tile binning, no linked lists)" << std::endl;
    std::cout << "=============================================" << std::endl;

    std::cout << "Screen: " << config.screenWidth << "x" << config.screenHeight
              << "  Tiles: " << config.tilesX << "x" << config.tilesY << std::endl;

    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0) {
        std::cerr << "No CUDA devices found." << std::endl;
        return 1;
    }
    cudaSetDevice(0);

    AppOpenGL window("Hybrid CUDA Binning", config.screenWidth, config.screenHeight, config.shown);
    Camera camera(config.screenWidth, config.screenHeight);
    camera.SetPosition(0.0f, 0.0f, 0.0f);
    CameraController cameraController(window, camera);

    std::vector<Sphere> spheres;
    std::vector<Cylinder> cylinders;
    getCompleteScene(spheres, config.sphereCount, cylinders, config.cylinderCount);
    const int actualSphereCount = static_cast<int>(spheres.size());
    const int actualCylinderCount = static_cast<int>(cylinders.size());
    std::cout << "Scene: " << actualSphereCount << " spheres, " << actualCylinderCount << " cylinders" << std::endl;

    std::vector<std::pair<glm::vec3, glm::vec3>> checkpoints = getCheckpoints(config.sphereCount, spheres, cylinders);
    CanvasCUDA canvas(GL_TEXTURE_2D, GL_RGBA8, config.screenWidth, config.screenHeight);
    canvas.setFBO(GL_COLOR_ATTACHMENT0);
    TextureCUDAWrapper& texWrapper = canvas.getCUDATextureWrapper();

    // OpenGL never reads the scene, so it lives in plain device memory instead of
    // GL buffers that would have to stay mapped (undefined behaviour while GL uses them).
    glm::vec4* d_spheres = nullptr;
    Cylinder* d_cylinders = nullptr;
    CUDA_CHECK(cudaMalloc(&d_spheres, (std::max)(actualSphereCount, 1) * sizeof(Sphere)));
    CUDA_CHECK(cudaMalloc(&d_cylinders, (std::max)(actualCylinderCount, 1) * sizeof(Cylinder)));
    CUDA_CHECK(cudaMemcpy(d_spheres, spheres.data(), actualSphereCount * sizeof(Sphere), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cylinders, cylinders.data(), actualCylinderCount * sizeof(Cylinder), cudaMemcpyHostToDevice));

    spheres.clear();
    cylinders.clear();

    HybridBinningPipelineManager pipeline(config);
    pipeline.initialize(actualSphereCount, actualCylinderCount);
    std::cout << "Sphere pass: " << (config.renderSpheres ? "on" : "off (--no-spheres)") << std::endl;

    Benchmark benchmark(cameraController, checkpoints);
    int visibleSpheres = actualSphereCount, drawnSpheres = actualSphereCount;
    int visibleCylinders = actualCylinderCount, drawnCylinders = actualCylinderCount;
    Profiler profiler(window, "media/csv/cuda_hybrid_binning/frame_times.csv",
                      "media/csv/cuda_hybrid_binning/process_times.csv",
                      actualSphereCount, actualCylinderCount, 0, config.timerDuration);

    std::unordered_map<std::string, int*> sceneData = {
        {"Screen width", &config.screenWidth},
        {"Screen height", &config.screenHeight},
        {"Sphere count", &config.sphereCount},
        {"Visible spheres", &visibleSpheres},
        {"Drawn spheres", &drawnSpheres},
        {"Cylinder count", &config.cylinderCount},
        {"Visible cylinders", &visibleCylinders},
        {"Drawn cylinders", &drawnCylinders}
    };
    window.setupSceneInfoGui("Scene Info", sceneData);
    window.setupCameraGui("Camera Info", &camera);
    window.setupInputInfoGui("Input Info");
    window.setupBenchmarkInfoGui("Benchmark", &benchmark);

    int tileSize = TILE_SIZE;
    int maxEntitiesPerTile = config.avgEntitiesPerTile;
    window.setupPipelineConfigGui("Pipeline Config",
        config.smallEntityThreshold, tileSize,
        maxEntitiesPerTile, config.tilesX, config.tilesY);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    // A surface object may only be destroyed once no kernel uses it. The one of frame N
    // is retired during frame N+1, after that frame's synchronization point.
    cudaSurfaceObject_t retiredSurface = 0;
    bool isRunning = true;
    while (isRunning) {
        cameraController.cameraUpdate();
        benchmark.update();
        profiler.updateProfiler(benchmark.getCheckpointID(), visibleSpheres, drawnSpheres, visibleCylinders, drawnCylinders);

        Frustum frustum(camera);
        pipeline.setSmallEntityThreshold(config.smallEntityThreshold);

        // Map around the CUDA work only. Unmapping on the stream makes the GL blit below
        // wait for the kernels, so neither glFinish nor a stream sync is needed here.
        texWrapper.cudaMapResources(stream);
        texWrapper.cudaCreateSurfaceObj();
        const cudaSurfaceObject_t surface = texWrapper.releaseSurfaceObj();
        pipeline.executeFrame(d_spheres, d_cylinders, surface, camera, frustum, stream);
        if (retiredSurface) CUDA_CHECK(cudaDestroySurfaceObject(retiredSurface));
        retiredSurface = surface;
        texWrapper.cudaUnmapResources(stream);

        const BinningStats sphereStats = pipeline.getSphereStats();
        const BinningStats cylinderStats = pipeline.getCylinderStats();
        visibleSpheres = static_cast<int>(sphereStats.frustumPassed);
        drawnSpheres = static_cast<int>(sphereStats.smallEntities + sphereStats.pairs);
        visibleCylinders = static_cast<int>(cylinderStats.frustumPassed);
        drawnCylinders = static_cast<int>(cylinderStats.smallEntities + cylinderStats.pairs);

        glBindFramebuffer(GL_READ_FRAMEBUFFER, canvas.getFramebuffer().getId());
        isRunning = window.update();
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (retiredSurface) CUDA_CHECK(cudaDestroySurfaceObject(retiredSurface));
    cudaStreamDestroy(stream);
    cudaFree(d_spheres);
    cudaFree(d_cylinders);
    std::cout << "Done." << std::endl;
    return 0;
}
