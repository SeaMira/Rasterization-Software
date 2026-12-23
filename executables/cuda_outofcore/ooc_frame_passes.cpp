#include "ooc_frame_passes.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

#include <nvtx3/nvToolsExt.h>

#include "algorithms/frustum_cull.h"
#include "ooc_kernels.h"
#include "render/profiling.h"

namespace ooc
{

namespace
{

/** A pass for the profiler and for the NVIDIA tools (NVTX), for the duration of a scope. */
struct Range
{
    explicit Range(const char* name)
    {
        nvtxRangePushA(name);
        PF_PUSH_CUDA(name);
    }
    ~Range()
    {
        PF_POP();
        nvtxRangePop();
    }
};

/**
 * Pixels of the box of a sphere above which it is drawn by tiles. The smallest that one thread per
 * sphere does not notice; between 256 and 4096 the frame times are alike.
 */
constexpr int kNearPixels = 1024;

} // namespace

OocConstants makeCullConstants(Camera& camera, int width, int height, const GpuResources& gpu,
                               const OocConfig& config, int poolSlots, float visibilityThreshold)
{
    const Frustum frustum(camera);

    OocConstants cst{};
    cst.view     = camera.getView();
    cst.proj     = camera.getProjection();
    cst.viewProj = cst.proj * cst.view;
    cst.frustumPlanes[0] = glm::vec4(frustum.topFace.normal,    frustum.topFace.distance);
    cst.frustumPlanes[1] = glm::vec4(frustum.bottomFace.normal, frustum.bottomFace.distance);
    cst.frustumPlanes[2] = glm::vec4(frustum.rightFace.normal,  frustum.rightFace.distance);
    cst.frustumPlanes[3] = glm::vec4(frustum.leftFace.normal,   frustum.leftFace.distance);
    cst.frustumPlanes[4] = glm::vec4(frustum.farFace.normal,    frustum.farFace.distance);
    cst.frustumPlanes[5] = glm::vec4(frustum.nearFace.normal,   frustum.nearFace.distance);
    cst.cameraPos       = camera.getPosition();
    cst.front           = camera.getFront();
    cst.screenWidth     = width;
    cst.screenHeight    = height;
    cst.fov             = camera.getFov();
    cst.totalBlocks     = gpu.maxBlocks;
    cst.octreeNodeCount = gpu.maxOctreeNodes;
    cst.visibilityThreshold = std::max(visibilityThreshold, 1e-6f);
    cst.maxPoolSlots    = poolSlots;
    cst.atomsPerBlock   = config.atomsPerBlock;
    cst.occlusionMethod = static_cast<int>(config.occlusionMethod);
    cst.nearPlane       = camera.getNear();
    cst.farPlane        = camera.getFar();
    cst.lodAreaThreshold = OOC_DEFAULT_LOD_AREA_THRESHOLD;
    cst.lodTotalAtoms    = gpu.lodTotalAtoms;
    return cst;
}

OocRasterConstants makeRasterConstants(Camera& camera, int width, int height, bool nearTiles, bool exactBox)
{
    OocRasterConstants cst{};
    cst.proj = camera.getProjection();
    cst.screenWidth  = width;
    cst.screenHeight = height;
    cst.nearPixels = nearTiles ? kNearPixels : std::numeric_limits<int>::max();
    cst.farPlane  = camera.getFar();

    // ray(px, py) = rayStart + (px + 0.5) * dx + (py + 0.5) * dy, in camera space
    rc::RayCamera& ray = cst.camera;
    const float aspectRatio = static_cast<float>(width) / static_cast<float>(height);
    const float fovTan = std::tan(glm::radians(camera.getFov()) * 0.5f);
    const float halfFovTan = fovTan * aspectRatio;

    ray.position = camera.getPosition();
    ray.front = camera.getFront();
    ray.up = camera.getUp();
    ray.right = camera.getRight();

    const glm::vec3 corner00 = glm::normalize(-halfFovTan * ray.right - fovTan * ray.up + ray.front);
    const glm::vec3 corner10 = glm::normalize( halfFovTan * ray.right - fovTan * ray.up + ray.front);
    const glm::vec3 corner01 = glm::normalize(-halfFovTan * ray.right + fovTan * ray.up + ray.front);

    const glm::mat3 viewRot = glm::mat3(camera.getView());
    const glm::vec3 c00 = viewRot * corner00;
    const glm::vec3 c10 = viewRot * corner10;
    const glm::vec3 c01 = viewRot * corner01;

    ray.rayStart = c00;
    ray.dx = (c10 - c00) / static_cast<float>(width);
    ray.dy = (c01 - c00) / static_cast<float>(height);
    ray.pxScale = 2.0f * fovTan / static_cast<float>(height);
    cst.boxPad = exactBox ? oocExactBoxPad(ray.pxScale) : 1.0f;

    // The view matrix takes the front from (position + front) - position. Far from the origin that
    // rounding turns it by several hundredths of a pixel, and the rays above carry the turn. The box of a
    // sphere has to be where its rays are, so its camera space is the one those rays really have:
    // a ray is basis * viewRot * corner, and the corners are written in the basis.
    const glm::dmat3 basis(glm::dvec3(ray.right), glm::dvec3(ray.up), -glm::dvec3(ray.front));
    cst.rayView = glm::mat3(glm::inverse(basis) * glm::inverse(basis * glm::dmat3(viewRot)));
    return cst;
}

void traverseOctree(const GpuResources& gpu, const unsigned int* oneOnHost, cudaStream_t stream)
{
    Range range("Octree BFS Frustum Culling");

    cudaMemsetAsync(gpu.visibleBlockCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(gpu.lodActiveCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(gpu.lodNodeCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(gpu.filteredCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(gpu.rejectedCount.get(), 0, sizeof(unsigned int), stream);

    // The root is node 0; the queue starts with just it.
    cudaMemsetAsync(gpu.queueA.get(), 0, sizeof(unsigned int), stream);
    cudaMemcpyAsync(gpu.queueCountA.get(), oneOnHost, sizeof(unsigned int), cudaMemcpyHostToDevice, stream);

    unsigned int* inQueue  = gpu.queueA.get();
    unsigned int* outQueue = gpu.queueB.get();
    unsigned int* inCount  = gpu.queueCountA.get();
    unsigned int* outCount = gpu.queueCountB.get();

    const bool hasLod = gpu.lodTotalAtoms > 0;
    for (const unsigned int nodes : gpu.levelNodes) {
        const int launched = static_cast<int>(nodes);
        cudaMemsetAsync(outCount, 0, sizeof(unsigned int), stream);

        if (hasLod) {
            launchOctreeFrustumCullLevelLod(
                gpu.octree.get(), gpu.blockIndexBuffer.get(), inQueue, inCount,
                outQueue, outCount, gpu.visibleBlockIds.get(), gpu.visibleBlockCount.get(),
                gpu.maxVisibleBlocks, launched,
                gpu.lodNodes.get(), gpu.lodNodeCount.get(), gpu.lodActiveCount.get(), stream);
        } else {
            launchOctreeFrustumCullLevelIndirect(
                gpu.octree.get(), gpu.blockIndexBuffer.get(), inQueue, inCount,
                outQueue, outCount, gpu.visibleBlockIds.get(), gpu.visibleBlockCount.get(),
                gpu.maxVisibleBlocks, launched, stream);
        }
        std::swap(inQueue, outQueue);
        std::swap(inCount, outCount);
    }
}

void cullByOcclusion(const GpuResources& gpu, OocOcclusionMethod method, const HizView& hiz,
                     unsigned int bound, cudaStream_t stream)
{
    if (bound == 0) return;
    const unsigned int* count = gpu.visibleBlockCount.get();
    const unsigned int maxCount = static_cast<unsigned int>(gpu.maxVisibleBlocks);

    const bool ordered = needsOrder(method);
    if (ordered) {
        Range range("Depth Sort");
        const cudaError_t sortError = launchSortBlocksByDepth(
            gpu.blockMeta.get(), gpu.visibleBlockIds.get(), count, maxCount, bound,
            gpu.depthKeys.get(), gpu.sortedKeys.get(), gpu.sortedBlockIds.get(),
            gpu.sortTemp.get(), gpu.sortTemp.bytes(), stream);
        if (sortError != cudaSuccess)
            std::cerr << "[OOC] depth sort: " << cudaGetErrorString(sortError) << std::endl;
    }
    {
        Range range("Compute Block Depth+Area");
        launchComputeBlockDepthArea(gpu.blockMeta.get(),
                                    ordered ? gpu.sortedBlockIds.get() : gpu.visibleBlockIds.get(), count, maxCount, bound,
                                    gpu.depthInfo.get(), stream);
    }

    Range range("Occlusion Culling");
    const bool hizReady = hiz.texture != 0;
    switch (method) {
        case OocOcclusionMethod::PROBABILISTIC:
            launchProbabilisticOcclusion(gpu.depthInfo.get(), count, maxCount, bound,
                                         gpu.filteredBlockIds.get(), gpu.filteredCount.get(), stream);
            break;
        case OocOcclusionMethod::PROBABILISTIC_OVERLAP:
            launchProbabilisticOcclusionOverlap(gpu.depthInfo.get(), count, maxCount, bound,
                                                gpu.filteredBlockIds.get(), gpu.filteredCount.get(), stream);
            break;
        case OocOcclusionMethod::HIZ:
        case OocOcclusionMethod::HIZ_TWO_PHASE:
            if (hizReady)
                launchHizOcclusionCull(gpu.depthInfo.get(), count, maxCount, bound, hiz.texture, hiz.width, hiz.height,
                                       gpu.filteredBlockIds.get(), gpu.filteredCount.get(),
                                       method == OocOcclusionMethod::HIZ_TWO_PHASE ? gpu.rejected.get() : nullptr,
                                       gpu.rejectedCount.get(), stream);
            else
                launchNoOcclusionPassthrough(gpu.depthInfo.get(), count, maxCount, bound,
                                             gpu.filteredBlockIds.get(), gpu.filteredCount.get(), stream);
            break;
        case OocOcclusionMethod::HIZ_PROBABILISTIC:
            if (hizReady)
                launchHizProbabilisticOcclusion(gpu.depthInfo.get(), count, maxCount, bound, hiz.texture, hiz.width, hiz.height,
                                                gpu.hizPassFlags.get(), gpu.filteredBlockIds.get(),
                                                gpu.filteredCount.get(), stream);
            else
                launchProbabilisticOcclusion(gpu.depthInfo.get(), count, maxCount, bound,
                                             gpu.filteredBlockIds.get(), gpu.filteredCount.get(), stream);
            break;
        case OocOcclusionMethod::NONE:
        default:
            launchNoOcclusionPassthrough(gpu.depthInfo.get(), count, maxCount, bound,
                                         gpu.filteredBlockIds.get(), gpu.filteredCount.get(), stream);
            break;
    }
}

void resetProxyLists(const GpuResources& gpu, cudaStream_t stream)
{
    cudaMemsetAsync(gpu.lodDrawnCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(gpu.lodRejectedCount.get(), 0, sizeof(unsigned int), stream);
}

void cullProxies(const GpuResources& gpu, const HizView& hiz, unsigned int bound, cudaStream_t stream)
{
    Range range("Occlusion Culling LOD");
    launchLodNodesHiz(gpu.octree.get(), gpu.lodNodes.get(), gpu.lodNodeCount.get(), bound, hiz.texture, hiz.width,
                      hiz.height, gpu.lodDrawn.get(), gpu.lodDrawnCount.get(), gpu.lodRejected.get(),
                      gpu.lodRejectedCount.get(), stream);
}

void testRejectedProxies(const GpuResources& gpu, const HizView& hiz, unsigned int bound, cudaStream_t stream)
{
    cudaMemsetAsync(gpu.nearCount.get(), 0, sizeof(unsigned int), stream);  // the ones of the blocks are drawn
    cudaMemcpyAsync(gpu.lodFirstPhaseCount.get(), gpu.lodDrawnCount.get(), sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    Range range("Occlusion Culling LOD, second phase");
    launchLodNodesHiz(gpu.octree.get(), gpu.lodRejected.get(), gpu.lodRejectedCount.get(), bound, hiz.texture, hiz.width,
                      hiz.height, gpu.lodDrawn.get(), gpu.lodDrawnCount.get(), nullptr, nullptr, stream);
}

void resetDrawCounters(const GpuResources& gpu, const DrawSource& source, cudaStream_t stream)
{
    cudaMemsetAsync(gpu.missingCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(gpu.activeCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(gpu.rasterAtomCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(gpu.firstPhaseCount.get(), 0, sizeof(unsigned int), stream);
    if (source.cullProxies)
        cudaMemsetAsync(gpu.lodFirstPhaseCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(gpu.nearCount.get(), 0, sizeof(unsigned int), stream);
}

void rasterizeBlocks(const GpuResources& gpu, const DrawSource& source, unsigned int bound,
                     unsigned long long* visibility, cudaStream_t stream)
{
    Range range("Sphere Raster OOC");
    launchBlockRaster(source.pool, source.slotMap, gpu.filteredBlockIds.get(), gpu.firstPhaseCount.get(),
                      gpu.filteredCount.get(), gpu.blockAtomCounts.get(),
                      gpu.lodAtoms.get(), source.standIns ? gpu.standIn.get() : nullptr, source.firstProxy, bound,
                      static_cast<unsigned int>(source.atomsPerBlock), visibility,
                      gpu.nearSpheres.get(), gpu.nearCount.get(), gpu.rasterAtomCount.get(), gpu.activeCount.get(), gpu.missingCount.get(),
                      source.depthFirst, stream);
}

void rasterizeNear(const GpuResources& gpu, const DrawSource& source, unsigned long long* visibility,
                   cudaStream_t stream)
{
    if (!source.nearTiles) return;
    Range range("Sphere Raster OOC near");
    launchNearRaster(source.pool, gpu.lodAtoms.get(), source.firstProxy, gpu.nearSpheres.get(),
                     gpu.nearCount.get(), source.width, source.height, visibility, gpu.rasterAtomCount.get(), stream);
}

void rasterizeLod(const GpuResources& gpu, const DrawSource& source, unsigned int bound,
                  unsigned long long* visibility, cudaStream_t stream)
{
    Range range("Sphere Raster OOC LOD");
    launchLodRaster(gpu.octree.get(), (source.cullProxies ? gpu.lodDrawn : gpu.lodNodes).get(), gpu.lodFirstPhaseCount.get(),
                    (source.cullProxies ? gpu.lodDrawnCount : gpu.lodNodeCount).get(), bound,
                    gpu.lodAtoms.get(), source.firstProxy, visibility,
                    gpu.nearSpheres.get(), gpu.nearCount.get(), gpu.rasterAtomCount.get(), source.depthFirst, stream);
}

void updateHiz(const HizView& hiz, const unsigned long long* visibility, cudaStream_t stream)
{
    if (hiz.texture == 0) return;
    Range range("HiZ Downsample");
    launchHizDownsample(visibility, hiz.surface, hiz.screenWidth, hiz.screenHeight, hiz.width, hiz.height, stream);
}

void beginSecondPhase(const GpuResources& gpu, const HizView& hiz, const unsigned long long* visibility,
                      cudaStream_t stream)
{
    updateHiz(hiz, visibility, stream);
    cudaMemsetAsync(gpu.nearCount.get(), 0, sizeof(unsigned int), stream);
    cudaMemcpyAsync(gpu.firstPhaseCount.get(), gpu.filteredCount.get(), sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
}

void testRejected(const GpuResources& gpu, const HizView& hiz, unsigned int bound, cudaStream_t stream)
{
    Range range("Occlusion Culling, second phase");
    launchHizRetest(gpu.depthInfo.get(), gpu.rejected.get(), gpu.rejectedCount.get(), bound, hiz.texture,
                    hiz.width, hiz.height, gpu.filteredBlockIds.get(), gpu.filteredCount.get(), stream);
}

} // namespace ooc
