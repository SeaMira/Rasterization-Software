/**
 * @file tiled_raster_binning.cu
 * @brief Work-group expansion from RLE + unified tiled rasterization.
 * After sort+RLE, each tile's entities are split into work groups of SHARED_BATCH_SIZE.
 * Each CUDA block processes one work group: loads entities into shared memory,
 * ray-traces, and uses atomicMin on the visibility buffer.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <glm/glm.hpp>

#include "raster_kernels.cuh"
#include "render/profiling_sm.cuh"

extern __constant__ HybridConstants hybridCst;

// ─────────── Work-group expansion from RLE results ───────────

/**
 * Expand RLE runs into a flat work-group dispatch list.
 * Run i is a tile with d_runCount[i] entities starting at d_runStart[i] in the
 * sorted pairs array, split into ceil(count/SHARED_BATCH_SIZE) work groups.
 * The host only knows an upper bound of the run count; *d_numRuns is the real one.
 */
__global__ void expandWorkGroupsKernel(
    const unsigned int* __restrict__ d_runTileId,
    const unsigned int* __restrict__ d_runCount,
    const unsigned int* __restrict__ d_runStart,
    const unsigned int* __restrict__ d_numRuns,
    unsigned int* __restrict__ d_wgTileId,
    unsigned int* __restrict__ d_wgEntityStart,
    unsigned int* __restrict__ d_wgEntityCount,
    unsigned int* __restrict__ d_wgTotalCount)
{
    PF_SM_KERNEL();
    const unsigned int runIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (runIdx >= *d_numRuns) return;

    const unsigned int tileId   = d_runTileId[runIdx];
    if (tileId >= (unsigned int)hybridCst.totalTiles) return;  // padding of the graph version
    const unsigned int count    = d_runCount[runIdx];
    const unsigned int runStart = d_runStart[runIdx];
    const unsigned int numWG    = (count + SHARED_BATCH_SIZE - 1) / SHARED_BATCH_SIZE;

    const unsigned int baseSlot = atomicAdd(d_wgTotalCount, numWG);

    for (unsigned int g = 0; g < numWG; g++) {
        const unsigned int wgStart = g * SHARED_BATCH_SIZE;
        d_wgTileId     [baseSlot + g] = tileId;
        d_wgEntityStart[baseSlot + g] = runStart + wgStart;
        d_wgEntityCount[baseSlot + g] = min((unsigned int)SHARED_BATCH_SIZE, count - wgStart);
    }
}

// ─────────── Sphere tiled raster (one block per work group) ───────────

__global__ void tiledSphereRasterWGKernel(
    const glm::vec4* __restrict__ d_spheres,
    const unsigned long long* __restrict__ d_pairsSorted,
    const unsigned int* __restrict__ d_wgTileId,
    const unsigned int* __restrict__ d_wgEntityStart,
    const unsigned int* __restrict__ d_wgEntityCount,
    const unsigned int* __restrict__ d_wgTotalCount,
    unsigned long long* __restrict__ visibility)
{
    PF_SM_KERNEL();
    __shared__ glm::vec4 shSphere[SHARED_BATCH_SIZE];  // center, effective radius
    __shared__ unsigned int shId[SHARED_BATCH_SIZE];

    const unsigned int wgIdx = blockIdx.x;
    if (wgIdx >= *d_wgTotalCount) return;  // the grid is an upper bound

    const unsigned int tileIdx     = __ldg(&d_wgTileId[wgIdx]);
    const unsigned int entityStart = __ldg(&d_wgEntityStart[wgIdx]);
    const unsigned int entityCount = __ldg(&d_wgEntityCount[wgIdx]);

    const unsigned int tileX = tileIdx % hybridCst.tilesX;
    const unsigned int tileY = tileIdx / hybridCst.tilesX;
    const int pixelX = tileX * TILE_SIZE + threadIdx.x;
    const int pixelY = tileY * TILE_SIZE + threadIdx.y;
    const rc::RayCamera camera = hybridCst.camera;

    // Load entities into shared memory
    const unsigned int localIdx = threadIdx.y * TILE_SIZE + threadIdx.x;
    if (localIdx < entityCount) {
        const unsigned int sphereIndex = (unsigned int)(d_pairsSorted[entityStart + localIdx] & 0xFFFFFFFFu);
        const glm::vec4 posR = d_spheres[sphereIndex];
        const float effRadius = rc::effectiveSphereRadius(camera, glm::vec3(posR), posR.w);
        shSphere[localIdx] = glm::vec4(glm::vec3(posR), effRadius);
        shId[localIdx] = rc::makePrimitiveId(false, false, sphereIndex);
    }
    __syncthreads();

    if (pixelX >= hybridCst.screenWidth || pixelY >= hybridCst.screenHeight) return;

    const glm::vec3 rd = rc::primaryRay(camera, pixelX, pixelY);
    unsigned long long nearest = rc::kEmptyVisibility;

    for (unsigned int i = 0; i < entityCount; i++) {
        const glm::vec4 sphere = shSphere[i];
        const rc::Hit hit = rc::intersectSphere(camera.position, rd, glm::vec3(sphere), sphere.w);
        if (hit.valid) {
            nearest = min(nearest, rc::packVisibility(rc::viewDepth(camera, rd, hit.t), shId[i]));
        }
    }

    // atomicMin since several blocks may share a tile
    if (nearest != rc::kEmptyVisibility) {
        atomicMin(&visibility[pixelY * hybridCst.screenWidth + pixelX], nearest);
    }
}

// ─────────── Cylinder tiled raster (one block per work group) ───────────

template <bool Caps>
__global__ void tiledCylinderRasterWGKernel(
    const Cylinder* __restrict__ d_cylinders,
    const glm::vec4* __restrict__ d_spheres,
    const unsigned long long* __restrict__ d_pairsSorted,
    const unsigned int* __restrict__ d_wgTileId,
    const unsigned int* __restrict__ d_wgEntityStart,
    const unsigned int* __restrict__ d_wgEntityCount,
    const unsigned int* __restrict__ d_wgTotalCount,
    unsigned long long* __restrict__ visibility)
{
    PF_SM_KERNEL();
    __shared__ glm::vec4 shPa[SHARED_BATCH_SIZE];  // endpoint A, effective radius
    __shared__ glm::vec4 shPb[SHARED_BATCH_SIZE];
    __shared__ unsigned int shId[SHARED_BATCH_SIZE];

    const unsigned int wgIdx = blockIdx.x;
    if (wgIdx >= *d_wgTotalCount) return;  // the grid is an upper bound

    const unsigned int tileIdx     = __ldg(&d_wgTileId[wgIdx]);
    const unsigned int entityStart = __ldg(&d_wgEntityStart[wgIdx]);
    const unsigned int entityCount = __ldg(&d_wgEntityCount[wgIdx]);

    const unsigned int tileX = tileIdx % hybridCst.tilesX;
    const unsigned int tileY = tileIdx / hybridCst.tilesX;
    const int pixelX = tileX * TILE_SIZE + threadIdx.x;
    const int pixelY = tileY * TILE_SIZE + threadIdx.y;
    const rc::RayCamera camera = hybridCst.camera;

    // Load entities into shared memory
    const unsigned int localIdx = threadIdx.y * TILE_SIZE + threadIdx.x;
    if (localIdx < entityCount) {
        const unsigned int cylIndex = (unsigned int)(d_pairsSorted[entityStart + localIdx] & 0xFFFFFFFFu);
        const Cylinder cyl = d_cylinders[cylIndex];
        const glm::vec3 pa = glm::vec3(d_spheres[cyl.sphereIndexA]);
        const glm::vec3 pb = glm::vec3(d_spheres[cyl.sphereIndexB]);
        shPa[localIdx] = glm::vec4(pa, rc::effectiveCylinderRadius(camera, pa, pb, cyl.radius));
        shPb[localIdx] = glm::vec4(pb, 0.0f);
        shId[localIdx] = rc::makePrimitiveId(true, false, cylIndex);
    }
    __syncthreads();

    if (pixelX >= hybridCst.screenWidth || pixelY >= hybridCst.screenHeight) return;

    const glm::vec3 rd = rc::primaryRay(camera, pixelX, pixelY);
    unsigned long long nearest = rc::kEmptyVisibility;

    for (unsigned int i = 0; i < entityCount; i++) {
        const rc::Hit hit = rc::intersectCylinderWith<Caps>(camera.position, rd, glm::vec3(shPa[i]),
                                                            glm::vec3(shPb[i]), shPa[i].w);
        if (hit.valid) {
            nearest = min(nearest, rc::packVisibility(rc::viewDepth(camera, rd, hit.t), shId[i]));
        }
    }

    if (nearest != rc::kEmptyVisibility) {
        atomicMin(&visibility[pixelY * hybridCst.screenWidth + pixelX], nearest);
    }
}

// ─────────── Launch wrappers (extern "C") ───────────

extern "C" void launchExpandWorkGroups(
    const unsigned int* d_runTileId,
    const unsigned int* d_runCount,
    const unsigned int* d_runStart,
    const unsigned int* d_numRuns,
    unsigned int maxRuns,
    unsigned int* d_wgTileId,
    unsigned int* d_wgEntityStart,
    unsigned int* d_wgEntityCount,
    unsigned int* d_wgTotalCount,
    cudaStream_t stream)
{
    if (maxRuns == 0) return;
    const int threads = 256;
    const int blocks = (maxRuns + threads - 1) / threads;
    expandWorkGroupsKernel<<<blocks, threads, 0, stream>>>(
        d_runTileId, d_runCount, d_runStart, d_numRuns,
        d_wgTileId, d_wgEntityStart, d_wgEntityCount, d_wgTotalCount);
    HB_CHECK_LAUNCH("expand work groups");
}

extern "C" void launchTiledSphereRasterWG(
    const glm::vec4* d_spheres,
    const unsigned long long* d_pairsSorted,
    const unsigned int* d_wgTileId,
    const unsigned int* d_wgEntityStart,
    const unsigned int* d_wgEntityCount,
    const unsigned int* d_wgTotalCount,
    unsigned int maxWorkGroups,
    unsigned long long* d_visibility,
    cudaStream_t stream)
{
    if (maxWorkGroups == 0) return;
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(maxWorkGroups, 1);
    tiledSphereRasterWGKernel<<<grid, block, 0, stream>>>(
        d_spheres, d_pairsSorted, d_wgTileId, d_wgEntityStart, d_wgEntityCount,
        d_wgTotalCount, d_visibility);
    HB_CHECK_LAUNCH("tiled sphere raster");
}

extern "C" void launchTiledCylinderRasterWG(
    const Cylinder* d_cylinders,
    const glm::vec4* d_spheres,
    const unsigned long long* d_pairsSorted,
    const unsigned int* d_wgTileId,
    const unsigned int* d_wgEntityStart,
    const unsigned int* d_wgEntityCount,
    const unsigned int* d_wgTotalCount,
    unsigned int maxWorkGroups,
    unsigned long long* d_visibility,
    bool caps,
    cudaStream_t stream)
{
    if (maxWorkGroups == 0) return;
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(maxWorkGroups, 1);
    if (caps)
        tiledCylinderRasterWGKernel<true><<<grid, block, 0, stream>>>(
            d_cylinders, d_spheres, d_pairsSorted, d_wgTileId, d_wgEntityStart, d_wgEntityCount,
            d_wgTotalCount, d_visibility);
    else
        tiledCylinderRasterWGKernel<false><<<grid, block, 0, stream>>>(
            d_cylinders, d_spheres, d_pairsSorted, d_wgTileId, d_wgEntityStart, d_wgEntityCount,
            d_wgTotalCount, d_visibility);
    HB_CHECK_LAUNCH("tiled cylinder raster");
}
