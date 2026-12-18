/**
 * @file frustum_bbox_classify.cu
 * @brief Frustum culling + BBox + Size classification (same as hybrid, for binning pipeline).
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <glm/glm.hpp>

#include "raster_kernels.cuh"
#include "screen_bounds.cuh"

__constant__ HybridConstants hybridCst;

__device__ inline bool isOnOrForwardOfPlane(const glm::vec4& plane, const glm::vec4& spherePosR) {
    float d = glm::dot(glm::vec3(plane), glm::vec3(spherePosR)) - plane.w;
    return d >= -spherePosR.w;
}

__device__ inline bool isOnOrForwardPlaneAABB(glm::vec4 plane, _BBox3D& bbox) 
{
    glm::vec3 negativeVertex = bbox.mMin;
    glm::vec3 normal = glm::vec3(plane.x, plane.y, plane.z);
    float distance = plane.w;

    if (normal.x >= 0) negativeVertex.x = bbox.mMax.x;
        else negativeVertex.x = bbox.mMin.x;

    if (normal.y >= 0) negativeVertex.y = bbox.mMax.y;
        else negativeVertex.y = bbox.mMin.y;

    if (normal.z >= 0) negativeVertex.z = bbox.mMax.z;
        else negativeVertex.z = bbox.mMin.z;

    return glm::dot(normal, negativeVertex) - distance >= 0;
}

__device__ inline bool isSphereInsideFrustum(const glm::vec4& spherePosR) {
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        if (!isOnOrForwardOfPlane(hybridCst.frustumPlanes[i], spherePosR))
            return false;
    }
    return true;
}

__device__ inline bool isCylinderInsideFrustum(const glm::vec3 pa,
    const glm::vec3 pb, float radius)
{
    glm::vec3 a = pb - pa;
    glm::vec3 e = radius*sqrt( 1.0f - a*a/glm::dot(a,a) );
    glm::vec3 pa_sub_e = pa - e;
    glm::vec3 pb_sub_e = pb - e;
    glm::vec3 pa_add_e = pa + e;
    glm::vec3 pb_add_e = pb + e;
    _BBox3D bbox3d = _BBox3D{glm::vec3(fminf(pa_sub_e.x, pb_sub_e.x), fminf(pa_sub_e.y, pb_sub_e.y), fminf(pa_sub_e.z, pb_sub_e.z)), glm::vec3(fmaxf(pa_add_e.x, pb_add_e.x), fmaxf(pa_add_e.y, pb_add_e.y), fmaxf(pa_add_e.z, pb_add_e.z))};
    return isOnOrForwardPlaneAABB(hybridCst.frustumPlanes[0], bbox3d) &&
    isOnOrForwardPlaneAABB(hybridCst.frustumPlanes[1], bbox3d) &&
    isOnOrForwardPlaneAABB(hybridCst.frustumPlanes[2], bbox3d) &&
    isOnOrForwardPlaneAABB(hybridCst.frustumPlanes[3], bbox3d) &&
    isOnOrForwardPlaneAABB(hybridCst.frustumPlanes[4], bbox3d) &&
    isOnOrForwardPlaneAABB(hybridCst.frustumPlanes[5], bbox3d);
}

__global__ void sphereFrustumBBoxClassifyKernel(
    const glm::vec4* __restrict__ spheres,
    unsigned int* __restrict__ smallSphereIndices,
    BinningCounters* __restrict__ counters,
    unsigned long long* __restrict__ d_tile_entity_pairs,
    unsigned int maxPairs)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hybridCst.sphereCount) return;
    
    glm::vec4 spherePosR = spheres[idx];
    if (!isSphereInsideFrustum(spherePosR)) return;
    
    if (hybridCst.benchmark) atomicAdd(&counters->frustumPassed, 1u);
    
    const glm::vec3 camCenter = glm::vec3(hybridCst.view * glm::vec4(glm::vec3(spherePosR), 1.0f));
    const hb::ScreenBox box = hb::sphereScreenBox(hybridCst, camCenter, spherePosR.w);
    if (box.empty) return;  // inside the frustum planes but projects off screen

    const glm::vec2 screenMin(floorf(box.minX), floorf(box.minY));
    const glm::vec2 screenMax(ceilf(box.maxX), ceilf(box.maxY));
    float width = screenMax.x - screenMin.x;
    float height = screenMax.y - screenMin.y;
    float area = width * height;
    // NOTE: Sub-pixel entities are NOT discarded here. The small-entity raster
    // uses a point-fallback (1-pixel write at the projected center) for bboxes
    // <= 1x1 to avoid concentric-ring moire artifacts caused by single-ray-
    // per-pixel sub-pixel sampling.

    if (area <= (float)hybridCst.smallEntityThreshold) 
    {
        unsigned int outIdx = atomicAdd(&counters->smallEntities, 1u);
        if (outIdx < (unsigned int)hybridCst.sphereCount)
            smallSphereIndices[outIdx] = idx;
    } 
    else 
    {
        atomicAdd(&counters->tiledEntities, 1u);
        int tileMinX = (int)(screenMin.x / TILE_SIZE);
        int tileMinY = (int)(screenMin.y / TILE_SIZE);
        int tileMaxX = (int)(screenMax.x / TILE_SIZE);
        int tileMaxY = (int)(screenMax.y / TILE_SIZE);
        if (tileMinX < 0) tileMinX = 0;
        if (tileMinY < 0) tileMinY = 0;
        if (tileMaxX >= hybridCst.tilesX) tileMaxX = hybridCst.tilesX - 1;
        if (tileMaxY >= hybridCst.tilesY) tileMaxY = hybridCst.tilesY - 1;
        for (int ty = tileMinY; ty <= tileMaxY; ++ty) {
            for (int tx = tileMinX; tx <= tileMaxX; ++tx) {
                unsigned int tileId = (unsigned int)(ty * hybridCst.tilesX + tx);
                unsigned long long pair = ((unsigned long long)tileId << 32) | (unsigned long long)idx;
                // Counts every pair even past maxPairs, so the host sees the real demand.
                unsigned int outIdx = atomicAdd(&counters->pairs, 1u);
                if (outIdx < maxPairs)
                    d_tile_entity_pairs[outIdx] = pair;
            }
        }
    }
}

// Compute area of quadrilateral using shoelace formula
__device__ inline float quadArea(const glm::vec2& q0, const glm::vec2& q1, const glm::vec2& q2, const glm::vec2& q3) 
{
    return 0.5f * fabsf(
        (q0.x * q1.y - q1.x * q0.y) +
        (q1.x * q2.y - q2.x * q1.y) +
        (q2.x * q3.y - q3.x * q2.y) +
        (q3.x * q0.y - q0.x * q3.y)
    );
}

__global__ void cylinderFrustumBBoxClassifyKernel(
    const Cylinder* __restrict__ cylinders,
    const glm::vec4* __restrict__ spheres,
    unsigned int* __restrict__ smallCylinderIndices,
    BinningCounters* __restrict__ counters,
    unsigned long long* __restrict__ d_tile_entity_pairs,
    unsigned int maxPairs)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hybridCst.cylinderCount) return;
    
    Cylinder cyl = cylinders[idx];
    glm::vec4 sA = spheres[cyl.sphereIndexA];
    glm::vec4 sB = spheres[cyl.sphereIndexB];
    glm::vec3 pa = glm::vec3(sA);
    glm::vec3 pb = glm::vec3(sB);
    float radius = cyl.radius;
    if (!isCylinderInsideFrustum(pa, pb, radius)) return;
    
    if (hybridCst.benchmark) atomicAdd(&counters->frustumPassed, 1u);
    
    glm::vec2 projectedPoints[4];
    if (!hb::cylinderScreenQuad(hybridCst, pa, pb, radius, hybridCst.cylinderCaps != 0, projectedPoints))
        return;

    // Convert NDC to screen coordinates and compute screen bbox
    float screenMinX = 1e6f, screenMinY = 1e6f, screenMaxX = -1e6f, screenMaxY = -1e6f;
    for (int i = 0; i < 4; i++) 
    {
        projectedPoints[i].x = fmaf(projectedPoints[i].x, 0.5f, 0.5f) * (float)hybridCst.screenWidth;
        projectedPoints[i].y = fmaf(projectedPoints[i].y, 0.5f, 0.5f) * (float)hybridCst.screenHeight;
        if (projectedPoints[i].x < screenMinX) screenMinX = projectedPoints[i].x;
        if (projectedPoints[i].y < screenMinY) screenMinY = projectedPoints[i].y;
        if (projectedPoints[i].x > screenMaxX) screenMaxX = projectedPoints[i].x;
        if (projectedPoints[i].y > screenMaxY) screenMaxY = projectedPoints[i].y;
    }
    
    float area = quadArea(projectedPoints[0], projectedPoints[1], projectedPoints[2], projectedPoints[3]);
    // NOTE: Sub-pixel cylinders are NOT discarded here; the small-cylinder
    // raster uses point-fallback for tiny bboxes (see small_entity_raster.cu).

    if (area <= (float)hybridCst.smallEntityThreshold) {
        unsigned int outIdx = atomicAdd(&counters->smallEntities, 1u);
        if (outIdx < (unsigned int)hybridCst.cylinderCount)
            smallCylinderIndices[outIdx] = idx;
        } 
    else 
    {
        atomicAdd(&counters->tiledEntities, 1u);
        screenMinX = fmaxf(0.0f, screenMinX);
        screenMinY = fmaxf(0.0f, screenMinY);
        screenMaxX = fminf((float)hybridCst.screenWidth, screenMaxX);
        screenMaxY = fminf((float)hybridCst.screenHeight, screenMaxY);
        int tileMinX = (int)(screenMinX / TILE_SIZE);
        int tileMinY = (int)(screenMinY / TILE_SIZE);
        int tileMaxX = (int)(screenMaxX / TILE_SIZE);
        int tileMaxY = (int)(screenMaxY / TILE_SIZE);
        if (tileMinX < 0) tileMinX = 0;
        if (tileMinY < 0) tileMinY = 0;
        if (tileMaxX >= hybridCst.tilesX) tileMaxX = hybridCst.tilesX - 1;
        if (tileMaxY >= hybridCst.tilesY) tileMaxY = hybridCst.tilesY - 1;
        for (int ty = tileMinY; ty <= tileMaxY; ++ty) {
            for (int tx = tileMinX; tx <= tileMaxX; ++tx) {
                unsigned int tileId = (unsigned int)(ty * hybridCst.tilesX + tx);
                unsigned long long pair = ((unsigned long long)tileId << 32) | (unsigned long long)idx;
                // Counts every pair even past maxPairs, so the host sees the real demand.
                unsigned int outIdx = atomicAdd(&counters->pairs, 1u);
                if (outIdx < maxPairs)
                    d_tile_entity_pairs[outIdx] = pair;
            }
        }
    }
}

extern "C" void uploadHybridConstants(const HybridConstants& constants, cudaStream_t stream) {
    cudaMemcpyToSymbolAsync(hybridCst, &constants, sizeof(HybridConstants), 0, cudaMemcpyHostToDevice, stream);
}

extern "C" void launchSphereFrustumBBoxClassify(
    const glm::vec4* d_spheres,
    unsigned int* d_smallIndices,
    BinningCounters* d_counters,
    unsigned long long* d_pairs,
    int sphereCount,
    unsigned int maxPairs,
    cudaStream_t stream)
{
    dim3 block(CULL_BLOCK_SIZE);
    dim3 grid((sphereCount + block.x - 1) / block.x);
    sphereFrustumBBoxClassifyKernel<<<grid, block, 0, stream>>>(
        d_spheres, d_smallIndices, d_counters, d_pairs, maxPairs);
    HB_CHECK_LAUNCH("sphere classify");
}

extern "C" void launchCylinderFrustumBBoxClassify(
    const Cylinder* d_cylinders,
    const glm::vec4* d_spheres,
    unsigned int* d_smallIndices,
    BinningCounters* d_counters,
    unsigned long long* d_pairs,
    int cylinderCount,
    unsigned int maxPairs,
    cudaStream_t stream)
{
    dim3 block(CULL_BLOCK_SIZE);
    dim3 grid((cylinderCount + block.x - 1) / block.x);
    cylinderFrustumBBoxClassifyKernel<<<grid, block, 0, stream>>>(
        d_cylinders, d_spheres, d_smallIndices, d_counters, d_pairs, maxPairs);
    HB_CHECK_LAUNCH("cylinder classify");
}
