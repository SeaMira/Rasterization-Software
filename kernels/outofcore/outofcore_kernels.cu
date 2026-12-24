/**
 * @file outofcore_kernels.cu
 * @brief GPU kernels for out-of-core octree traversal, occlusion culling
 *        (multiple methods). Their result is the filtered block list that
 *        visibility_ooc.cu rasterizes.
 *
 * Occlusion culling methods (selected at runtime via OocConstants.occlusionMethod):
 *   0 = NONE                  — all visible blocks pass through
 *   1 = PROBABILISTIC         — Atomsviewer with real density Dc
 *   2 = PROBABILISTIC_OVERLAP — same but only accumulates v when blocks overlap
 *   3 = HIZ                   — HiZ test against the depth of the previous frame
 *   4 = HIZ_PROBABILISTIC     — HiZ (parallel) then probabilistic (sequential)
 *   5 = HIZ_TWO_PHASE         — HIZ, and what it rejects is tested again against the depth of
 *                               this frame, so a moving camera misses nothing
 *
 * Depths here are view depths (distance along the camera axis, world units), the
 * same quantity the visibility buffer stores, so the HiZ built from it compares
 * directly with the clip.w of a block corner.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <glm/glm.hpp>
#include <cub/device/device_radix_sort.cuh>

#include "outofcore/outofcore_types.h"

// ─────────────────── Constant memory ───────────────────

static __constant__ OocConstants oocCst;

extern "C" void uploadOocConstants(const OocConstants& constants, cudaStream_t stream) {
    cudaMemcpyToSymbolAsync(oocCst, &constants, sizeof(OocConstants), 0,
                            cudaMemcpyHostToDevice, stream);
}

/**
 * Number of valid entries of a list whose length lives on the device. The stages after the
 * BFS read it here instead of taking it from the host, so a graph can run them without
 * waiting for the BFS; their grids are upper bounds and the threads past the count return.
 */
__device__ inline unsigned int deviceCount(const unsigned int* d_count, unsigned int maxCount) {
    return min(*d_count, maxCount);
}

// ─────────────────── AABB–frustum test ───────────────────

__device__ inline bool aabbInsideFrustum(glm::vec3 bmin, glm::vec3 bmax) {
    for (int i = 0; i < 6; i++) {
        glm::vec3 n(oocCst.frustumPlanes[i]);
        float d = oocCst.frustumPlanes[i].w;
        glm::vec3 p;
        p.x = (n.x >= 0.0f) ? bmax.x : bmin.x;
        p.y = (n.y >= 0.0f) ? bmax.y : bmin.y;
        p.z = (n.z >= 0.0f) ? bmax.z : bmin.z;
        if (glm::dot(n, p) - d < 0.0f) return false;
    }
    return true;
}

// ═════════════════════════════════════════════════════════
// Kernel 1: Octree frustum culling — BFS by levels
// ═════════════════════════════════════════════════════════

__global__ void octreeFrustumCullLevelKernel(
    const OocOctreeNode* __restrict__ octree,
    const unsigned int*  __restrict__ blockIndexBuffer,
    const unsigned int*  __restrict__ inQueue,
    unsigned int                      inCount,
    unsigned int*        __restrict__ outQueue,
    unsigned int*        __restrict__ outCount,
    unsigned int*        __restrict__ visibleBlockIds,
    unsigned int*        __restrict__ visibleBlockCount,
    int                               maxVisibleBlocks)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inCount) return;

    unsigned int nodeIdx = inQueue[idx];
    OocOctreeNode node   = octree[nodeIdx];

    if (!aabbInsideFrustum(node.aabbMin, node.aabbMax)) return;

    if (node.childBaseIndex < 0)
    {
        for (int i = node.blockRangeStart; i < node.blockRangeEnd; i++)
        {
            unsigned int bid = blockIndexBuffer[i];
            unsigned int out = atomicAdd(visibleBlockCount, 1u);
            if (out < static_cast<unsigned int>(maxVisibleBlocks))
                visibleBlockIds[out] = bid;
        }
    } else
    {
        int childBase = node.childBaseIndex;
        int childIdx  = 0;
        for (int oct = 0; oct < 8; oct++)
        {
            if (node.childMask & (1u << oct))
            {
                unsigned int out = atomicAdd(outCount, 1u);
                outQueue[out] = static_cast<unsigned int>(childBase + childIdx);
                childIdx++;
            }
        }
    }
}

extern "C" void launchOctreeFrustumCullLevel(
    const OocOctreeNode* d_octree,
    const unsigned int*  d_blockIndexBuffer,
    const unsigned int*  d_inQueue,
    unsigned int         inCount,
    unsigned int*        d_outQueue,
    unsigned int*        d_outCount,
    unsigned int*        d_visibleBlockIds,
    unsigned int*        d_visibleBlockCount,
    int                  maxVisibleBlocks,
    cudaStream_t         stream)
{
    if (inCount == 0) return;
    dim3 block(256);
    dim3 grid((inCount + block.x - 1) / block.x);
    octreeFrustumCullLevelKernel<<<grid, block, 0, stream>>>(
        d_octree, d_blockIndexBuffer, d_inQueue, inCount, d_outQueue, d_outCount,
        d_visibleBlockIds, d_visibleBlockCount, maxVisibleBlocks);
}

// ═════════════════════════════════════════════════════════
// Phase 2: Indirect BFS variant — reads inCount from device
// memory, eliminating the per-level CPU sync.
// ═════════════════════════════════════════════════════════

__global__ void octreeFrustumCullLevelIndirectKernel(
    const OocOctreeNode* __restrict__ octree,
    const unsigned int*  __restrict__ blockIndexBuffer,
    const unsigned int*  __restrict__ inQueue,
    const unsigned int*  __restrict__ d_inCount,
    unsigned int*        __restrict__ outQueue,
    unsigned int*        __restrict__ outCount,
    unsigned int*        __restrict__ visibleBlockIds,
    unsigned int*        __restrict__ visibleBlockCount,
    int                               maxVisibleBlocks)
{
    // Read inCount from device memory into shared memory (one read per block)
    __shared__ unsigned int s_inCount;
    if (threadIdx.x == 0) s_inCount = *d_inCount;
    __syncthreads();

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= s_inCount) return;

    unsigned int nodeIdx = inQueue[idx];
    OocOctreeNode node   = octree[nodeIdx];

    if (!aabbInsideFrustum(node.aabbMin, node.aabbMax)) return;

    if (node.childBaseIndex < 0)
    {
        for (int i = node.blockRangeStart; i < node.blockRangeEnd; i++)
        {
            unsigned int bid = blockIndexBuffer[i];
            unsigned int out = atomicAdd(visibleBlockCount, 1u);
            if (out < static_cast<unsigned int>(maxVisibleBlocks))
                visibleBlockIds[out] = bid;
        }
    } else
    {
        int childBase = node.childBaseIndex;
        int childIdx  = 0;
        for (int oct = 0; oct < 8; oct++)
        {
            if (node.childMask & (1u << oct))
            {
                unsigned int out = atomicAdd(outCount, 1u);
                outQueue[out] = static_cast<unsigned int>(childBase + childIdx);
                childIdx++;
            }
        }
    }
}

extern "C" void launchOctreeFrustumCullLevelIndirect(
    const OocOctreeNode* d_octree,
    const unsigned int*  d_blockIndexBuffer,
    const unsigned int*  d_inQueue,
    const unsigned int*  d_inCount,
    unsigned int*        d_outQueue,
    unsigned int*        d_outCount,
    unsigned int*        d_visibleBlockIds,
    unsigned int*        d_visibleBlockCount,
    int                  maxVisibleBlocks,
    int                  maxQueueSize,
    cudaStream_t         stream)
{
    if (maxQueueSize <= 0) return;
    dim3 block(256);
    dim3 grid((static_cast<unsigned int>(maxQueueSize) + block.x - 1) / block.x);
    octreeFrustumCullLevelIndirectKernel<<<grid, block, 0, stream>>>(
        d_octree, d_blockIndexBuffer, d_inQueue, d_inCount, d_outQueue, d_outCount,
        d_visibleBlockIds, d_visibleBlockCount, maxVisibleBlocks);
}

// ═════════════════════════════════════════════════════════
// Phase 3: LOD-aware BFS variant — renders LOD atoms for distant
// internal nodes instead of descending into children.
// ═════════════════════════════════════════════════════════

__device__ inline float computeNodeAreaFraction(glm::vec3 bmin, glm::vec3 bmax) {
    float sw = static_cast<float>(oocCst.screenWidth);
    float sh = static_cast<float>(oocCst.screenHeight);
    glm::vec2 smin(INFINITY), smax(-INFINITY);

    // The corners are not clamped to the screen: a near node with only an edge in view would pass for a
    // far one, and its proxies are huge on screen.
    for (int i = 0; i < 8; i++) {
        glm::vec3 corner;
        corner.x = (i & 1) ? bmax.x : bmin.x;
        corner.y = (i & 2) ? bmax.y : bmin.y;
        corner.z = (i & 4) ? bmax.z : bmin.z;
        glm::vec4 clip = oocCst.viewProj * glm::vec4(corner, 1.0f);
        // A node that reaches the camera plane is near, whatever the rest of it covers.
        if (clip.w <= 0.1f) return 1.0f;
        float iw = 1.0f / clip.w;
        float sx = (clip.x * iw * 0.5f + 0.5f) * sw;
        float sy = (clip.y * iw * 0.5f + 0.5f) * sh;
        smin.x = fminf(smin.x, sx); smin.y = fminf(smin.y, sy);
        smax.x = fmaxf(smax.x, sx); smax.y = fmaxf(smax.y, sy);
    }

    float area = fmaxf(0.0f, smax.x - smin.x) * fmaxf(0.0f, smax.y - smin.y);
    return area / (sw * sh);
}

__global__ void octreeFrustumCullLevelLodKernel(
    const OocOctreeNode* __restrict__ octree,
    const unsigned int*  __restrict__ blockIndexBuffer,
    const unsigned int*  __restrict__ inQueue,
    const unsigned int*  __restrict__ d_inCount,
    unsigned int*        __restrict__ outQueue,
    unsigned int*        __restrict__ outCount,
    unsigned int*        __restrict__ visibleBlockIds,
    unsigned int*        __restrict__ visibleBlockCount,
    int                               maxVisibleBlocks,
    unsigned int*        __restrict__ lodNodes,
    unsigned int*        __restrict__ lodNodeCount,
    unsigned int*        __restrict__ lodActiveCount)
{
    __shared__ unsigned int s_inCount;
    if (threadIdx.x == 0) s_inCount = *d_inCount;
    __syncthreads();

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= s_inCount) return;

    unsigned int nodeIdx = inQueue[idx];
    OocOctreeNode node   = octree[nodeIdx];

    if (!aabbInsideFrustum(node.aabbMin, node.aabbMax)) return;

    if (node.childBaseIndex < 0) {
        // Leaf: output block IDs as usual
        for (int i = node.blockRangeStart; i < node.blockRangeEnd; i++) {
            unsigned int bid = blockIndexBuffer[i];
            unsigned int out = atomicAdd(visibleBlockCount, 1u);
            if (out < static_cast<unsigned int>(maxVisibleBlocks))
                visibleBlockIds[out] = bid;
        }
    } else {
        // Internal node: check if LOD is appropriate
        bool useLod = false;
        if (node.lodOffset >= 0 && node.lodCount > 0 && oocCst.lodAreaThreshold > 0.0f) {
            float areaFrac = computeNodeAreaFraction(node.aabbMin, node.aabbMax);
            useLod = (areaFrac < oocCst.lodAreaThreshold);
        }

        if (useLod) {
            // Draw the proxies of the node instead of descending. The list has room for every internal node.
            atomicAdd(lodActiveCount, static_cast<unsigned int>(node.lodCount));
            lodNodes[atomicAdd(lodNodeCount, 1u)] = nodeIdx;
        } else {
            // Descend to children
            int childBase = node.childBaseIndex;
            int childIdx  = 0;
            for (int oct = 0; oct < 8; oct++) {
                if (node.childMask & (1u << oct)) {
                    unsigned int out = atomicAdd(outCount, 1u);
                    outQueue[out] = static_cast<unsigned int>(childBase + childIdx);
                    childIdx++;
                }
            }
        }
    }
}

extern "C" void launchOctreeFrustumCullLevelLod(
    const OocOctreeNode* d_octree,
    const unsigned int*  d_blockIndexBuffer,
    const unsigned int*  d_inQueue,
    const unsigned int*  d_inCount,
    unsigned int*        d_outQueue,
    unsigned int*        d_outCount,
    unsigned int*        d_visibleBlockIds,
    unsigned int*        d_visibleBlockCount,
    int                  maxVisibleBlocks,
    int                  maxQueueSize,
    unsigned int*        d_lodNodes,
    unsigned int*        d_lodNodeCount,
    unsigned int*        d_lodActiveCount,
    cudaStream_t         stream)
{
    if (maxQueueSize <= 0) return;
    dim3 block(256);
    dim3 grid((static_cast<unsigned int>(maxQueueSize) + block.x - 1) / block.x);
    octreeFrustumCullLevelLodKernel<<<grid, block, 0, stream>>>(
        d_octree, d_blockIndexBuffer, d_inQueue, d_inCount, d_outQueue, d_outCount,
        d_visibleBlockIds, d_visibleBlockCount, maxVisibleBlocks,
        d_lodNodes, d_lodNodeCount, d_lodActiveCount);
}

// ═════════════════════════════════════════════════════════
// Kernel 2: Compute block depth, projected AABB rect, real density,
//           and min view depth for HiZ
// ═════════════════════════════════════════════════════════

__device__ inline glm::vec3 aabbCorner(glm::vec3 bmin, glm::vec3 bmax, int i) {
    return {
        (i & 1) ? bmax.x : bmin.x,
        (i & 2) ? bmax.y : bmin.y,
        (i & 4) ? bmax.z : bmin.z
    };
}

/**
 * Screen rectangle of a box in pixels, clamped to the screen, and its closest view depth: 0 when the box
 * reaches the camera plane, which has no usable depth range and is never culled by HiZ.
 */
__device__ inline float projectBox(glm::vec3 bmin, glm::vec3 bmax, glm::vec2& smin, glm::vec2& smax)
{
    const float sw = static_cast<float>(oocCst.screenWidth);
    const float sh = static_cast<float>(oocCst.screenHeight);
    smin = glm::vec2(sw, sh);
    smax = glm::vec2(0.0f, 0.0f);

    // For a perspective projection clip.w is the view depth, and it is linear, so the minimum is at a corner.
    float minView = INFINITY;
    int validCorners = 0;

    for (int i = 0; i < 8; i++)
    {
        glm::vec3 corner = aabbCorner(bmin, bmax, i);
        glm::vec4 clip = oocCst.viewProj * glm::vec4(corner, 1.0f);
        if (clip.w > 0.1f)
        {
            float iw = 1.0f / clip.w;
            float sx = fminf(fmaxf((clip.x * iw * 0.5f + 0.5f) * sw, 0.0f), sw);
            float sy = fminf(fmaxf((clip.y * iw * 0.5f + 0.5f) * sh, 0.0f), sh);
            smin.x = fminf(smin.x, sx);
            smin.y = fminf(smin.y, sy);
            smax.x = fmaxf(smax.x, sx);
            smax.y = fmaxf(smax.y, sy);

            minView = fminf(minView, clip.w);
            validCorners++;
        }
    }
    return validCorners == 8 ? minView : 0.0f;
}

__global__ void computeBlockDepthAreaKernel(
    const OocBlockMetadata* __restrict__ blockMeta,
    const unsigned int*     __restrict__ visibleBlockIds,
    const unsigned int*     __restrict__ d_visibleCount,
    unsigned int                         maxCount,
    OocBlockDepthInfo*      __restrict__ depthInfo)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= deviceCount(d_visibleCount, maxCount)) return;

    unsigned int bid = visibleBlockIds[idx];
    OocBlockMetadata bm = blockMeta[bid];

    float depth = glm::length(bm.center - oocCst.cameraPos);

    float sw = static_cast<float>(oocCst.screenWidth);
    float sh = static_cast<float>(oocCst.screenHeight);
    glm::vec2 smin, smax;
    const float minView = projectBox(bm.aabbMin, bm.aabbMax, smin, smax);

    float aabbArea = fmaxf(0.0f, smax.x - smin.x) * fmaxf(0.0f, smax.y - smin.y);
    aabbArea = fminf(aabbArea, sw * sh);

    float fovFactor = sh / (2.0f * tanf(oocCst.fov * 0.5f * 3.14159265f / 180.0f));
    float avgRadius = 0.5f;
    float rProj = (avgRadius / fmaxf(depth, 0.01f)) * fovFactor;
    float singleAtomArea = 3.14159265f * rProj * rProj;
    float realCoverage = static_cast<float>(bm.atomCount) * singleAtomArea;
    float projectedArea = fminf(realCoverage, aabbArea);

    OocBlockDepthInfo info;
    info.blockId       = bid;
    info.depth         = depth;
    info.projectedArea = projectedArea;
    info.screenMinX    = smin.x;
    info.screenMinY    = smin.y;
    info.screenMaxX    = smax.x;
    info.screenMaxY    = smax.y;
    info.atomCount     = bm.atomCount;
    info.minViewDepth  = minView;
    depthInfo[idx]     = info;
}

extern "C" void launchComputeBlockDepthArea(
    const OocBlockMetadata* d_blockMeta,
    const unsigned int*     d_visibleBlockIds,
    const unsigned int*     d_visibleCount,
    unsigned int            maxCount,
    unsigned int            bound,
    OocBlockDepthInfo*      d_depthInfo,
    cudaStream_t            stream)
{
    if (bound == 0) return;
    dim3 block(256);
    dim3 grid((bound + block.x - 1) / block.x);
    computeBlockDepthAreaKernel<<<grid, block, 0, stream>>>(
        d_blockMeta, d_visibleBlockIds, d_visibleCount, maxCount, d_depthInfo);
}

// ═════════════════════════════════════════════════════════
// Front-to-back ordering of the visible blocks
// ═════════════════════════════════════════════════════════
//
// The block IDs are sorted by distance before computeBlockDepthArea runs, so
// its output is already front to back. cub::DeviceRadixSort with preallocated
// scratch is fully asynchronous (no allocation, no host synchronization).

__global__ void computeBlockDepthKeysKernel(
    const OocBlockMetadata* __restrict__ blockMeta,
    const unsigned int*     __restrict__ visibleBlockIds,
    const unsigned int*     __restrict__ d_visibleCount,
    unsigned int                         maxCount,
    unsigned int                         bound,
    float*                  __restrict__ depthKeys)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bound) return;

    // Past the count (only when the sort is sized for more blocks than there are, as in a
    // graph) the keys are infinite: they go to the end and nothing reads what they carry.
    depthKeys[idx] = idx < deviceCount(d_visibleCount, maxCount)
        ? glm::length(blockMeta[visibleBlockIds[idx]].center - oocCst.cameraPos) : INFINITY;
}

extern "C" size_t oocDepthSortTempBytes(unsigned int maxBlocks)
{
    size_t bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        static_cast<void*>(nullptr), bytes,
        static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
        static_cast<const unsigned int*>(nullptr), static_cast<unsigned int*>(nullptr),
        static_cast<int>(maxBlocks));
    return bytes;
}

extern "C" cudaError_t launchSortBlocksByDepth(
    const OocBlockMetadata* d_blockMeta,
    const unsigned int*     d_visibleBlockIds,
    const unsigned int*     d_visibleCount,
    unsigned int            maxCount,
    unsigned int            bound,
    float*                  d_depthKeys,
    float*                  d_sortedKeys,
    unsigned int*           d_sortedBlockIds,
    void*                   d_temp,
    size_t                  tempBytes,
    cudaStream_t            stream)
{
    if (bound == 0) return cudaSuccess;
    dim3 block(256);
    dim3 grid((bound + block.x - 1) / block.x);
    computeBlockDepthKeysKernel<<<grid, block, 0, stream>>>(
        d_blockMeta, d_visibleBlockIds, d_visibleCount, maxCount, bound, d_depthKeys);

    return cub::DeviceRadixSort::SortPairs(
        d_temp, tempBytes,
        static_cast<const float*>(d_depthKeys), d_sortedKeys,
        d_visibleBlockIds, d_sortedBlockIds,
        static_cast<int>(bound), 0, static_cast<int>(sizeof(float) * 8), stream);
}

// ═════════════════════════════════════════════════════════
// Kernel 3a: Probabilistic occlusion with real density
// ═════════════════════════════════════════════════════════

/* --- OLD VERSION (AABB-based Dc, no overlap check) ---
 * __global__ void probabilisticOcclusionKernel_OLD(...)
 * {
 *     float v = 1.0f;
 *     for (unsigned int c = 0; c < count; c++) {
 *         float Dc = sorted[c].projectedArea / totalArea;
 *         Dc = fminf(fmaxf(Dc, 0.0f), 1.0f);
 *         v *= (1.0f - Dc);
 *         if (v > oocCst.visibilityThreshold) {
 *             atomicAdd(filteredCount, 1u); ...
 *         }
 *     }
 * }
 * --- END OLD VERSION --- */

__global__ void probabilisticOcclusionKernel(
    const OocBlockDepthInfo* __restrict__ sorted,
    const unsigned int*      __restrict__ d_count,
    unsigned int                          maxCount,
    unsigned int*            __restrict__ filteredBlockIds,
    unsigned int*            __restrict__ filteredCount)
{
    const unsigned int count = deviceCount(d_count, maxCount);
    float totalArea = static_cast<float>(oocCst.screenWidth) *
                      static_cast<float>(oocCst.screenHeight);
    float v = 1.0f;

    for (unsigned int c = 0; c < count; c++)
    {
        unsigned int out = atomicAdd(filteredCount, 1u);
        filteredBlockIds[out] = sorted[c].blockId;

        float Dc = sorted[c].projectedArea / totalArea;
        Dc = fminf(fmaxf(Dc, 0.0f), 1.0f);
        v *= (1.0f - Dc);

        if (v <= oocCst.visibilityThreshold) break;
    }
}

extern "C" void launchProbabilisticOcclusion(
    const OocBlockDepthInfo* d_sorted,
    const unsigned int*      d_count,
    unsigned int             maxCount,
    unsigned int             bound,
    unsigned int*            d_filteredBlockIds,
    unsigned int*            d_filteredCount,
    cudaStream_t             stream)
{
    if (bound == 0) return;
    probabilisticOcclusionKernel<<<1, 1, 0, stream>>>(
        d_sorted, d_count, maxCount, d_filteredBlockIds, d_filteredCount);
}

// ═════════════════════════════════════════════════════════
// Kernel 3b: Probabilistic occlusion WITH overlap check
// ═════════════════════════════════════════════════════════

__device__ inline bool rectsOverlap(float ax0, float ay0, float ax1, float ay1,
                                     float bx0, float by0, float bx1, float by1) {
    return !(ax1 <= bx0 || bx1 <= ax0 || ay1 <= by0 || by1 <= ay0);
}

__global__ void probabilisticOcclusionOverlapKernel(
    const OocBlockDepthInfo* __restrict__ sorted,
    const unsigned int*      __restrict__ d_count,
    unsigned int                          maxCount,
    unsigned int*            __restrict__ filteredBlockIds,
    unsigned int*            __restrict__ filteredCount)
{
    const unsigned int count = deviceCount(d_count, maxCount);
    float totalArea = static_cast<float>(oocCst.screenWidth) *
                      static_cast<float>(oocCst.screenHeight);

    for (unsigned int i = 0; i < count; i++)
    {
        float v = 1.0f;
        for (unsigned int j = 0; j < i; j++)
        {
            if (!rectsOverlap(sorted[i].screenMinX, sorted[i].screenMinY,
                              sorted[i].screenMaxX, sorted[i].screenMaxY,
                              sorted[j].screenMinX, sorted[j].screenMinY,
                              sorted[j].screenMaxX, sorted[j].screenMaxY))
                continue;

            float Dc = sorted[j].projectedArea / totalArea;
            Dc = fminf(fmaxf(Dc, 0.0f), 1.0f);
            v *= (1.0f - Dc);
        }

        if (v > oocCst.visibilityThreshold)
        {
            unsigned int out = atomicAdd(filteredCount, 1u);
            filteredBlockIds[out] = sorted[i].blockId;
        }
    }
}

extern "C" void launchProbabilisticOcclusionOverlap(
    const OocBlockDepthInfo* d_sorted,
    const unsigned int*      d_count,
    unsigned int             maxCount,
    unsigned int             bound,
    unsigned int*            d_filteredBlockIds,
    unsigned int*            d_filteredCount,
    cudaStream_t             stream)
{
    if (bound == 0) return;
    probabilisticOcclusionOverlapKernel<<<1, 1, 0, stream>>>(
        d_sorted, d_count, maxCount, d_filteredBlockIds, d_filteredCount);
}

// ═════════════════════════════════════════════════════════
// Kernel 3c: HiZ occlusion culling (per-block, parallelizable)
// ═════════════════════════════════════════════════════════
//
// The HiZ is the previous frame's depth, reduced to one texel per 16x16 pixels (with
// downsample_level 4) that keeps the FARTHEST depth of its pixels. A block is hidden when its
// closest view depth is behind every texel its screen rectangle touches.
//
// Every texel has to be looked at. Sampling only the corners and the center, as this
// pass did before, misses holes between the samples and removed visible atoms.
//
// Conservative cases, which always pass: an empty pixel makes its texel +infinity, a block that
// reaches the camera plane has minViewDepth 0, and a block wider than half the screen is not tested.

// The depth of a block corner and a rasterized depth differ by rounding only;
// 1e-3 relative keeps the test conservative at silhouettes.
static constexpr float HIZ_DEPTH_SLACK = 1.001f;

/** True when every HiZ texel under the rectangle of the block is nearer than the block. */
__device__ inline bool hiddenByHiz(const OocBlockDepthInfo& blk, cudaTextureObject_t hizTexture,
                                   int hizWidth, int hizHeight)
{
    if (blk.screenMinX >= blk.screenMaxX || blk.screenMinY >= blk.screenMaxY || blk.minViewDepth <= 0.0f)
        return false;
    const float screenW = static_cast<float>(oocCst.screenWidth);
    const float screenH = static_cast<float>(oocCst.screenHeight);
    if (fmaxf((blk.screenMaxX - blk.screenMinX) / screenW, (blk.screenMaxY - blk.screenMinY) / screenH) > 0.5f)
        return false;

    // Pixels per texel, as hizDownsampleKernel lays them out. One pixel of margin: the raster
    // widens sub-pixel atoms, which may then stick out of the box of their block.
    const int scaleX = (oocCst.screenWidth + hizWidth - 1) / hizWidth;
    const int scaleY = (oocCst.screenHeight + hizHeight - 1) / hizHeight;
    const int x0 = max(0, static_cast<int>(blk.screenMinX - 1.0f)) / scaleX;
    const int y0 = max(0, static_cast<int>(blk.screenMinY - 1.0f)) / scaleY;
    const int x1 = min(hizWidth - 1, static_cast<int>(blk.screenMaxX + 1.0f) / scaleX);
    const int y1 = min(hizHeight - 1, static_cast<int>(blk.screenMaxY + 1.0f) / scaleY);
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x)
            if (blk.minViewDepth <= tex2D<float>(hizTexture, x + 0.5f, y + 0.5f) * HIZ_DEPTH_SLACK)
                return false;
    return true;
}

__global__ void hizOcclusionCullKernel(
    const OocBlockDepthInfo* __restrict__ depthInfo,
    const unsigned int*      __restrict__ d_count,
    unsigned int                          maxCount,
    cudaTextureObject_t                   hizTexture,
    int                                   hizWidth,
    int                                   hizHeight,
    unsigned int*            __restrict__ filteredBlockIds,
    unsigned int*            __restrict__ filteredCount,
    unsigned int*            __restrict__ rejected,
    unsigned int*            __restrict__ rejectedCount)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= deviceCount(d_count, maxCount)) return;

    OocBlockDepthInfo blk = depthInfo[idx];
    if (hiddenByHiz(blk, hizTexture, hizWidth, hizHeight)) {
        if (rejected) rejected[atomicAdd(rejectedCount, 1u)] = idx;
        return;
    }
    filteredBlockIds[atomicAdd(filteredCount, 1u)] = blk.blockId;
}

/** Second phase: the rejected blocks again, against the depth this frame has drawn so far. */
__global__ void hizRetestKernel(
    const OocBlockDepthInfo* __restrict__ depthInfo,
    const unsigned int*      __restrict__ rejected,
    const unsigned int*      __restrict__ rejectedCount,
    cudaTextureObject_t                   hizTexture,
    int                                   hizWidth,
    int                                   hizHeight,
    unsigned int*            __restrict__ filteredBlockIds,
    unsigned int*            __restrict__ filteredCount)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *rejectedCount) return;

    const OocBlockDepthInfo blk = depthInfo[rejected[idx]];
    if (!hiddenByHiz(blk, hizTexture, hizWidth, hizHeight))
        filteredBlockIds[atomicAdd(filteredCount, 1u)] = blk.blockId;
}

extern "C" void launchHizRetest(
    const OocBlockDepthInfo* d_depthInfo, const unsigned int* d_rejected, const unsigned int* d_rejectedCount,
    unsigned int bound, cudaTextureObject_t hizTexture, int hizWidth, int hizHeight,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream)
{
    if (bound == 0) return;
    hizRetestKernel<<<(bound + 255) / 256, 256, 0, stream>>>(
        d_depthInfo, d_rejected, d_rejectedCount, hizTexture, hizWidth, hizHeight,
        d_filteredBlockIds, d_filteredCount);
}

/**
 * The HiZ test for the nodes drawn with their proxies: the ones it does not hide go to @p drawn and the
 * others to @p rejected (null in the second phase, which reads the rejected ones of the first).
 */
__global__ void lodNodesHizKernel(
    const OocOctreeNode* __restrict__ octree,
    const unsigned int*  __restrict__ nodes,
    const unsigned int*  __restrict__ d_count,
    cudaTextureObject_t               hizTexture,
    int                               hizWidth,
    int                               hizHeight,
    unsigned int*        __restrict__ drawn,
    unsigned int*        __restrict__ drawnCount,
    unsigned int*        __restrict__ rejected,
    unsigned int*        __restrict__ rejectedCount)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *d_count) return;

    const unsigned int id = nodes[idx];
    const OocOctreeNode& node = octree[id];
    glm::vec2 smin, smax;
    OocBlockDepthInfo box;
    box.minViewDepth = projectBox(node.aabbMin - node.lodRadius, node.aabbMax + node.lodRadius, smin, smax);
    box.screenMinX = smin.x;
    box.screenMinY = smin.y;
    box.screenMaxX = smax.x;
    box.screenMaxY = smax.y;
    if (!hiddenByHiz(box, hizTexture, hizWidth, hizHeight)) drawn[atomicAdd(drawnCount, 1u)] = id;
    else if (rejected) rejected[atomicAdd(rejectedCount, 1u)] = id;
}

extern "C" void launchLodNodesHiz(
    const OocOctreeNode* d_octree, const unsigned int* d_nodes, const unsigned int* d_count, unsigned int bound,
    cudaTextureObject_t hizTexture, int hizWidth, int hizHeight, unsigned int* d_drawn, unsigned int* d_drawnCount,
    unsigned int* d_rejected, unsigned int* d_rejectedCount, cudaStream_t stream)
{
    if (bound == 0) return;
    lodNodesHizKernel<<<(bound + 255) / 256, 256, 0, stream>>>(
        d_octree, d_nodes, d_count, hizTexture, hizWidth, hizHeight, d_drawn, d_drawnCount, d_rejected, d_rejectedCount);
}

extern "C" void launchHizOcclusionCull(
    const OocBlockDepthInfo* d_depthInfo,
    const unsigned int*      d_count,
    unsigned int             maxCount,
    unsigned int             bound,
    cudaTextureObject_t      hizTexture,
    int                      hizWidth,
    int                      hizHeight,
    unsigned int*            d_filteredBlockIds,
    unsigned int*            d_filteredCount,
    unsigned int*            d_rejected,
    unsigned int*            d_rejectedCount,
    cudaStream_t             stream)
{
    if (bound == 0) return;
    dim3 block(256);
    dim3 grid((bound + block.x - 1) / block.x);
    hizOcclusionCullKernel<<<grid, block, 0, stream>>>(
        d_depthInfo, d_count, maxCount, hizTexture, hizWidth, hizHeight,
        d_filteredBlockIds, d_filteredCount, d_rejected, d_rejectedCount);
}

// ═════════════════════════════════════════════════════════
// Kernel 3e: HiZ + Probabilistic combined occlusion culling
// ═════════════════════════════════════════════════════════
//
// Two-pass approach:
//   Pass 1 (parallel): HiZ test per-block → survivors written to
//          an intermediate buffer (d_hizPassIds) with their original
//          depth-sorted index preserved for stable ordering.
//   Pass 2 (single-thread): Iterate survivors front-to-back,
//          accumulating visibility via vc = (1 − Dc) * v_{c−1}
//          (Sharma et al. 2004, Eq. 2).  Blocks pass while v > threshold.

__global__ void hizProbabilisticPass1Kernel(
    const OocBlockDepthInfo* __restrict__ depthInfo,
    const unsigned int*      __restrict__ d_count,
    unsigned int                          maxCount,
    cudaTextureObject_t                   hizTexture,
    int                                   hizWidth,
    int                                   hizHeight,
    unsigned int*            __restrict__ hizPassFlags)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= deviceCount(d_count, maxCount)) return;

    OocBlockDepthInfo blk = depthInfo[idx];

    // One flag per depth-sorted index keeps the front-to-back order for pass 2
    // without compacting, sorting or reading a survivor count back.
    hizPassFlags[idx] = hiddenByHiz(blk, hizTexture, hizWidth, hizHeight) ? 0u : 1u;
}

static constexpr int PROB_TILE_GRID = 16;
static constexpr int PROB_NUM_TILES = PROB_TILE_GRID * PROB_TILE_GRID;

__global__ void hizProbabilisticPass2TiledKernel(
    const OocBlockDepthInfo* __restrict__ depthInfo,
    const unsigned int*      __restrict__ hizPassFlags,
    const unsigned int*      __restrict__ d_count,
    unsigned int                          maxCount,
    unsigned int*            __restrict__ filteredBlockIds,
    unsigned int*            __restrict__ filteredCount)
{
    const unsigned int count = deviceCount(d_count, maxCount);
    int tid   = threadIdx.x;
    int tileX = tid % PROB_TILE_GRID;
    int tileY = tid / PROB_TILE_GRID;

    float screenW = static_cast<float>(oocCst.screenWidth);
    float screenH = static_cast<float>(oocCst.screenHeight);
    float tileW   = screenW / static_cast<float>(PROB_TILE_GRID);
    float tileH   = screenH / static_cast<float>(PROB_TILE_GRID);
    float invTileArea = 1.0f / (tileW * tileH);

    float myMinX = static_cast<float>(tileX) * tileW;
    float myMinY = static_cast<float>(tileY) * tileH;
    float myMaxX = myMinX + tileW;
    float myMaxY = myMinY + tileH;

    float v = 1.0f;

    float capExponent = -logf(fmaxf(oocCst.visibilityThreshold, 1e-6f))
                        / (2.0f * cbrtf(fmaxf(static_cast<float>(oocCst.atomsPerBlock), 1.0f)));

    __shared__ int s_visible;

    for (unsigned int c = 0; c < count; c++)
    {
        if (!hizPassFlags[c]) continue;
        OocBlockDepthInfo blk = depthInfo[c];

        float blockW = blk.screenMaxX - blk.screenMinX;
        float blockH = blk.screenMaxY - blk.screenMinY;
        bool degenerate = (blockW <= 0.0f || blockH <= 0.0f);

        bool overlaps = !degenerate &&
                        (blk.screenMaxX > myMinX && blk.screenMinX < myMaxX &&
                         blk.screenMaxY > myMinY && blk.screenMinY < myMaxY);

        bool iPass = degenerate || (overlaps && v > oocCst.visibilityThreshold);

        if (tid == 0) s_visible = 0;
        __syncthreads();

        if (iPass) atomicMax(&s_visible, 1);
        __syncthreads();

        if (s_visible && tid == 0)
        {
            unsigned int out = atomicAdd(filteredCount, 1u);
            filteredBlockIds[out] = blk.blockId;
        }

        if (overlaps)
        {
            float ox = fminf(blk.screenMaxX, myMaxX) - fmaxf(blk.screenMinX, myMinX);
            float oy = fminf(blk.screenMaxY, myMaxY) - fmaxf(blk.screenMinY, myMinY);
            float fraction = (ox * oy) / (blockW * blockH);
            float Dc_raw = blk.projectedArea * fraction * invTileArea;
            v *= expf(-fminf(Dc_raw, capExponent));
        }
    }
}

extern "C" void launchHizProbabilisticOcclusion(
    const OocBlockDepthInfo* d_depthInfo,
    const unsigned int*      d_count,
    unsigned int             maxCount,
    unsigned int             bound,
    cudaTextureObject_t      hizTexture,
    int                      hizWidth,
    int                      hizHeight,
    unsigned int*            d_hizPassFlags,
    unsigned int*            d_filteredBlockIds,
    unsigned int*            d_filteredCount,
    cudaStream_t             stream)
{
    if (bound == 0) return;

    dim3 block(256);
    dim3 grid((bound + block.x - 1) / block.x);
    hizProbabilisticPass1Kernel<<<grid, block, 0, stream>>>(
        d_depthInfo, d_count, maxCount, hizTexture, hizWidth, hizHeight, d_hizPassFlags);

    hizProbabilisticPass2TiledKernel<<<1, PROB_NUM_TILES, 0, stream>>>(
        d_depthInfo, d_hizPassFlags, d_count, maxCount,
        d_filteredBlockIds, d_filteredCount);
}

// ═════════════════════════════════════════════════════════
// Kernel 3d: No occlusion (pass-through)
// ═════════════════════════════════════════════════════════

__global__ void noOcclusionPassthroughKernel(
    const OocBlockDepthInfo* __restrict__ depthInfo,
    const unsigned int*      __restrict__ d_count,
    unsigned int                          maxCount,
    unsigned int*            __restrict__ filteredBlockIds,
    unsigned int*            __restrict__ filteredCount)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= deviceCount(d_count, maxCount)) return;

    unsigned int out = atomicAdd(filteredCount, 1u);
    filteredBlockIds[out] = depthInfo[idx].blockId;
}

extern "C" void launchNoOcclusionPassthrough(
    const OocBlockDepthInfo* d_depthInfo,
    const unsigned int*      d_count,
    unsigned int             maxCount,
    unsigned int             bound,
    unsigned int*            d_filteredBlockIds,
    unsigned int*            d_filteredCount,
    cudaStream_t             stream)
{
    if (bound == 0) return;
    dim3 block(256);
    dim3 grid((bound + block.x - 1) / block.x);
    noOcclusionPassthroughKernel<<<grid, block, 0, stream>>>(
        d_depthInfo, d_count, maxCount, d_filteredBlockIds, d_filteredCount);
}
