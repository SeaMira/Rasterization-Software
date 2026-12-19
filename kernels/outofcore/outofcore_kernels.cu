/**
 * @file outofcore_kernels.cu
 * @brief GPU kernels for out-of-core octree traversal, occlusion culling
 *        (multiple methods), request generation, and active atom list
 *        construction.
 *
 * Occlusion culling methods (selected at runtime via OocConstants.occlusionMethod):
 *   0 = NONE                  — all visible blocks pass through
 *   1 = PROBABILISTIC         — Atomsviewer with real density Dc
 *   2 = PROBABILISTIC_OVERLAP — same but only accumulates v when blocks overlap
 *   3 = HIZ                   — two-pass style HiZ test against previous frame
 *   4 = HIZ_PROBABILISTIC     — HiZ (parallel) then probabilistic (sequential)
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
    glm::vec2 smin(sw, sh), smax(0.0f, 0.0f);

    for (int i = 0; i < 8; i++) {
        glm::vec3 corner;
        corner.x = (i & 1) ? bmax.x : bmin.x;
        corner.y = (i & 2) ? bmax.y : bmin.y;
        corner.z = (i & 4) ? bmax.z : bmin.z;
        glm::vec4 clip = oocCst.viewProj * glm::vec4(corner, 1.0f);
        // A node that reaches the camera plane is near, whatever the rest of it covers.
        if (clip.w <= 0.1f) return 1.0f;
        float iw = 1.0f / clip.w;
        float sx = fminf(fmaxf((clip.x * iw * 0.5f + 0.5f) * sw, 0.0f), sw);
        float sy = fminf(fmaxf((clip.y * iw * 0.5f + 0.5f) * sh, 0.0f), sh);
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
    const glm::vec4*     __restrict__ lodAtomBuffer,
    const uint32_t*      __restrict__ lodInfoBuffer,
    glm::vec4*           __restrict__ lodActiveAtoms,
    uint32_t*            __restrict__ lodActiveInfo,
    unsigned int*        __restrict__ lodActiveCount,
    int                               maxLodAtoms)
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
            // Render LOD atoms directly instead of descending
            unsigned int base = atomicAdd(lodActiveCount, static_cast<unsigned int>(node.lodCount));
            if (base + node.lodCount <= static_cast<unsigned int>(maxLodAtoms)) {
                for (int i = 0; i < node.lodCount; i++) {
                    lodActiveAtoms[base + i] = lodAtomBuffer[node.lodOffset + i];
                    lodActiveInfo[base + i]  = lodInfoBuffer[node.lodOffset + i];
                }
            }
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
    const glm::vec4*     d_lodAtomBuffer,
    const uint32_t*      d_lodInfoBuffer,
    glm::vec4*           d_lodActiveAtoms,
    uint32_t*            d_lodActiveInfo,
    unsigned int*        d_lodActiveCount,
    int                  maxLodAtoms,
    cudaStream_t         stream)
{
    if (maxQueueSize <= 0) return;
    dim3 block(256);
    dim3 grid((static_cast<unsigned int>(maxQueueSize) + block.x - 1) / block.x);
    octreeFrustumCullLevelLodKernel<<<grid, block, 0, stream>>>(
        d_octree, d_blockIndexBuffer, d_inQueue, d_inCount, d_outQueue, d_outCount,
        d_visibleBlockIds, d_visibleBlockCount, maxVisibleBlocks,
        d_lodAtomBuffer, d_lodInfoBuffer, d_lodActiveAtoms, d_lodActiveInfo,
        d_lodActiveCount, maxLodAtoms);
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
    glm::vec2 smin(sw, sh), smax(0.0f, 0.0f);

    // Closest view depth of the AABB. For a perspective projection clip.w is the
    // view depth, and it is linear, so the minimum is at a corner.
    float minView = INFINITY;
    int validCorners = 0;

    for (int i = 0; i < 8; i++)
    {
        glm::vec3 corner = aabbCorner(bm.aabbMin, bm.aabbMax, i);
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
    // A box that reaches the camera plane has no usable depth range: never culled by HiZ.
    info.minViewDepth  = (validCorners == 8) ? minView : 0.0f;
    info.screenMinU    = smin.x / sw;
    info.screenMinV    = smin.y / sh;
    info.screenMaxU    = smax.x / sw;
    info.screenMaxV    = smax.y / sh;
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
// State-of-the-art two-pass style HiZ test:
//
//   1. For each block, compute the screen-space UV rect and find the
//      correct mip level where the AABB covers ≤ 4 texels.
//      (Since we use a single-level downsample, we pick the level
//       where the AABB spans ~2x2 texels in the HiZ.)
//
//   2. Sample the 4 corners of the AABB's UV rect from the HiZ.
//      The max of these samples is the farthest occluder depth.
//
//   3. Compare: if the block's CLOSEST view depth (minViewDepth)
//      is GREATER than the max sampled HiZ depth, the block is
//      fully behind existing geometry → occluded.
//
// Temporal stability:
//   - The HiZ is built from the PREVIOUS frame's depth buffer.
//   - Texels with no geometry hold +infinity, so a region that has
//     any empty pixel never occludes anything (conservative).
//   - We use a small relative epsilon to avoid z-fighting at boundaries.
//   - Blocks that reach the camera plane (minViewDepth <= 0)
//     always pass (conservative).
//   - Blocks with no valid screen rect always pass.

// The depth of a block corner and a rasterized depth differ by rounding only;
// 1e-3 relative keeps the test conservative at silhouettes.
static constexpr float HIZ_DEPTH_SLACK = 1.001f;

__global__ void hizOcclusionCullKernel(
    const OocBlockDepthInfo* __restrict__ depthInfo,
    const unsigned int*      __restrict__ d_count,
    unsigned int                          maxCount,
    cudaTextureObject_t                   hizTexture,
    int                                   hizWidth,
    int                                   hizHeight,
    unsigned int*            __restrict__ filteredBlockIds,
    unsigned int*            __restrict__ filteredCount)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= deviceCount(d_count, maxCount)) return;

    OocBlockDepthInfo blk = depthInfo[idx];

    // Conservative: always pass blocks with invalid screen rect or
    // blocks that intersect the near plane
    if (blk.screenMinU >= blk.screenMaxU ||
        blk.screenMinV >= blk.screenMaxV ||
        blk.minViewDepth <= 0.0f)
    {
        unsigned int out = atomicAdd(filteredCount, 1u);
        filteredBlockIds[out] = blk.blockId;
        return;
    }

    // Compute the AABB size in HiZ texels
    float texelW = (blk.screenMaxU - blk.screenMinU) * static_cast<float>(hizWidth);
    float texelH = (blk.screenMaxV - blk.screenMinV) * static_cast<float>(hizHeight);
    float maxTexelSpan = fmaxf(texelW, texelH);

    // If the block covers too many texels, it's a large object — don't cull.
    // With a single-level HiZ, we can only efficiently test small-to-medium blocks.
    if (maxTexelSpan > static_cast<float>(hizWidth) * 0.5f)
    {
        unsigned int out = atomicAdd(filteredCount, 1u);
        filteredBlockIds[out] = blk.blockId;
        return;
    }

    // Sample the 4 corners of the AABB's rect in HiZ space.
    // tex2D with point filtering and unnormalized coords.
    float u0 = blk.screenMinU * static_cast<float>(hizWidth);
    float v0 = blk.screenMinV * static_cast<float>(hizHeight);
    float u1 = blk.screenMaxU * static_cast<float>(hizWidth);
    float v1 = blk.screenMaxV * static_cast<float>(hizHeight);

    // Clamp to valid range
    u0 = fmaxf(u0, 0.0f);
    v0 = fmaxf(v0, 0.0f);
    u1 = fminf(u1, static_cast<float>(hizWidth - 1));
    v1 = fminf(v1, static_cast<float>(hizHeight - 1));

    float d00 = tex2D<float>(hizTexture, u0, v0);
    float d10 = tex2D<float>(hizTexture, u1, v0);
    float d01 = tex2D<float>(hizTexture, u0, v1);
    float d11 = tex2D<float>(hizTexture, u1, v1);

    // Also sample center for better coverage
    float uc = (u0 + u1) * 0.5f;
    float vc = (v0 + v1) * 0.5f;
    float dcc = tex2D<float>(hizTexture, uc, vc);

    // Max depth from all samples = farthest occluder in this region
    float hizMaxDepth = fmaxf(fmaxf(fmaxf(d00, d10), fmaxf(d01, d11)), dcc);

    // Compare: block's nearest point vs farthest occluder. An empty texel holds
    // +infinity, which can never be smaller than the block depth: the block passes.
    if (blk.minViewDepth > hizMaxDepth * HIZ_DEPTH_SLACK)
        return;  // Fully occluded

    unsigned int out = atomicAdd(filteredCount, 1u);
    filteredBlockIds[out] = blk.blockId;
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
    cudaStream_t             stream)
{
    if (bound == 0) return;
    dim3 block(256);
    dim3 grid((bound + block.x - 1) / block.x);
    hizOcclusionCullKernel<<<grid, block, 0, stream>>>(
        d_depthInfo, d_count, maxCount, hizTexture, hizWidth, hizHeight,
        d_filteredBlockIds, d_filteredCount);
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

    if (blk.screenMinU >= blk.screenMaxU ||
        blk.screenMinV >= blk.screenMaxV ||
        blk.minViewDepth <= 0.0f)
    {
        hizPassFlags[idx] = 1u;
        return;
    }

    float texelW = (blk.screenMaxU - blk.screenMinU) * static_cast<float>(hizWidth);
    float texelH = (blk.screenMaxV - blk.screenMinV) * static_cast<float>(hizHeight);
    float maxTexelSpan = fmaxf(texelW, texelH);

    if (maxTexelSpan > static_cast<float>(hizWidth) * 0.5f)
    {
        hizPassFlags[idx] = 1u;
        return;
    }

    float u0 = fmaxf(blk.screenMinU * static_cast<float>(hizWidth), 0.0f);
    float v0 = fmaxf(blk.screenMinV * static_cast<float>(hizHeight), 0.0f);
    float u1 = fminf(blk.screenMaxU * static_cast<float>(hizWidth),
                      static_cast<float>(hizWidth - 1));
    float v1 = fminf(blk.screenMaxV * static_cast<float>(hizHeight),
                      static_cast<float>(hizHeight - 1));

    float d00 = tex2D<float>(hizTexture, u0, v0);
    float d10 = tex2D<float>(hizTexture, u1, v0);
    float d01 = tex2D<float>(hizTexture, u0, v1);
    float d11 = tex2D<float>(hizTexture, u1, v1);
    float uc = (u0 + u1) * 0.5f;
    float vc = (v0 + v1) * 0.5f;
    float dcc = tex2D<float>(hizTexture, uc, vc);

    float hizMaxDepth = fmaxf(fmaxf(fmaxf(d00, d10), fmaxf(d01, d11)), dcc);

    // One flag per depth-sorted index keeps the front-to-back order for pass 2
    // without compacting, sorting or reading a survivor count back.
    hizPassFlags[idx] = (blk.minViewDepth > hizMaxDepth * HIZ_DEPTH_SLACK) ? 0u : 1u;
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

// ═════════════════════════════════════════════════════════
// Kernel 4: Compute block requests (missing from pool)
// ═════════════════════════════════════════════════════════

// The number of filtered blocks is read on the device, so the host does not
// have to wait for it: the grid is sized with the upper bound `blockBound`.
// Every block belongs to exactly one octree leaf, so the list holds no
// duplicates and needs no sort/unique pass.
__global__ void computeBlockRequestsKernel(
    const unsigned int* __restrict__ filteredBlockIds,
    const unsigned int* __restrict__ d_filteredCount,
    unsigned int                     blockBound,
    const int32_t*      __restrict__ blockSlotMap,
    unsigned int*       __restrict__ requestBuffer,
    unsigned int*       __restrict__ requestCount,
    int                              maxRequests)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockBound || idx >= *d_filteredCount) return;

    uint32_t bid = filteredBlockIds[idx];
    if (blockSlotMap[bid] < 0)
    {
        unsigned int out = atomicAdd(requestCount, 1u);
        if (out < static_cast<unsigned int>(maxRequests))
            requestBuffer[out] = bid;
    }
}

extern "C" void launchComputeBlockRequests(
    const unsigned int* d_filteredBlockIds,
    const unsigned int* d_filteredCount,
    unsigned int        blockBound,
    const int32_t*      d_blockSlotMap,
    unsigned int*       d_requestBuffer,
    unsigned int*       d_requestCount,
    int                 maxRequests,
    cudaStream_t        stream)
{
    if (blockBound == 0) return;
    dim3 block(256);
    dim3 grid((blockBound + block.x - 1) / block.x);
    computeBlockRequestsKernel<<<grid, block, 0, stream>>>(
        d_filteredBlockIds, d_filteredCount, blockBound, d_blockSlotMap,
        d_requestBuffer, d_requestCount, maxRequests);
}

// ═════════════════════════════════════════════════════════
// Kernel 5: Build active atom list from loaded pool slots
// ═════════════════════════════════════════════════════════

// Entry e of the filtered list owns activeAtoms[e * apb, (e + 1) * apb), so the
// list length (blockBound * apb) is known on the host without reading a count
// back. Unused entries (culled, not resident, short block) get a zero-radius
// atom behind the camera, which the rasteriser rejects on its first test.
// activeInfo carries the original scene index of each atom (OOC_INFO_* words).
__global__ void buildActiveAtomListKernel(
    const glm::vec4*    __restrict__ atomPool,
    const uint32_t*     __restrict__ idPool,
    const int32_t*      __restrict__ blockSlotMap,
    const unsigned int* __restrict__ filteredBlockIds,
    const unsigned int* __restrict__ d_filteredCount,
    const unsigned int* __restrict__ blockAtomCounts,
    glm::vec4*          __restrict__ activeAtoms,
    uint32_t*           __restrict__ activeInfo,
    unsigned int*       __restrict__ activeCount)
{
    const unsigned int entry = blockIdx.x;
    const unsigned int apb   = static_cast<unsigned int>(oocCst.atomsPerBlock);

    __shared__ int          s_slot;
    __shared__ unsigned int s_count;
    if (threadIdx.x == 0) {
        s_slot  = -1;
        s_count = 0;
        if (entry < *d_filteredCount) {
            const uint32_t bid = filteredBlockIds[entry];
            s_slot = blockSlotMap[bid];
            if (s_slot >= 0) {
                s_count = min(blockAtomCounts[bid], apb);
                atomicAdd(activeCount, s_count);
            }
        }
    }
    __syncthreads();

    const glm::vec4 unused(oocCst.cameraPos - oocCst.front, 0.0f);
    const size_t srcBase = static_cast<size_t>(max(s_slot, 0)) * apb;
    const size_t dstBase = static_cast<size_t>(entry) * apb;

    for (unsigned int i = threadIdx.x; i < apb; i += blockDim.x) {
        const bool used = i < s_count;
        activeAtoms[dstBase + i] = used ? atomPool[srcBase + i] : unused;
        activeInfo[dstBase + i]  = used ? idPool[srcBase + i] : 0u;
    }
}

extern "C" void launchBuildActiveAtomList(
    const glm::vec4*    d_atomPool,
    const uint32_t*     d_idPool,
    const int32_t*      d_blockSlotMap,
    const unsigned int* d_filteredBlockIds,
    const unsigned int* d_filteredCount,
    unsigned int        blockBound,
    const unsigned int* d_blockAtomCounts,
    glm::vec4*          d_activeAtoms,
    uint32_t*           d_activeInfo,
    unsigned int*       d_activeCount,
    cudaStream_t        stream)
{
    if (blockBound == 0) return;
    buildActiveAtomListKernel<<<blockBound, 256, 0, stream>>>(
        d_atomPool, d_idPool, d_blockSlotMap, d_filteredBlockIds, d_filteredCount,
        d_blockAtomCounts, d_activeAtoms, d_activeInfo, d_activeCount);
}
