/**
 * @file ooc_kernels.h
 * @brief Launchers of kernels/outofcore, as seen from the host.
 */

#ifndef OOC_KERNELS_H
#define OOC_KERNELS_H

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "outofcore/outofcore_types.h"
#include "outofcore/ooc_raster_constants.h"

// outofcore_kernels.cu

extern "C" void uploadOocConstants(const OocConstants& constants, cudaStream_t stream);

extern "C" void launchOctreeFrustumCullLevelIndirect(
    const OocOctreeNode* d_octree, const unsigned int* d_blockIndexBuffer,
    const unsigned int* d_inQueue, const unsigned int* d_inCount,
    unsigned int* d_outQueue, unsigned int* d_outCount,
    unsigned int* d_visibleBlockIds, unsigned int* d_visibleBlockCount,
    int maxVisibleBlocks, int maxQueueSize, cudaStream_t stream);

extern "C" void launchOctreeFrustumCullLevelLod(
    const OocOctreeNode* d_octree, const unsigned int* d_blockIndexBuffer,
    const unsigned int* d_inQueue, const unsigned int* d_inCount,
    unsigned int* d_outQueue, unsigned int* d_outCount,
    unsigned int* d_visibleBlockIds, unsigned int* d_visibleBlockCount,
    int maxVisibleBlocks, int maxQueueSize,
    unsigned int* d_lodNodes, unsigned int* d_lodNodeCount,
    unsigned int* d_lodActiveCount, cudaStream_t stream);

extern "C" size_t oocDepthSortTempBytes(unsigned int maxBlocks);
// The stages after the BFS read the number of visible blocks (clamped to maxCount) on the
// device; "bound" only sizes the grid (and the sort), so it must be at least that count. The
// stream version passes the count it read back, a graph the size of its bucket.
extern "C" cudaError_t launchSortBlocksByDepth(
    const OocBlockMetadata* d_blockMeta, const unsigned int* d_visibleBlockIds,
    const unsigned int* d_visibleCount, unsigned int maxCount, unsigned int bound,
    float* d_depthKeys, float* d_sortedKeys,
    unsigned int* d_sortedBlockIds, void* d_temp, size_t tempBytes, cudaStream_t stream);

extern "C" void launchComputeBlockDepthArea(
    const OocBlockMetadata* d_blockMeta, const unsigned int* d_visibleBlockIds,
    const unsigned int* d_visibleCount, unsigned int maxCount, unsigned int bound,
    OocBlockDepthInfo* d_depthInfo, cudaStream_t stream);

extern "C" void launchNoOcclusionPassthrough(
    const OocBlockDepthInfo* d_depthInfo,
    const unsigned int* d_count, unsigned int maxCount, unsigned int bound,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

extern "C" void launchProbabilisticOcclusion(
    const OocBlockDepthInfo* d_sorted,
    const unsigned int* d_count, unsigned int maxCount, unsigned int bound,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

extern "C" void launchProbabilisticOcclusionOverlap(
    const OocBlockDepthInfo* d_sorted,
    const unsigned int* d_count, unsigned int maxCount, unsigned int bound,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

/** With @p d_rejected (may be null) the hidden blocks are kept there, as indices into d_depthInfo. */
extern "C" void launchHizOcclusionCull(
    const OocBlockDepthInfo* d_depthInfo,
    const unsigned int* d_count, unsigned int maxCount, unsigned int bound,
    cudaTextureObject_t hizTexture, int hizWidth, int hizHeight,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount,
    unsigned int* d_rejected, unsigned int* d_rejectedCount, cudaStream_t stream);

/** Appends to the filtered list the rejected blocks that the given HiZ does not hide. */
extern "C" void launchHizRetest(
    const OocBlockDepthInfo* d_depthInfo, const unsigned int* d_rejected, const unsigned int* d_rejectedCount,
    unsigned int bound, cudaTextureObject_t hizTexture, int hizWidth, int hizHeight,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

/**
 * Splits the *d_count nodes of @p d_nodes: what the HiZ does not hide is appended to @p d_drawn, the rest to
 * @p d_rejected, or dropped when it is null.
 */
extern "C" void launchLodNodesHiz(
    const OocOctreeNode* d_octree, const unsigned int* d_nodes, const unsigned int* d_count, unsigned int bound,
    cudaTextureObject_t hizTexture, int hizWidth, int hizHeight, unsigned int* d_drawn, unsigned int* d_drawnCount,
    unsigned int* d_rejected, unsigned int* d_rejectedCount, cudaStream_t stream);

extern "C" void launchHizProbabilisticOcclusion(
    const OocBlockDepthInfo* d_depthInfo,
    const unsigned int* d_count, unsigned int maxCount, unsigned int bound,
    cudaTextureObject_t hizTexture, int hizWidth, int hizHeight,
    unsigned int* d_hizPassFlags,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

// visibility_ooc.cu

extern "C" void uploadOocRasterConstants(const OocRasterConstants& constants, cudaStream_t stream);

extern "C" void launchClearVisibility(unsigned long long* d_visibility, unsigned int width,
                                      unsigned int height, cudaStream_t stream);

/**
 * Draws entries [*d_first, *d_last) of the filtered list from the pool; @p entryBound sizes the launch.
 * A block that is not in the pool is drawn as d_lodAtoms[d_standIn[block]], or not at all when d_standIn is null.
 */
extern "C" void launchBlockRaster(
    const glm::vec4* d_pool, const int32_t* d_slotMap, const unsigned int* d_filteredBlockIds,
    const unsigned int* d_first, const unsigned int* d_last, const unsigned int* d_blockAtomCounts,
    const glm::vec4* d_lodAtoms, const unsigned int* d_standIn, unsigned int firstProxy,
    unsigned int entryBound, unsigned int atomsPerBlock, unsigned long long* d_visibility,
    OocNearSphere* d_nearSpheres, unsigned int* d_nearCount, unsigned int* d_rasterAtomCount, unsigned int* d_activeCount, unsigned int* d_missingCount,
    bool depthFirst, cudaStream_t stream);

/** Draws the spheres that launchBlockRaster() and launchLodRaster() left in the list of near spheres. */
extern "C" void launchNearRaster(
    const glm::vec4* d_pool, const glm::vec4* d_lodAtoms, unsigned int firstProxy, OocNearSphere* d_nearSpheres, const unsigned int* d_nearCount,
    unsigned int width, unsigned int height, unsigned long long* d_visibility,
    unsigned int* d_rasterAtomCount, cudaStream_t stream);

/** Draws the proxies of the entries [*d_first, *d_last) of @p d_lodNodes; @p bound sizes the launch. */
extern "C" void launchLodRaster(
    const OocOctreeNode* d_octree, const unsigned int* d_lodNodes, const unsigned int* d_first, const unsigned int* d_last, unsigned int bound,
    const glm::vec4* d_lodAtoms, unsigned int firstProxy,
    unsigned long long* d_visibility, OocNearSphere* d_nearSpheres, unsigned int* d_nearCount,
    unsigned int* d_rasterAtomCount, bool depthFirst, cudaStream_t stream);

/** Indices below @p firstProxy are atoms of the pool, the others proxies of the scene. */
extern "C" void launchResolveOoc(
    const unsigned long long* d_visibility, const glm::vec4* d_pool, const unsigned int* d_poolIds,
    const glm::vec4* d_lodAtoms, const unsigned int* d_lodInfo, unsigned int firstProxy,
    const unsigned char* d_poolColors, const unsigned int* d_palette, unsigned int width, unsigned int height,
    cudaSurfaceObject_t colorImage, cudaSurfaceObject_t viewDepthImage,
    cudaSurfaceObject_t entityImage, bool auxiliary, cudaStream_t stream);

extern "C" void launchHizDownsample(
    const unsigned long long* d_visibility, cudaSurfaceObject_t hizSurface,
    int fullWidth, int fullHeight, int hizWidth, int hizHeight, cudaStream_t stream);

#endif // OOC_KERNELS_H
