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
    const glm::vec4* d_lodAtomBuffer, const uint32_t* d_lodInfoBuffer,
    glm::vec4* d_lodActiveAtoms, uint32_t* d_lodActiveInfo,
    unsigned int* d_lodActiveCount, int maxLodAtoms, cudaStream_t stream);

extern "C" size_t oocDepthSortTempBytes(unsigned int maxBlocks);
extern "C" cudaError_t launchSortBlocksByDepth(
    const OocBlockMetadata* d_blockMeta, const unsigned int* d_visibleBlockIds,
    unsigned int visibleCount, float* d_depthKeys, float* d_sortedKeys,
    unsigned int* d_sortedBlockIds, void* d_temp, size_t tempBytes, cudaStream_t stream);

extern "C" void launchComputeBlockDepthArea(
    const OocBlockMetadata* d_blockMeta, const unsigned int* d_visibleBlockIds,
    unsigned int visibleCount, OocBlockDepthInfo* d_depthInfo, cudaStream_t stream);

extern "C" void launchNoOcclusionPassthrough(
    const OocBlockDepthInfo* d_depthInfo, unsigned int count,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

extern "C" void launchProbabilisticOcclusion(
    const OocBlockDepthInfo* d_sorted, unsigned int count,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

extern "C" void launchProbabilisticOcclusionOverlap(
    const OocBlockDepthInfo* d_sorted, unsigned int count,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

extern "C" void launchHizOcclusionCull(
    const OocBlockDepthInfo* d_depthInfo, unsigned int count,
    cudaTextureObject_t hizTexture, int hizWidth, int hizHeight,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

extern "C" void launchHizProbabilisticOcclusion(
    const OocBlockDepthInfo* d_depthInfo, unsigned int count,
    cudaTextureObject_t hizTexture, int hizWidth, int hizHeight,
    unsigned int* d_hizPassFlags,
    unsigned int* d_filteredBlockIds, unsigned int* d_filteredCount, cudaStream_t stream);

extern "C" void launchComputeBlockRequests(
    const unsigned int* d_filteredBlockIds, const unsigned int* d_filteredCount,
    unsigned int blockBound, const int32_t* d_blockSlotMap,
    unsigned int* d_requestBuffer, unsigned int* d_requestCount,
    int maxRequests, cudaStream_t stream);

extern "C" void launchBuildActiveAtomList(
    const glm::vec4* d_atomPool, const uint32_t* d_idPool, const int32_t* d_blockSlotMap,
    const unsigned int* d_filteredBlockIds, const unsigned int* d_filteredCount,
    unsigned int blockBound, const unsigned int* d_blockAtomCounts,
    glm::vec4* d_activeAtoms, uint32_t* d_activeInfo, unsigned int* d_activeCount,
    cudaStream_t stream);

// visibility_ooc.cu

extern "C" void uploadOocRasterConstants(const OocRasterConstants& constants, cudaStream_t stream);

extern "C" void launchClearVisibility(unsigned long long* d_visibility, unsigned int width,
                                      unsigned int height, cudaStream_t stream);

extern "C" void launchSphereRasterOoc(
    const glm::vec4* d_atoms, unsigned int count, unsigned int idBase,
    unsigned long long* d_visibility, unsigned int* d_rasterAtomCount, cudaStream_t stream);

extern "C" void launchResolveOoc(
    const unsigned long long* d_visibility, const glm::vec4* d_atoms, const unsigned int* d_info,
    const unsigned int* d_colors, unsigned int width, unsigned int height,
    cudaSurfaceObject_t colorImage, cudaSurfaceObject_t viewDepthImage,
    cudaSurfaceObject_t entityImage, bool auxiliary, cudaStream_t stream);

extern "C" void launchHizDownsample(
    const unsigned long long* d_visibility, cudaSurfaceObject_t hizSurface,
    int fullWidth, int fullHeight, int hizWidth, int hizHeight, cudaStream_t stream);

#endif // OOC_KERNELS_H
