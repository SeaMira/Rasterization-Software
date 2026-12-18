/**
 * @file ooc_frame_passes.h
 * @brief The GPU passes of one out-of-core frame, as plain functions over GpuResources.
 *
 * Order within a frame (see OutOfCoreRenderer::render):
 *   constants -> clear -> traverseOctree -> [host sync: counts] -> cullByOcclusion
 *   -> requests and draw list -> raster -> resolve -> HiZ for the next frame.
 */

#ifndef OOC_FRAME_PASSES_H
#define OOC_FRAME_PASSES_H

#include <cuda_runtime.h>

#include "ooc_gpu_resources.h"
#include "outofcore/outofcore_types.h"
#include "outofcore/ooc_raster_constants.h"
#include "outofcore/streaming_manager.h"
#include "ux/camera.h"

namespace ooc
{

/** HiZ pyramid of the previous frame; texture == 0 when occlusion by HiZ is unavailable. */
struct HizView
{
    cudaTextureObject_t texture = 0;
    int width = 0;
    int height = 0;
};

/** Constants of the culling kernels for @p camera (uploaded with uploadOocConstants). */
OocConstants makeCullConstants(Camera& camera, int width, int height, const GpuResources& gpu,
                               const OocConfig& config, int poolSlots, float visibilityThreshold);

/** Constants of the raster and resolve kernels, ray set-up included. */
OocRasterConstants makeRasterConstants(Camera& camera, int width, int height);

/**
 * Breadth-first frustum culling of the octree. Fills gpu.visibleBlockIds / visibleBlockCount
 * and the LOD part of the draw list. @p oneOnHost is pinned memory holding the value 1.
 */
void traverseOctree(const GpuResources& gpu, int maxOctreeDepth, const unsigned int* oneOnHost,
                    cudaStream_t stream);

/**
 * Sorts the visible blocks front to back and filters them with the occlusion method
 * into gpu.filteredBlockIds / filteredCount.
 */
void cullByOcclusion(const GpuResources& gpu, OocOcclusionMethod method, const HizView& hiz,
                     unsigned int numVisible, cudaStream_t stream);

/**
 * Asks for the filtered blocks that are not resident and gathers the resident ones
 * into the streamed part of the draw list. @p blockBound bounds the filtered count.
 */
void buildDrawList(const GpuResources& gpu, const StreamingManager& streaming,
                   unsigned int blockBound, int maxRequestsPerFrame, cudaStream_t stream);

/** Rasterizes the draw list into the visibility buffer and counts the atoms that own pixels. */
void rasterize(const GpuResources& gpu, unsigned int blockBound, int atomsPerBlock,
               unsigned int lodCount, unsigned long long* visibility, cudaStream_t stream);

} // namespace ooc

#endif // OOC_FRAME_PASSES_H
