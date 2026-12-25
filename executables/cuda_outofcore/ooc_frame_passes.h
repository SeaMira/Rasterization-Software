/**
 * @file ooc_frame_passes.h
 * @brief The GPU passes of one out-of-core frame, as plain functions over GpuResources.
 *
 * Order within a frame (see OutOfCoreRenderer::render):
 *   constants -> clear -> traverseOctree -> [host sync: counts] -> cullByOcclusion
 *   -> raster of the listed blocks and the LOD proxies -> second HiZ phase (if the method has
 *   one) or HiZ for the next frame -> resolve.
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

/** Reduced depth image; texture == 0 when occlusion by HiZ is unavailable. */
struct HizView
{
    cudaTextureObject_t texture = 0;
    cudaSurfaceObject_t surface = 0;
    int width = 0;
    int height = 0;
    int screenWidth = 0;
    int screenHeight = 0;
};

/** Where the streamed atoms live and how the visibility buffer numbers them. */
struct DrawSource
{
    const glm::vec4* pool = nullptr;
    const uint32_t*  poolIds = nullptr;
    const int32_t*   slotMap = nullptr;
    int atomsPerBlock = 0;
    int width = 0;   ///< Of the screen
    int height = 0;
    bool nearTiles = true;      ///< Spheres that cover many pixels are drawn by tiles
    bool depthFirst = true;     ///< Skip a pixel that already has something nearer before making its ray
    OocProxies proxies;          ///< proxies.first: atoms the pool can hold
    bool cullProxies = false;    ///< Far nodes pass the HiZ in two phases too (needs that method and a HiZ)
};

/**
 * Constants of the culling kernels for @p camera (uploaded with uploadOocConstants). A node that covers less than
 * @p lodArea of the screen is drawn with its proxies.
 */
OocConstants makeCullConstants(Camera& camera, int width, int height, const GpuResources& gpu,
                               const OocConfig& config, int poolSlots, float visibilityThreshold, float lodArea);

/** Constants of the raster and resolve kernels, ray set-up included. */
OocRasterConstants makeRasterConstants(Camera& camera, int width, int height, bool nearTiles, bool exactBox,
                                       const OocEllipsoidFrame& ellipsoidFrame);

/**
 * Breadth-first frustum culling of the octree. Fills gpu.visibleBlockIds / visibleBlockCount
 * and gpu.lodNodes. Each level is launched for the nodes that level has.
 * @p oneOnHost is pinned memory holding the value 1.
 */
void traverseOctree(const GpuResources& gpu, const unsigned int* oneOnHost, cudaStream_t stream);

/**
 * Filters the visible blocks with the occlusion method into gpu.filteredBlockIds / filteredCount,
 * sorted front to back first when the method needs an order (the probabilistic ones). The passes read the number of visible
 * blocks on the device; @p bound is an upper bound of it that sizes the sort and the
 * launches (the count read back by the stream version, the size of a bucket in a graph).
 */
void cullByOcclusion(const GpuResources& gpu, OocOcclusionMethod method, const HizView& hiz,
                     unsigned int bound, cudaStream_t stream);

/** Empties the two lists that cullProxies() fills. */
void resetProxyLists(const GpuResources& gpu, cudaStream_t stream);
/**
 * Splits gpu.lodNodes into what the HiZ of the previous frame leaves in view (gpu.lodDrawn) and the rest
 * (gpu.lodRejected). Only with source.cullProxies; @p bound, in nodes, sizes the launch.
 */
void cullProxies(const GpuResources& gpu, const HizView& hiz, unsigned int bound, cudaStream_t stream);
/** Second phase of the above, after the near spheres of the blocks were drawn: adds to gpu.lodDrawn the rejected nodes that the new HiZ does not hide. */
void testRejectedProxies(const GpuResources& gpu, const HizView& hiz, unsigned int bound, cudaStream_t stream);

/** Zeroes the counters that the raster passes below fill. */
void resetDrawCounters(const GpuResources& gpu, const DrawSource& source, cudaStream_t stream);

/**
 * Rasterizes the resident blocks of the filtered list from entry *gpu.firstPhaseCount to its end.
 * @p bound is an upper bound of how many entries that is. The spheres that cover many pixels are
 * left for rasterizeNear().
 */
void rasterizeBlocks(const GpuResources& gpu, const DrawSource& source, unsigned int bound,
                     unsigned long long* visibility, cudaStream_t stream);

/** Rasterizes by tiles the spheres rasterizeBlocks() and rasterizeLod() left; does nothing without source.nearTiles. */
void rasterizeNear(const GpuResources& gpu, const DrawSource& source, unsigned long long* visibility,
                   cudaStream_t stream);

/**
 * Rasterizes the proxies of gpu.lodNodes, or of gpu.lodDrawn from entry *gpu.lodFirstPhaseCount on with source.cullProxies, which are always resident. @p bound, in nodes, sizes the launch. The ones that
 * cover many pixels are left for rasterizeNear().
 */
void rasterizeLod(const GpuResources& gpu, const DrawSource& source, unsigned int bound,
                  unsigned long long* visibility, cudaStream_t stream);

/** Reduces the depth drawn so far into the HiZ. */
void updateHiz(const HizView& hiz, const unsigned long long* visibility, cudaStream_t stream);

/**
 * Second HiZ phase, after the first one was rasterized: rebuilds the HiZ from it and marks the
 * end of the first list. Then testRejected() and rasterizeBlocks() add what came into view.
 */
void beginSecondPhase(const GpuResources& gpu, const HizView& hiz, const unsigned long long* visibility,
                      cudaStream_t stream);
/** Tests the blocks the first phase hid against the new HiZ. @p bound sizes the launch. */
void testRejected(const GpuResources& gpu, const HizView& hiz, unsigned int bound, cudaStream_t stream);

} // namespace ooc

#endif // OOC_FRAME_PASSES_H
