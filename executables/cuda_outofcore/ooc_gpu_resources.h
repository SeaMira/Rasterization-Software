/**
 * @file ooc_gpu_resources.h
 * @brief Device buffers of the out-of-core pipeline that do not depend on the screen.
 */

#ifndef OOC_GPU_RESOURCES_H
#define OOC_GPU_RESOURCES_H

#include <cstddef>
#include <cstdint>

#include <glm/glm.hpp>

#include "ooc_cuda.h"
#include "outofcore/ooc_raster_constants.h"
#include "outofcore/outofcore_types.h"
#include "outofcore/preprocessor.h"

namespace ooc
{

/**
 * Everything the per-frame passes read or write, sized from a preprocessed scene.
 *
 * The streamed atoms are drawn from the block pool (StreamingManager) through the filtered
 * block list; only the LOD proxies of the frame are gathered here, in `lodActiveAtoms`.
 */
struct GpuResources
{
    // Octree and block tables
    DeviceBuffer<OocOctreeNode>    octree;
    DeviceBuffer<unsigned int>     blockIndexBuffer;
    DeviceBuffer<OocBlockMetadata> blockMeta;
    DeviceBuffer<unsigned int>     blockAtomCounts;

    // Breadth-first traversal
    DeviceBuffer<unsigned int> queueA, queueB, queueCountA, queueCountB;
    DeviceBuffer<unsigned int> visibleBlockIds, visibleBlockCount;

    // Front-to-back radix sort of the visible blocks
    DeviceBuffer<float>        depthKeys, sortedKeys;
    DeviceBuffer<unsigned int> sortedBlockIds;
    DeviceBuffer<unsigned char> sortTemp;

    DeviceBuffer<OocBlockDepthInfo> depthInfo;
    DeviceBuffer<unsigned int>      filteredBlockIds, filteredCount, hizPassFlags;
    /** Second HiZ phase: blocks the first one hid, and where its list ended (0 while it is drawn). */
    DeviceBuffer<unsigned int>      rejected, rejectedCount, firstPhaseCount;

    /** Atoms of the resident filtered blocks, atoms that got a pixel, filtered blocks not resident. */
    DeviceBuffer<unsigned int> activeCount, rasterAtomCount, missingCount;

    /** Spheres of this phase that cover many pixels, drawn by tiles after the others. */
    DeviceBuffer<OocNearSphere> nearSpheres;
    DeviceBuffer<unsigned int>  nearCount;

    // The always-resident LOD proxies and the ones of this frame
    DeviceBuffer<glm::vec4>    lodAtoms;
    DeviceBuffer<unsigned int> lodInfo;
    DeviceBuffer<unsigned int> standIn;  ///< Per block, the proxy drawn until it arrives
    DeviceBuffer<glm::vec4>    lodActiveAtoms;
    DeviceBuffer<unsigned int> lodActiveInfo;
    DeviceBuffer<unsigned int> lodActiveCount;

    int maxBlocks        = 0;
    int maxOctreeNodes   = 0;
    int lodTotalAtoms    = 0;
    int maxLodActiveAtoms = 0;

    /** Allocates and uploads (the copies are synchronous). */
    void create(const PreprocessResult& prep);
    void destroy();

    /** Sum of the allocations above. */
    std::size_t deviceBytes() const;
};

} // namespace ooc

#endif // OOC_GPU_RESOURCES_H
