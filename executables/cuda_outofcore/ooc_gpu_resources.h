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
#include "outofcore/outofcore_types.h"
#include "outofcore/preprocessor.h"

namespace ooc
{

/**
 * Everything the per-frame passes read or write, sized from a preprocessed scene.
 *
 * Draw list: `drawAtoms` / `drawInfo` hold maxActiveAtoms entries for the streamed
 * atoms followed by maxLodActiveAtoms entries for the LOD proxies. The rasterizer
 * stores indices into this list in the visibility buffer.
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

    DeviceBuffer<unsigned int> requestBuffer, requestCount;

    // Draw list and the always-resident LOD proxies
    DeviceBuffer<glm::vec4>    drawAtoms;
    DeviceBuffer<unsigned int> drawInfo;
    DeviceBuffer<unsigned int> activeCount, rasterAtomCount;
    DeviceBuffer<glm::vec4>    lodAtoms;
    DeviceBuffer<unsigned int> lodInfo;
    DeviceBuffer<unsigned int> lodActiveCount;

    int maxBlocks        = 0;
    int maxOctreeNodes   = 0;
    int maxActiveAtoms   = 0;  ///< Streamed part of the draw list.
    int lodTotalAtoms    = 0;
    int maxLodActiveAtoms = 0; ///< LOD part of the draw list.

    /** Allocates and uploads (the copies are synchronous). */
    void create(const PreprocessResult& prep, int maxActiveAtoms, int maxRequestsPerFrame);
    void destroy();

    glm::vec4*    lodDrawAtoms() const { return drawAtoms.get() + maxActiveAtoms; }
    unsigned int* lodDrawInfo()  const { return drawInfo.get() + maxActiveAtoms; }

    /** Sum of the allocations above. */
    std::size_t deviceBytes() const;
};

} // namespace ooc

#endif // OOC_GPU_RESOURCES_H
