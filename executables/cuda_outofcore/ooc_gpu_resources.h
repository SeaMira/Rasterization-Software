/**
 * @file ooc_gpu_resources.h
 * @brief Device buffers of the out-of-core pipeline that do not depend on the screen.
 */

#ifndef OOC_GPU_RESOURCES_H
#define OOC_GPU_RESOURCES_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "ooc_cuda.h"
#include "outofcore/ellipsoids.h"
#include "outofcore/ooc_raster_constants.h"
#include "outofcore/outofcore_types.h"
#include "outofcore/preprocessor.h"

namespace ooc
{

/**
 * Everything the per-frame passes read or write, sized from a preprocessed scene.
 *
 * The streamed atoms are drawn from the block pool (StreamingManager) through the filtered
 * block list, and the LOD proxies from `lodAtoms` or `ellipsoids` through the list of nodes `lodNodes`. The lists of
 * blocks have room for `maxVisibleBlocks`, which is what the camera sees and not the size of the scene.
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

    // Front-to-back radix sort of the visible blocks, only for the methods that need an order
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

    // The always-resident LOD proxies (the ellipsoids, or the spheres), and the nodes drawn with theirs in this frame
    DeviceBuffer<OocEllipsoid> ellipsoids;
    OocEllipsoidFrame          ellipsoidFrame{};
    int                        ellipsoidsPerBlock = 0;
    DeviceBuffer<glm::vec4>    lodAtoms;
    DeviceBuffer<unsigned int> lodInfo;
    DeviceBuffer<unsigned int> standIn;  ///< Per block, the proxy drawn until it arrives
    DeviceBuffer<unsigned int> lodNodes, lodNodeCount;
    DeviceBuffer<unsigned int> lodActiveCount;  ///< Proxies of those nodes
    /** With the HiZ test of the proxies: nodes to draw, nodes hidden in the first phase, and where its list ended. */
    DeviceBuffer<unsigned int> lodDrawn, lodDrawnCount, lodRejected, lodRejectedCount, lodFirstPhaseCount;

    int maxBlocks        = 0;  ///< Of the scene
    int maxVisibleBlocks = 0;  ///< Room of the lists of blocks
    int maxOctreeNodes   = 0;
    int maxLodNodes      = 0;  ///< Internal nodes: only they have proxies
    int lodTotalAtoms    = 0;
    std::vector<unsigned int> levelNodes;  ///< Nodes per level: the most each step of the traversal visits

    /**
     * Allocates and uploads (the copies are synchronous). The nodes of @p prep get the range and lodRadius of the
     * proxies they are drawn with: @p shapes, or the spheres of @p prep when it is null.
     */
    void create(PreprocessResult& prep, const EllipsoidLods* shapes, int visibleBlocks, OocOcclusionMethod method);
    /**
     * Gives the lists of blocks room for @p visibleBlocks (at most the scene) and the buffers that
     * @p method needs. What they held is lost, and the GPU must be idle.
     */
    void resizeLists(int visibleBlocks, OocOcclusionMethod method);
    void destroy();

    /** Sum of the allocations above. */
    std::size_t deviceBytes() const;
};

/** The method walks the blocks front to back, so they are sorted first. */
inline bool needsOrder(OocOcclusionMethod method)
{
    return method == OocOcclusionMethod::PROBABILISTIC || method == OocOcclusionMethod::PROBABILISTIC_OVERLAP ||
           method == OocOcclusionMethod::HIZ_PROBABILISTIC;
}

} // namespace ooc

#endif // OOC_GPU_RESOURCES_H
