#include "ooc_gpu_resources.h"

#include <algorithm>
#include <vector>

#include "ooc_kernels.h"
#include "outofcore/hierarchy_levels.h"
#include "outofcore/stand_ins.h"
#include "render/profiling.h"

namespace ooc
{

namespace
{

template <class T>
void upload(DeviceBuffer<T>& buffer, const std::vector<T>& host)
{
    buffer.allocate(host.size());
    if (!host.empty())
        cudaCheck(cudaMemcpy(buffer.get(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

} // namespace

void GpuResources::create(PreprocessResult& prep, const EllipsoidLods* shapes, int visibleBlocks, OocOcclusionMethod method)
{
    PF_MEMORY("hierarchy");
    destroy();

    const std::size_t numBlocks = prep.blocks.size();
    const std::size_t numNodes  = prep.octreeNodes.size();
    maxBlocks      = static_cast<int>(numBlocks);
    maxOctreeNodes = static_cast<int>(numNodes);

    for (std::size_t n = 0; n < numNodes; n++) {
        OocOctreeNode& node = prep.octreeNodes[n];
        if (shapes) {
            node.lodOffset = shapes->nodes[n].offset;
            node.lodCount = static_cast<uint16_t>(shapes->nodes[n].count);
            node.lodRadius = shapes->nodes[n].outside;
            continue;
        }
        node.lodRadius = 0.0f;
        for (int i = 0; i < node.lodCount; i++)
            node.lodRadius = std::max(node.lodRadius, prep.lodAtoms[static_cast<std::size_t>(node.lodOffset) + i].w);
    }
    upload(octree, prep.octreeNodes);
    upload(blockIndexBuffer, prep.blockIndexBuffer);
    upload(blockMeta, prep.blocks);

    std::vector<unsigned int> counts(numBlocks);
    for (std::size_t i = 0; i < numBlocks; i++) counts[i] = prep.blocks[i].atomCount;
    upload(blockAtomCounts, counts);

    levelNodes = nodesPerLevel(prep.octreeNodes);
    const std::size_t maxQueue = levelNodes.empty() ? 1 : *std::max_element(levelNodes.begin(), levelNodes.end());
    queueA.allocate(maxQueue);
    queueB.allocate(maxQueue);
    queueCountA.allocate(1);
    queueCountB.allocate(1);

    resizeLists(visibleBlocks, method);
    visibleBlockCount.allocate(1);
    filteredCount.allocate(1);
    rejectedCount.allocate(1);
    firstPhaseCount.allocate(1);

    lodTotalAtoms     = static_cast<int>(shapes ? shapes->shapes.size() : prep.lodAtoms.size());
    maxLodNodes       = static_cast<int>(std::count_if(prep.octreeNodes.begin(), prep.octreeNodes.end(),
                                                       [](const OocOctreeNode& n) { return n.childBaseIndex >= 0; }));
    lodNodes.allocate(static_cast<std::size_t>(maxLodNodes));
    lodNodeCount.allocate(1);
    lodDrawn.allocate(static_cast<std::size_t>(maxLodNodes));
    lodDrawnCount.allocate(1);
    lodRejected.allocate(static_cast<std::size_t>(maxLodNodes));
    lodRejectedCount.allocate(1);
    lodFirstPhaseCount.allocate(1);
    cudaCheck(cudaMemset(lodFirstPhaseCount.get(), 0, sizeof(unsigned int)), "clear the first phase");
    activeCount.allocate(1);
    rasterAtomCount.allocate(1);
    missingCount.allocate(1);
    nearSpheres.allocate(OOC_NEAR_CAPACITY);
    nearCount.allocate(1);
    if (shapes) {
        upload(ellipsoids, shapes->shapes);
        ellipsoidFrame = shapes->frame;
        ellipsoidsPerBlock = shapes->perBlock;
    } else {
        upload(lodAtoms, prep.lodAtoms);
        upload(lodInfo, prep.lodInfo);
        upload(standIn, standInProxies(prep.octreeNodes, prep.blockIndexBuffer, numBlocks));
    }
    lodActiveCount.allocate(1);
}

void GpuResources::resizeLists(int visibleBlocks, OocOcclusionMethod method)
{
    // Everything is released first: the old and the new lists may not fit together.
    for (DeviceBuffer<unsigned int>* list : {&visibleBlockIds, &filteredBlockIds, &rejected, &hizPassFlags, &sortedBlockIds})
        list->reset();
    depthInfo.reset();
    depthKeys.reset();
    sortedKeys.reset();
    sortTemp.reset();

    maxVisibleBlocks = std::clamp(visibleBlocks, 1, std::max(maxBlocks, 1));
    const std::size_t count = static_cast<std::size_t>(maxVisibleBlocks);
    visibleBlockIds.allocate(count);
    depthInfo.allocate(count);
    filteredBlockIds.allocate(count);
    if (method == OocOcclusionMethod::HIZ_TWO_PHASE) rejected.allocate(count);
    if (method == OocOcclusionMethod::HIZ_PROBABILISTIC) hizPassFlags.allocate(count);
    if (needsOrder(method)) {
        depthKeys.allocate(count);
        sortedKeys.allocate(count);
        sortedBlockIds.allocate(count);
        sortTemp.allocate(oocDepthSortTempBytes(static_cast<unsigned int>(count)));
    }
}

void GpuResources::destroy()
{
    *this = GpuResources();
}

std::size_t GpuResources::deviceBytes() const
{
    return octree.bytes() + blockIndexBuffer.bytes() + blockMeta.bytes() + blockAtomCounts.bytes() +
           queueA.bytes() + queueB.bytes() + queueCountA.bytes() + queueCountB.bytes() +
           visibleBlockIds.bytes() + visibleBlockCount.bytes() +
           depthKeys.bytes() + sortedKeys.bytes() + sortedBlockIds.bytes() + sortTemp.bytes() +
           depthInfo.bytes() + filteredBlockIds.bytes() + filteredCount.bytes() + hizPassFlags.bytes() +
           rejected.bytes() + rejectedCount.bytes() + firstPhaseCount.bytes() +
           activeCount.bytes() + rasterAtomCount.bytes() + missingCount.bytes() +
           nearSpheres.bytes() + nearCount.bytes() +
           lodNodes.bytes() + lodNodeCount.bytes() + lodDrawn.bytes() + lodDrawnCount.bytes() +
           lodRejected.bytes() + lodRejectedCount.bytes() + lodFirstPhaseCount.bytes() +
           lodAtoms.bytes() + lodInfo.bytes() + standIn.bytes() + ellipsoids.bytes() + lodActiveCount.bytes();
}

} // namespace ooc
