#include "ooc_gpu_resources.h"

#include <algorithm>
#include <vector>

#include "ooc_kernels.h"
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

void GpuResources::create(const PreprocessResult& prep)
{
    PF_MEMORY("hierarchy");
    destroy();

    const std::size_t numBlocks = prep.blocks.size();
    const std::size_t numNodes  = prep.octreeNodes.size();
    maxBlocks      = static_cast<int>(numBlocks);
    maxOctreeNodes = static_cast<int>(numNodes);

    upload(octree, prep.octreeNodes);
    upload(blockIndexBuffer, prep.blockIndexBuffer);
    upload(blockMeta, prep.blocks);

    std::vector<unsigned int> counts(numBlocks);
    for (std::size_t i = 0; i < numBlocks; i++) counts[i] = prep.blocks[i].atomCount;
    upload(blockAtomCounts, counts);

    const std::size_t maxQueue = numNodes + 8;
    queueA.allocate(maxQueue);
    queueB.allocate(maxQueue);
    queueCountA.allocate(1);
    queueCountB.allocate(1);

    visibleBlockIds.allocate(numBlocks);
    visibleBlockCount.allocate(1);

    depthKeys.allocate(numBlocks);
    sortedKeys.allocate(numBlocks);
    sortedBlockIds.allocate(numBlocks);
    sortTemp.allocate(oocDepthSortTempBytes(static_cast<unsigned int>(numBlocks)));

    depthInfo.allocate(numBlocks);
    filteredBlockIds.allocate(numBlocks);
    filteredCount.allocate(1);
    hizPassFlags.allocate(numBlocks);

    rejected.allocate(numBlocks);
    rejectedCount.allocate(1);
    firstPhaseCount.allocate(1);

    lodTotalAtoms     = static_cast<int>(prep.lodAtoms.size());
    maxLodActiveAtoms = std::max(lodTotalAtoms, 1);  // worst case: every proxy is visible
    lodActiveAtoms.allocate(static_cast<std::size_t>(maxLodActiveAtoms));
    lodActiveInfo.allocate(static_cast<std::size_t>(maxLodActiveAtoms));
    activeCount.allocate(1);
    rasterAtomCount.allocate(1);
    missingCount.allocate(1);
    nearSpheres.allocate(OOC_NEAR_CAPACITY);
    nearCount.allocate(1);
    upload(lodAtoms, prep.lodAtoms);
    upload(lodInfo, prep.lodInfo);
    upload(standIn, standInProxies(prep.octreeNodes, prep.blockIndexBuffer, numBlocks));
    lodActiveCount.allocate(1);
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
           lodActiveAtoms.bytes() + lodActiveInfo.bytes() +
           lodAtoms.bytes() + lodInfo.bytes() + standIn.bytes() + lodActiveCount.bytes();
}

} // namespace ooc
