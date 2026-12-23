/**
 * @file stand_ins.cpp
 * @brief Finds the LOD proxy of every block.
 */

#include "outofcore/stand_ins.h"

namespace ooc {

std::vector<uint32_t> standInProxies(const std::vector<OocOctreeNode>& nodes,
                                     const std::vector<uint32_t>& blockIndexBuffer, std::size_t blockCount)
{
    std::vector<uint32_t> standIn(blockCount, OOC_NO_STAND_IN);
    std::vector<uint32_t> below(nodes.size(), 0);  // blocks under every node
    // Children come after their parents: walk backwards.
    for (std::size_t n = nodes.size(); n-- > 0;) {
        const OocOctreeNode& node = nodes[n];
        if (node.childBaseIndex < 0) {
            below[n] = static_cast<uint32_t>(node.blockRangeEnd - node.blockRangeStart);
            continue;
        }
        const int children = [&] {
            int count = 0;
            for (int bit = 0; bit < 8; bit++) count += (node.childMask >> bit) & 1;
            return count;
        }();
        for (int c = 0; c < children; c++) below[n] += below[node.childBaseIndex + c];
        if (node.lodOffset < 0 || node.lodCount == 0) continue;

        uint64_t place = 0;  // of the block among those of the node, the order of its proxies
        for (int c = 0; c < children; c++) {
            const OocOctreeNode& child = nodes[node.childBaseIndex + c];
            if (child.childBaseIndex < 0)
                for (int32_t b = child.blockRangeStart; b < child.blockRangeEnd; b++) {
                    const uint64_t at = place + static_cast<uint64_t>(b - child.blockRangeStart);
                    const uint64_t proxy = node.lodCount >= below[n] ? at : at * node.lodCount / below[n];
                    standIn[blockIndexBuffer[b]] = static_cast<uint32_t>(node.lodOffset + proxy);
                }
            place += below[node.childBaseIndex + c];
        }
    }
    return standIn;
}

} // namespace ooc
