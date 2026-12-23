/**
 * @file hierarchy_levels.h
 * @brief How many nodes each level of the hierarchy has: the most a breadth-first level can visit.
 */

#ifndef OOC_HIERARCHY_LEVELS_H
#define OOC_HIERARCHY_LEVELS_H

#include <algorithm>
#include <cstddef>
#include <vector>

#include "outofcore/outofcore_types.h"

namespace ooc {

/** Nodes per level, the root first. Children come after their parent in @p nodes (both builders do it). */
inline std::vector<unsigned int> nodesPerLevel(const std::vector<OocOctreeNode>& nodes)
{
    std::vector<int> depth(nodes.size(), 0);
    std::vector<unsigned int> levels;
    for (std::size_t i = 0; i < nodes.size(); i++) {
        levels.resize(std::max(levels.size(), static_cast<std::size_t>(depth[i]) + 1), 0u);
        levels[depth[i]]++;
        if (nodes[i].childBaseIndex < 0) continue;
        int child = nodes[i].childBaseIndex;
        for (int bit = 0; bit < 8; bit++)
            if (nodes[i].childMask & (1u << bit)) depth[child++] = depth[i] + 1;
    }
    return levels;
}

} // namespace ooc

#endif // OOC_HIERARCHY_LEVELS_H
