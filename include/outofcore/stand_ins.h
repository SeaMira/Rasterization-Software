/**
 * @file stand_ins.h
 * @brief Which LOD proxy is drawn in the place of a block that has not arrived from the disk.
 */

#ifndef OOC_STAND_INS_H
#define OOC_STAND_INS_H

#include <cstdint>
#include <vector>

#include "outofcore/outofcore_types.h"

namespace ooc {

/** A block without a proxy: the root of the hierarchy is a leaf. */
static constexpr uint32_t OOC_NO_STAND_IN = 0xFFFFFFFFu;

/**
 * For every block, the position in the LOD buffer of the proxy that stands for it. The parent of a
 * leaf keeps one proxy per block below it, so nothing new is stored in the scene. When that parent has
 * more blocks than proxies, the blocks share the one closest in the order of the tree.
 */
std::vector<uint32_t> standInProxies(const std::vector<OocOctreeNode>& nodes,
                                     const std::vector<uint32_t>& blockIndexBuffer, std::size_t blockCount);

} // namespace ooc

#endif // OOC_STAND_INS_H
